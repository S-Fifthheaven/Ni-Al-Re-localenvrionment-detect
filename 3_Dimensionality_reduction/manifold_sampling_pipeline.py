#!/usr/bin/env python3
"""Two-stage manifold reduction and medoid sampling for vacancy environments."""

from __future__ import annotations

import argparse
import csv
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns


TYPE_TO_Z = {1: 13, 2: 28}
SPECORDER = ["Al", "Ni"]
DEFAULT_RANDOM_SEED = 20260604
SCRIPT_DIR = Path(__file__).resolve().parent
WORKSPACE_ROOT = SCRIPT_DIR.parent


def patch_sklearn_check_array_for_umap() -> None:
    """Handle umap-learn/sklearn API skew around ensure_all_finite.

    Some umap-learn releases call sklearn's check_array(..., ensure_all_finite=...),
    while older scikit-learn versions only accept force_all_finite. Patch both
    sklearn.utils.validation.check_array and umap.umap_.check_array when needed.
    """
    import inspect
    import sklearn.utils.validation as validation

    if "ensure_all_finite" in inspect.signature(validation.check_array).parameters:
        return

    original_check_array = validation.check_array

    def compatible_check_array(*args, **kwargs):
        if "ensure_all_finite" in kwargs and "force_all_finite" not in kwargs:
            kwargs["force_all_finite"] = kwargs.pop("ensure_all_finite")
        else:
            kwargs.pop("ensure_all_finite", None)
        return original_check_array(*args, **kwargs)

    validation.check_array = compatible_check_array

    try:
        import umap.umap_ as umap_module

        umap_module.check_array = compatible_check_array
    except ImportError:
        pass


def require_dependencies() -> tuple[Any, Any, Any, Any, Any, Any]:
    missing: list[str] = []
    try:
        from ase.io import read, write
    except ImportError:
        missing.append("ase")
        read = None
        write = None
    try:
        from sklearn.decomposition import PCA, TruncatedSVD
        from sklearn.metrics import pairwise_distances
        from sklearn.preprocessing import StandardScaler
    except ImportError:
        missing.append("scikit-learn")
        PCA = None
        TruncatedSVD = None
        pairwise_distances = None
        StandardScaler = None
    try:
        patch_sklearn_check_array_for_umap()
        from umap import UMAP
    except ImportError:
        missing.append("umap-learn")
        UMAP = None

    if missing:
        raise SystemExit(
            "Missing required package(s): "
            + ", ".join(missing)
            + "\nInstall them in your simulation environment, for example:\n"
            + "  pip install ase scikit-learn umap-learn seaborn matplotlib numpy"
        )
    return read, write, PCA, TruncatedSVD, pairwise_distances, StandardScaler, UMAP


@dataclass(frozen=True)
class SampleMetadata:
    sample_id: int
    snapshot_id: int
    atom_index: int
    atom_id: int
    deleted_species: str
    x: float
    y: float
    z: float


@dataclass(frozen=True)
class GoldSelection:
    rank: int
    sample_index: int
    deleted_species: str
    atom_index: int
    atom_id: int
    umap_x: float
    umap_y: float


def load_metadata(path: Path) -> list[SampleMetadata]:
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(
                SampleMetadata(
                    sample_id=int(row["sample_id"]),
                    snapshot_id=int(row["snapshot_id"]),
                    atom_index=int(row["atom_index"]),
                    atom_id=int(row["atom_id"]),
                    deleted_species=row["deleted_species"],
                    x=float(row["x"]),
                    y=float(row["y"]),
                    z=float(row["z"]),
                )
            )
    if not rows:
        raise ValueError(f"No sample metadata rows found in {path}")
    return rows


def write_selection_csv(path: Path, rows: list[GoldSelection]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(GoldSelection.__dataclass_fields__.keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow(row.__dict__)


class ManifoldSampler:
    """负责降维管线、KDE作图及 K-Medoids 黄金构型筛选。"""

    def __init__(self, n_pca: int = 25, n_neighbors: int = 54, min_dist: float = 0.1, random_seed: int = DEFAULT_RANDOM_SEED):
        self.n_pca = n_pca
        self.n_neighbors = n_neighbors
        self.min_dist = min_dist
        self.random_seed = random_seed
        self.pca_model = None
        self.umap_model = None

    def run_dimension_reduction(self, acsf_matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict[str, float]]:
        _, _, PCA, TruncatedSVD, _, StandardScaler, UMAP = require_dependencies()

        if acsf_matrix.ndim != 2:
            raise ValueError(f"Expected 2D ACSF matrix, got shape={acsf_matrix.shape}")
        if acsf_matrix.shape[0] < 3:
            raise ValueError("Need at least 3 samples for PCA/UMAP reduction")

        scaler = StandardScaler()
        scaled = scaler.fit_transform(acsf_matrix)

        n_components = min(self.n_pca, scaled.shape[0] - 1, scaled.shape[1])
        if n_components < 2:
            raise ValueError(f"Need at least 2 PCA components, got n_components={n_components}")

        # PCA gives explained variance. If feature dimension is very large, SVD is still kept as fallback.
        try:
            reducer = PCA(n_components=n_components, random_state=self.random_seed)
            pca_embedding = reducer.fit_transform(scaled)
            explained = float(np.sum(reducer.explained_variance_ratio_))
        except Exception:
            reducer = TruncatedSVD(n_components=n_components, random_state=self.random_seed)
            pca_embedding = reducer.fit_transform(scaled)
            explained = float(np.sum(reducer.explained_variance_ratio_))

        n_neighbors = min(self.n_neighbors, pca_embedding.shape[0] - 1)
        umap_model = UMAP(
            n_components=2,
            n_neighbors=n_neighbors,
            min_dist=self.min_dist,
            metric="euclidean",
            random_state=self.random_seed,
        )
        embedding = umap_model.fit_transform(pca_embedding)

        self.pca_model = reducer
        self.umap_model = umap_model
        diagnostics = {
            "n_samples": float(acsf_matrix.shape[0]),
            "n_features": float(acsf_matrix.shape[1]),
            "n_pca_components": float(n_components),
            "pca_explained_variance_ratio_sum": explained,
            "umap_n_neighbors": float(n_neighbors),
        }
        return pca_embedding, embedding, diagnostics

    def _fallback_kmedoids(self, points: np.ndarray, n_clusters: int) -> np.ndarray:
        _, _, _, _, pairwise_distances, _, _ = require_dependencies()
        if len(points) < n_clusters:
            raise ValueError(f"Cannot select {n_clusters} medoids from {len(points)} points")

        distances = pairwise_distances(points, metric="euclidean")
        centroid = np.mean(points, axis=0)
        first = int(np.argmin(np.linalg.norm(points - centroid, axis=1)))
        medoids = [first]

        while len(medoids) < n_clusters:
            nearest = np.min(distances[:, medoids], axis=1)
            medoids.append(int(np.argmax(nearest)))

        medoids_array = np.asarray(medoids, dtype=int)
        for _ in range(100):
            labels = np.argmin(distances[:, medoids_array], axis=1)
            updated = medoids_array.copy()
            for cluster_id in range(n_clusters):
                members = np.where(labels == cluster_id)[0]
                if len(members) == 0:
                    continue
                subdist = distances[np.ix_(members, members)]
                updated[cluster_id] = members[int(np.argmin(np.sum(subdist, axis=1)))]
            if np.array_equal(updated, medoids_array):
                break
            medoids_array = updated

        return np.asarray(sorted(medoids_array.tolist()), dtype=int)

    def _select_medoids(self, points: np.ndarray, n_clusters: int) -> np.ndarray:
        try:
            from sklearn_extra.cluster import KMedoids

            model = KMedoids(
                n_clusters=n_clusters,
                metric="euclidean",
                method="pam",
                init="k-medoids++",
                random_state=self.random_seed,
            )
            model.fit(points)
            return np.asarray(sorted(model.medoid_indices_.tolist()), dtype=int)
        except ImportError:
            return self._fallback_kmedoids(points, n_clusters)

    def select_gold_configs(
        self,
        embedding: np.ndarray,
        original_species: np.ndarray,
        metadata: list[SampleMetadata],
        num_ni: int = 3,
        num_al: int = 2,
    ) -> list[GoldSelection]:
        if len(embedding) != len(original_species) or len(embedding) != len(metadata):
            raise ValueError("embedding, original_species, and metadata lengths must match")

        selections: list[GoldSelection] = []
        rank = 1
        for species, count in (("Ni", num_ni), ("Al", num_al)):
            species_indices = np.where(original_species == species)[0]
            if len(species_indices) < count:
                raise ValueError(f"Need {count} {species} vacancy samples, found {len(species_indices)}")

            local_medoids = self._select_medoids(embedding[species_indices], count)
            global_indices = np.sort(species_indices[local_medoids])
            for sample_index in global_indices:
                meta = metadata[int(sample_index)]
                selections.append(
                    GoldSelection(
                        rank=rank,
                        sample_index=int(sample_index),
                        deleted_species=species,
                        atom_index=meta.atom_index,
                        atom_id=meta.atom_id,
                        umap_x=float(embedding[int(sample_index), 0]),
                        umap_y=float(embedding[int(sample_index), 1]),
                    )
                )
                rank += 1
        return selections

    def plot_density_landscape(self, embedding: np.ndarray, species: np.ndarray, selections: list[GoldSelection], outpath: Path) -> None:
        outpath.parent.mkdir(parents=True, exist_ok=True)
        selected_indices = np.asarray([row.sample_index for row in selections], dtype=int)

        plt.figure(figsize=(8, 7))
        sns.kdeplot(x=embedding[:, 0], y=embedding[:, 1], fill=True, levels=30, cmap="mako", thresh=0.02)

        ni_mask = species == "Ni"
        al_mask = species == "Al"
        plt.scatter(embedding[ni_mask, 0], embedding[ni_mask, 1], s=8, c="#d7e7ff", alpha=0.45, label="Ni vacancy samples")
        plt.scatter(embedding[al_mask, 0], embedding[al_mask, 1], s=12, c="#ffcc99", alpha=0.65, label="Al vacancy samples")
        plt.scatter(
            embedding[selected_indices, 0],
            embedding[selected_indices, 1],
            s=80,
            c="white",
            edgecolors="black",
            linewidths=1.2,
            label="selected medoids",
            zorder=5,
        )
        plt.xlabel("UMAP-1")
        plt.ylabel("UMAP-2")
        plt.legend(frameon=True)
        plt.tight_layout()
        plt.savefig(outpath, dpi=300)
        plt.close()


def write_gold_vacancy_data(source_data: Path, selections: list[GoldSelection], outdir: Path) -> None:
    read, write, _, _, _, _, _ = require_dependencies()
    atoms = read(source_data, format="lammps-data", atom_style="atomic", Z_of_type=TYPE_TO_Z, sort_by_id=True)
    atoms.pbc = True
    # LAMMPS data/restart-derived files may contain unwrapped coordinates through
    # image flags. Wrap before deleting atoms so the output coordinates match the box.
    atoms.wrap()
    outdir.mkdir(parents=True, exist_ok=True)

    for row in selections:
        vacancy_atoms = atoms.copy()
        del vacancy_atoms[row.atom_index]
        vacancy_atoms.pbc = True
        vacancy_atoms.wrap()
        filename = f"gold_vac_{row.rank:02d}_{row.deleted_species}.dat"
        write(
            outdir / filename,
            vacancy_atoms,
            format="lammps-data",
            atom_style="atomic",
            specorder=SPECORDER,
            units="metal",
            masses=True,
        )


def write_diagnostics(path: Path, diagnostics: dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["quantity", "value"])
        for key, value in diagnostics.items():
            writer.writerow([key, value])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run PCA/UMAP/K-medoids sampling for vacancy ACSF descriptors.")
    parser.add_argument("--feature-dir", type=Path, default=WORKSPACE_ROOT / "2_Descriptor_extraction" / "data" / "features")
    parser.add_argument("--source-data", type=Path, default=WORKSPACE_ROOT / "1_MCMD" / "mc_final.data")
    parser.add_argument("--outdir", type=Path, default=SCRIPT_DIR / "data")
    parser.add_argument("--n-pca", type=int, default=25)
    parser.add_argument("--n-neighbors", type=int, default=15)
    parser.add_argument("--min-dist", type=float, default=0.1)
    parser.add_argument("--num-ni", type=int, default=7)
    parser.add_argument("--num-al", type=int, default=3)
    parser.add_argument("--seed", type=int, default=DEFAULT_RANDOM_SEED)
    args = parser.parse_args()

    required_inputs = [
        args.feature_dir / "acsf_matrix.npy",
        args.feature_dir / "species_labels.npy",
        args.feature_dir / "sample_metadata.csv",
        args.source_data,
    ]
    missing_inputs = [path for path in required_inputs if not path.exists()]
    if missing_inputs:
        raise SystemExit(
            "Missing required input file(s):\n  "
            + "\n  ".join(str(path) for path in missing_inputs)
            + "\nRun 2_Descriptor_extraction/vacancy_environment_pipeline.py before this stage."
        )

    acsf_matrix = np.load(args.feature_dir / "acsf_matrix.npy")
    species = np.load(args.feature_dir / "species_labels.npy", allow_pickle=False)
    metadata = load_metadata(args.feature_dir / "sample_metadata.csv")

    sampler = ManifoldSampler(
        n_pca=args.n_pca,
        n_neighbors=args.n_neighbors,
        min_dist=args.min_dist,
        random_seed=args.seed,
    )
    pca_embedding, umap_embedding, diagnostics = sampler.run_dimension_reduction(acsf_matrix)
    selections = sampler.select_gold_configs(umap_embedding, species, metadata, num_ni=args.num_ni, num_al=args.num_al)

    feature_outdir = args.outdir / "features"
    plot_outdir = args.outdir / "plots"
    gold_outdir = args.outdir / "gold_configurations"
    feature_outdir.mkdir(parents=True, exist_ok=True)

    np.save(feature_outdir / "pca_embedding_25d.npy", pca_embedding)
    np.save(feature_outdir / "umap_embedding_2d.npy", umap_embedding)
    np.save(feature_outdir / "gold_indices.npy", np.asarray([row.sample_index for row in selections], dtype=int))
    write_selection_csv(feature_outdir / "gold_selection.csv", selections)
    write_diagnostics(feature_outdir / "reduction_diagnostics.csv", diagnostics)

    sampler.plot_density_landscape(umap_embedding, species, selections, plot_outdir / "umap_density_landscape.png")
    write_gold_vacancy_data(args.source_data, selections, gold_outdir)

    print(f"Wrote PCA embedding: {feature_outdir / 'pca_embedding_25d.npy'} shape={pca_embedding.shape}")
    print(f"Wrote UMAP embedding: {feature_outdir / 'umap_embedding_2d.npy'} shape={umap_embedding.shape}")
    print(f"Wrote gold selection: {feature_outdir / 'gold_selection.csv'}")
    print(f"Wrote density plot: {plot_outdir / 'umap_density_landscape.png'}")
    print(f"Wrote {len(selections)} vacancy data files to: {gold_outdir}")


if __name__ == "__main__":
    main()
