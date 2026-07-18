#!/usr/bin/env python3
"""Train a graph neural network for Ni-Al-Re vacancy edge ref/sigma regression."""

from __future__ import annotations

import argparse
import csv
import random
from collections import defaultdict
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv

from NiAlRe_vacancy_gnn.dataset import load_manifest


class EdgeRegressor(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, graph_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.conv1 = GCNConv(node_dim, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.edge_mlp = nn.Sequential(
            nn.Linear(hidden_dim * 2 + edge_dim + graph_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Linear(hidden_dim // 2, 2),
        )

    def forward(self, data):
        h = F.relu(self.conv1(data.x, data.edge_index))
        h = F.relu(self.conv2(h, data.edge_index))
        src, dst = data.edge_index
        graph_feat = data.graph_x[data.batch[src]]
        edge_input = torch.cat([h[src], h[dst], data.edge_attr, graph_feat], dim=1)
        return self.edge_mlp(edge_input)


def split_by_env(samples: list, seed: int) -> tuple[list, list, list]:
    by_env: dict[str, list] = defaultdict(list)
    for sample in samples:
        by_env[str(sample.env_hash)].append(sample)
    envs = list(by_env)
    random.Random(seed).shuffle(envs)
    n = len(envs)
    n_train = max(1, int(0.70 * n))
    n_val = max(1, int(0.15 * n)) if n >= 3 else 0
    train_envs = set(envs[:n_train])
    val_envs = set(envs[n_train : n_train + n_val])
    test_envs = set(envs[n_train + n_val :])
    if not test_envs and val_envs:
        test_envs.add(val_envs.pop())

    def collect(keys: set[str]) -> list:
        out = []
        for key in keys:
            out.extend(by_env[key])
        return out

    return collect(train_envs), collect(val_envs), collect(test_envs)


def metrics(pred: torch.Tensor, target: torch.Tensor) -> dict[str, float]:
    err = pred - target
    mae = torch.mean(torch.abs(err), dim=0)
    rmse = torch.sqrt(torch.mean(err * err, dim=0))
    return {
        "ref_mae": float(mae[0].detach().cpu()),
        "sigma_mae": float(mae[1].detach().cpu()),
        "ref_rmse": float(rmse[0].detach().cpu()),
        "sigma_rmse": float(rmse[1].detach().cpu()),
    }


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> dict[str, float]:
    model.eval()
    preds = []
    targets = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            preds.append(model(batch).cpu())
            targets.append(batch.y.cpu())
    if not preds:
        return {"ref_mae": float("nan"), "sigma_mae": float("nan"), "ref_rmse": float("nan"), "sigma_rmse": float("nan")}
    return metrics(torch.cat(preds, dim=0), torch.cat(targets, dim=0))


def write_history(path: Path, rows: list[dict[str, float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train Ni-Al-Re edge ref/sigma GNN.")
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--outdir", default=Path("NiAlRe_vacancy_gnn") / "runs" / "edge_regression", type=Path)
    parser.add_argument("--epochs", default=200, type=int)
    parser.add_argument("--batch-size", default=8, type=int)
    parser.add_argument("--hidden-dim", default=128, type=int)
    parser.add_argument("--lr", default=1.0e-3, type=float)
    parser.add_argument("--seed", default=20260718, type=int)
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    samples = load_manifest(args.manifest)
    train_samples, val_samples, test_samples = split_by_env(samples, args.seed)
    train_loader = DataLoader(train_samples, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_samples, batch_size=args.batch_size) if val_samples else None
    test_loader = DataLoader(test_samples, batch_size=args.batch_size) if test_samples else None

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    node_dim = samples[0].x.shape[1]
    edge_dim = samples[0].edge_attr.shape[1]
    graph_dim = samples[0].graph_x.shape[1]
    model = EdgeRegressor(node_dim, edge_dim, graph_dim, hidden_dim=args.hidden_dim).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    history = []
    best_val = float("inf")
    best_path = args.outdir / "best_model.pt"
    for epoch in range(1, args.epochs + 1):
        model.train()
        total_loss = 0.0
        total_edges = 0
        for batch in train_loader:
            batch = batch.to(device)
            pred = model(batch)
            loss = F.mse_loss(pred, batch.y)
            opt.zero_grad()
            loss.backward()
            opt.step()
            total_loss += float(loss.detach().cpu()) * batch.y.shape[0]
            total_edges += batch.y.shape[0]

        val_metrics = evaluate(model, val_loader, device) if val_loader else {}
        train_loss = total_loss / max(1, total_edges)
        row = {"epoch": epoch, "train_mse": train_loss, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        score = val_metrics.get("ref_rmse", train_loss) + val_metrics.get("sigma_rmse", 0.0)
        if score < best_val:
            best_val = score
            best_path.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "node_dim": node_dim, "edge_dim": edge_dim, "graph_dim": graph_dim, "args": vars(args)}, best_path)

        if epoch == 1 or epoch % 10 == 0 or epoch == args.epochs:
            print(f"epoch={epoch} train_mse={train_loss:.6g} val={val_metrics}")

    write_history(args.outdir / "history.csv", history)
    if test_loader:
        checkpoint = torch.load(best_path, map_location=device)
        model.load_state_dict(checkpoint["model"])
        test_metrics = evaluate(model, test_loader, device)
        with (args.outdir / "test_metrics.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["quantity", "value"])
            for key, value in test_metrics.items():
                writer.writerow([key, value])
        print(f"test={test_metrics}")
    print(f"Wrote model and history to: {args.outdir}")


if __name__ == "__main__":
    main()

