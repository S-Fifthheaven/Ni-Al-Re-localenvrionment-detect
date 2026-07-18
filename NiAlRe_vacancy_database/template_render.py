#!/usr/bin/env python3
"""Minimal {{KEY}} template renderer."""

from __future__ import annotations

from pathlib import Path
from typing import Any


def render_text(text: str, mapping: dict[str, Any]) -> str:
    rendered = text
    for key, value in mapping.items():
        rendered = rendered.replace(f"{{{{{key}}}}}", str(value))
    return rendered


def render_file(template: Path, output: Path, mapping: dict[str, Any]) -> Path:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(render_text(template.read_text(encoding="utf-8"), mapping), encoding="utf-8")
    return output

