"""Static contract checks for the Docker packaging and entrypoint."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.run_all import verify_raw_data

ROOT = Path(__file__).resolve().parents[1]


def test_dockerfile_has_required_linux_runtime_and_entrypoint() -> None:
    dockerfile = (ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert "libgomp1" in dockerfile
    assert "uv sync --frozen --no-dev" in dockerfile
    assert "MPLBACKEND=Agg" in dockerfile
    assert "scripts.run_all" in dockerfile


def test_docker_compose_mounts_data_and_output() -> None:
    compose = (ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    assert "./data:/app/data" in compose
    assert "./output:/app/output" in compose


def test_dockerignore_excludes_heavy_local_artefacts() -> None:
    entries = {
        line.strip()
        for line in (ROOT / ".dockerignore").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    }
    for required in (".venv", ".git", "data", "output"):
        assert required in entries


def test_verify_raw_data_fails_loud_on_empty_dir(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Missing 9 raw CSV"):
        verify_raw_data(tmp_path)
