"""Static contract checks for the Docker packaging and entrypoint."""

from __future__ import annotations

from pathlib import Path

import pytest

from scripts.run_all import EXPECTED_RAW_CSVS, resolve_raw_dir, verify_raw_data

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


def test_resolve_raw_dir_prefers_data_raw_and_falls_back_to_data_root(tmp_path: Path) -> None:
    # 1. Empty root fails loud
    with pytest.raises(FileNotFoundError, match="Missing 9 raw CSV"):
        resolve_raw_dir(tmp_path)

    # 2. CSVs placed directly in data/ (per brief Page 2) are accepted
    for name in EXPECTED_RAW_CSVS:
        (tmp_path / name).write_text("col\n1\n", encoding="utf-8")
    assert resolve_raw_dir(tmp_path) == tmp_path

    # 3. CSVs in data/raw/ take precedence when present
    raw_sub = tmp_path / "raw"
    raw_sub.mkdir()
    for name in EXPECTED_RAW_CSVS:
        (raw_sub / name).write_text("col\n1\n", encoding="utf-8")
    assert resolve_raw_dir(tmp_path) == raw_sub
