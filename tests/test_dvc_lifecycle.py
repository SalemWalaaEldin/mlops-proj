"""Exercise real DVC caching in a disposable repo with synthetic financial text."""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from src.ingestion.dvc_pipeline import read_json, write_json


@pytest.mark.skipif(importlib.util.find_spec("dvc") is None, reason="DVC is optional")
def test_dvc_reruns_changed_parameters_and_restores_cache(tmp_path):
    root = Path(__file__).resolve().parents[1]
    env = {**os.environ, "PYTHONPATH": str(root), "DVC_NO_ANALYTICS": "true",
           "DVC_SITE_CACHE_DIR": str(tmp_path / "site-cache")}

    def dvc(*args):
        result = subprocess.run([sys.executable, "-m", "dvc", *args], cwd=tmp_path,
                                env=env, capture_output=True, text=True, timeout=60)
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout + result.stderr

    dvc("init", "--no-scm")
    # Windows' sandbox temp path is long; keep content-addressed cache paths short.
    dvc("config", "cache.dir", str(root / ".pytest_cache/dvc-test-cache"))
    raw = tmp_path / "data/raw/dvc_filings"
    raw.mkdir(parents=True)
    (raw / "report.html").write_text(
        "<p>Revenue increased this year.</p><p>Operating income improved.</p>"
        "<p>Cash flow remained positive.</p><p>Research expenses also increased.</p>",
        encoding="utf-8",
    )
    write_json(raw / "manifest.json", [{"ticker": "MSFT", "year": 2025,
                                        "form_type": "10-K", "path": "report.html",
                                        "url": "https://example.org/report.html"}])
    params = {"chunking": {"chunk_size": 1200, "chunk_overlap": 0, "max_table_chars": 2000}}
    params_file = tmp_path / "params.yaml"
    params_file.write_text(yaml.safe_dump(params), encoding="utf-8")
    config = {"stages": {"chunk": {
        "cmd": f'"{sys.executable}" -m src.ingestion.dvc_pipeline chunk',
        "deps": ["data/raw/dvc_filings", str(root / "src/ingestion/chunker.py")],
        "params": ["chunking"], "outs": ["data/processed/dvc_chunks.json"],
    }}}
    (tmp_path / "dvc.yaml").write_text(yaml.safe_dump(config), encoding="utf-8")
    dvc("repro", "chunk")
    chunks = tmp_path / "data/processed/dvc_chunks.json"
    original = chunks.read_bytes()
    assert len(read_json(chunks)) == 1
    assert (tmp_path / "dvc.lock").exists()
    dvc("repro", "chunk")
    assert chunks.read_bytes() == original
    params["chunking"]["chunk_size"] = 40
    params_file.write_text(yaml.safe_dump(params), encoding="utf-8")
    dvc("repro", "chunk")
    assert len(read_json(chunks)) > 1
    changed = chunks.read_bytes()
    chunks.unlink()
    dvc("checkout")
    assert chunks.read_bytes() == changed
