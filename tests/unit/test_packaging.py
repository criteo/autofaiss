"""Test packaging configuration."""

from pathlib import Path
import runpy
import sys
from types import SimpleNamespace
from unittest.mock import patch


REPO_ROOT = Path(__file__).resolve().parents[2]


def test_readme_and_requirements_in_manifest_not_data_files(monkeypatch):
    """Ensure README.md and requirements.txt use MANIFEST.in, not data_files."""
    captured_kwargs = {}

    def fake_setup(**kwargs):
        captured_kwargs.update(kwargs)

    fake_setuptools = SimpleNamespace(
        setup=fake_setup,
        find_packages=lambda: ["autofaiss"],
    )

    monkeypatch.chdir(REPO_ROOT)
    with patch.dict(sys.modules, {"setuptools": fake_setuptools}):
        runpy.run_path(str(REPO_ROOT / "setup.py"), run_name="__main__")

    assert not captured_kwargs.get("data_files")

    manifest_path = REPO_ROOT / "MANIFEST.in"
    assert manifest_path.is_file()

    manifest_text = manifest_path.read_text(encoding="utf-8")
    manifest_lines = {line.strip() for line in manifest_text.splitlines() if line.strip()}
    assert "include README.md" in manifest_lines
    assert "include requirements.txt" in manifest_lines
    assert (REPO_ROOT / "README.md").is_file()
    assert (REPO_ROOT / "requirements.txt").is_file()
