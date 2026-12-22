import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def test_python_files_parse_cleanly():
    py_files = [
        p
        for p in ROOT.rglob("*.py")
        if ".venv" not in p.parts and "build" not in p.parts
    ]
    assert py_files, "Expected Python source files in repository"
    for path in py_files:
        source = path.read_text(encoding="utf-8-sig")
        ast.parse(source, filename=str(path))


def test_requirements_pins_sklearn_for_v4_pickle():
    reqs = (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    stripped = [line.strip() for line in reqs if line.strip() and not line.startswith("#")]
    assert "scikit-learn==1.10.0" in stripped


def test_key_repo_files_exist():
    for rel in [
        "LICENSE",
        "packages.txt",
        ".streamlit/secrets.toml.example",
        "models/MODEL_CARD.md",
        "docs/meikural_documentation.pdf",
    ]:
        assert (ROOT / rel).is_file(), f"Missing expected file: {rel}"
