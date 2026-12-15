"""The built wheel must work in a clean virtual environment."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).parents[3]

CHECK = """
from importlib.resources import files
import rucoal
assert abs(rucoal.sphere_sphere_distance([0, 0, 0], 0.5, [2, 0, 0], 0.5) - 1.0) < 1e-12
package = files("rucoal")
assert package.joinpath("py.typed").is_file()
assert package.joinpath("_rucoal.pyi").is_file()
assert "site-packages" in rucoal.__file__, rucoal.__file__
"""


def run(*args: str | Path, cwd: Path) -> None:
    """Run a command and fail the test with its output on error."""
    result = subprocess.run(args, cwd=cwd, capture_output=True, text=True, check=False)  # noqa: S603 -- fixed commands, no user input
    assert result.returncode == 0, result.stdout + result.stderr


def test_wheel_installs_and_imports(tmp_path: Path) -> None:
    """Wheel carries the extension, stub and py.typed, and imports outside the repo."""
    run("maturin", "build", "--out", tmp_path / "dist", cwd=ROOT)
    wheel = next((tmp_path / "dist").glob("rucoal-*.whl"))
    run(sys.executable, "-m", "venv", tmp_path / "venv", cwd=tmp_path)
    python = tmp_path / "venv" / "bin" / "python"
    run(python, "-m", "pip", "install", "--no-index", "--no-deps", wheel, cwd=tmp_path)
    run(python, "-I", "-c", CHECK, cwd=tmp_path)
