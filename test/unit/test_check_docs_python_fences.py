import subprocess
import sys
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "check_docs_python_fences.py"


def test_notest_fences_are_skipped(tmp_path: Path) -> None:
    (tmp_path / "example.md").write_text(
        "```python\nvalue = 42\n```\n"
        '```python title="skip this" notest\nraise RuntimeError("must not run")\n```\n'
        '```python title="notest example"\nassert value == 42\n```\n',
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--docs-root", str(tmp_path), "--verbose"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
    assert "block 2: SKIP" in result.stdout
    assert "2 block(s) executed, 1 block(s) skipped, 0 failures" in result.stdout


def test_notest_preserves_failure_block_numbers(tmp_path: Path) -> None:
    (tmp_path / "example.md").write_text(
        "```python notest\nraise RuntimeError('skip')\n```\n```python\nraise RuntimeError('run')\n```\n",
        encoding="utf-8",
    )

    result = subprocess.run(
        [sys.executable, str(SCRIPT), "--docs-root", str(tmp_path)],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 1
    assert "example.md block 2" in result.stdout
    assert "RuntimeError: run" in result.stdout
    assert "1 block(s) skipped, 1 failure(s)" in result.stdout
