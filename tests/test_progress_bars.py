import os
import subprocess
import sys


def _run(code: str, env: dict) -> str:
    out = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env
    )
    assert out.returncode == 0, out.stderr[-2000:]
    return out.stderr


CODE = (
    "import timecopilot\nfrom tqdm import tqdm\nfor _ in tqdm(iter(range(5))): pass\n"
)


def test_no_progress_bars_by_default():
    env = {k: v for k, v in os.environ.items() if k != "TQDM_DISABLE"}
    assert "5it" not in _run(CODE, env)


def test_progress_bars_come_back_on_request():
    env = {**os.environ, "TQDM_DISABLE": ""}
    assert "5it" in _run(CODE, env)
