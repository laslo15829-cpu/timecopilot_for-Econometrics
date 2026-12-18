# Google Colab

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/laslo15829-cpu/timecopilot_for-Econometrics/blob/main/docs/examples/colab-quickstart.ipynb)

The quickstart notebook [`docs/examples/colab-quickstart.ipynb`](../examples/colab-quickstart.ipynb) runs everything on the free CPU runtime, in about 10 min. It needs only one thing: the secret `GOOGLE_API_KEY` (key icon on the left in Colab), with access allowed for the notebook. The key is read from the secrets and never written in a cell.

| Cell | What it does | Time |
|---|---|---|
| 1 | Install, then the session restarts by itself ("Your session crashed" is expected) | 3-5 min |
| 2 | Gemini model | seconds |
| 3 | Mean forecast, AirPassengers | 1-2 min |
| 4 | Variance forecast, S&P 500 daily returns (5 models) | 2-3 min |
| 5 | Question on the variance analysis | seconds |
| 6 | Econometric estimate of the mean, no LLM | under 10 s |
| 7 | Econometric estimate of the variance, no LLM | under 10 s |

Cell 4 re-estimates each model every day over 2 × 250 days (model choice, then VaR backtest). With APARCH, AutoGARCH, GARCHInMean or all the default variance models, count 10 to 15 min. `time_budget=` only limits the optional models (machine learning, neural, foundation); the arch and statsforecast models always run to the end.

To use a pull request before it is merged, set `BRANCH` in cell 1 to its branch.

## Install in your own notebook

Colab preinstalls `torchvision` and `torchaudio` built for its own `torch`. Installing the fork replaces `torch` with the version it needs, and the old `torchvision` then fails at import: `RuntimeError: operator torchvision::nms does not exist`. The fork does not use them, so the setup cell removes them.

Run this cell first, once per new session, before any other cell. It clones the fork (or updates the clone), installs it, removes `torchvision` and `torchaudio`, checks in a separate Python process that `timecopilot` imports, then restarts the session by itself so that Python loads the new packages. Colab then shows "Your session crashed": this is expected. If the install failed, the cell stops with the error instead of restarting.

```python
import os
import subprocess
import sys

REPO = "https://github.com/laslo15829-cpu/timecopilot_for-Econometrics.git"
BRANCH = "main"  # or the branch of a pull request

if os.path.isdir("/content/tc/.git"):
    !git -C /content/tc fetch -q origin {BRANCH} && git -C /content/tc checkout -q -B {BRANCH} FETCH_HEAD
else:
    !git clone -q -b {BRANCH} {REPO} /content/tc
!pip install -q -e /content/tc nest-asyncio
!pip uninstall -y -q torchvision torchaudio

# Check the install in a fresh Python before restarting: on failure, the
# session is not restarted and the error is shown here.
check = subprocess.run(
    [sys.executable, "-c", "import timecopilot; print(timecopilot.__file__)"],
    capture_output=True,
    text=True,
)
if check.returncode != 0:
    raise RuntimeError("The install failed:\n" + check.stderr[-3000:])
print("installed:", check.stdout.strip())
os.kill(os.getpid(), 9)  # restarts the session: "session crashed" is expected
```

Then, in a new cell, check the setup:

```python
import nest_asyncio

nest_asyncio.apply()  # run_sync needs it in a notebook

import torch
import timecopilot
from timecopilot import TimeCopilot

print("torch", torch.__version__, "| timecopilot from", timecopilot.__file__)
```

The path must be `/content/tc/timecopilot/__init__.py`. After a `git pull`, run the setup cell again: Python keeps the old modules in memory until the session restarts.

If the `torchvision::nms` error still shows, the session was not restarted after the install: run `!pip uninstall -y torchvision torchaudio`, then Runtime > Restart session.

## Clean reinstall

When an install went wrong (interrupted `pip`, mixed versions), remove everything and start again:

```python
!pip uninstall -y timecopilot torchvision torchaudio
!rm -rf /content/tc
```

Then Runtime > Restart session, and run the setup cell above.

