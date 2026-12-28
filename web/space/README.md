---
title: TimeCopilot for Econometrics
emoji: 📈
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.34.0
python_version: 3.12.12
app_file: app.py
startup_duration_timeout: 1h
short_description: Computing side of the TimeCopilot for Econometrics site
---

# Computing side of the TimeCopilot site

This Space runs the analyses of the site in `web/site`. It installs
[timecopilot-econometrics](https://github.com/laslo15829-cpu/timecopilot_for-Econometrics)
from GitHub and holds no copy of its code: edit `web/space` there, not here.

It answers only the requests that carry the password set in its secret
`SITE_PASSWORD`, and refuses everything while the secret is missing.
