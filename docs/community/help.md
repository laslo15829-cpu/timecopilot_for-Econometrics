# Getting help

## Issues

Report bugs and request features on the fork's [issue tracker](https://github.com/laslo15829-cpu/timecopilot_for-Econometrics/issues). Include the target (`mean` or `variance`), the call (`analyze`, `query` or `estimate`), the Python version, the LLM, and the shape of the data (number of series, frequency, length).

Questions about the upstream agent, the foundation models or the forecasting engine (`foundationforecast`) belong to [TimeCopilot](https://github.com/TimeCopilot/timecopilot/issues) and its [Discord server](https://discord.gg/7GEdHR6Pfg).

## Common problems

| Problem | Cause and fix |
|---|---|
| `RuntimeError: Could not infer the frequency` on daily returns | trading days have holidays: pass `freq="B"` |
| `OpenAIError: The api_key client option must be set` when building `TimeCopilot` | the provider needs its key, even for `estimate`; set it, or use `llm="test"` for `estimate` only |
| 403 from Google with an AI Studio key | use the `google-gla:` prefix, or `GoogleProvider(client=genai.Client(api_key=..., vertexai=False))` |
| `Task exception was never retrieved ... BaseApiClient ... '_async_httpx_client'` (google-genai 2.34) | a Google client was built without a key: put the key in the environment too, `os.environ["GOOGLE_API_KEY"] = userdata.get("GOOGLE_API_KEY")` (as in the Colab notebook) |
| `RuntimeError: This event loop is already running` in a notebook | `import nest_asyncio; nest_asyncio.apply()` |
| Colab still runs the old code after `git pull` | restart the session: Python keeps the old modules |
| Warning that a series looks like prices | the variance target needs returns: compute `100 * prices.pct_change()` |
| arch estimates look absurd | returns in fractions have a tiny variance: multiply by 100 |
| A model is "left out" in the comparison | it cannot run on the data (positive values, season, two series on the same dates, estimate only): the note names the reason |
| The variance analysis is slow | each model is re-estimated every day over 500 days; reduce `forecasters=` or `time_budget` (see [Compute time](../guide/compute-time.md)) |

## Windows

On Windows, put the code that starts the analysis under `if __name__ == "__main__":`: the optional variance models run in spawned processes, which re-import the main module.
