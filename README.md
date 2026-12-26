# F1 Telemetry Analysis

Compare two drivers, try different tyre plans, inspect a simulated strategy call and replay a recorded Grand Prix. Start with Miami 2026 for a weekend with all three views.

| View | What to try | Source |
| --- | --- | --- |
| Race Weekend | Compare Verstappen and Hadjar at matching tyre ages. Open Filters to change the compound or inspect every recorded lap. | Saved practice and qualifying timing, plus optional OpenF1 weekends |
| Strategy → Compare plans | Move a stop, compare the estimated finishing times, then open Model report to see the fitted assumptions and sensitivity grid. | Experimental, dry, free-air estimates |
| Strategy → Pit wall | Choose a shower or a virtual safety car. Watch a team revise its plan, then check the recorded 2026 and 2025 stints. | 360 offline multi-agent simulations and separate OpenF1 timing summaries |
| Replay | Watch Miami, scrub the timeline and compare two drivers’ fastest laps. | Prepared historical telemetry |

The driver pair travels with the weekend. A race recording is available only where the catalogue lists one. Other weekends retain their timing data when you switch away.

## Run the prepared application

Use Python 3.12 and Node 22.17 or later. Install the lightweight server and start it from the repository root.

```sh
python -m pip install -r requirements-serve.txt
python -m uvicorn race_strategy.service:app --host 127.0.0.1 --port 8000
```

In `frontend/.env.local` set the following values.

```dotenv
NEXT_PUBLIC_PREPARED_ONLY=true
NEXT_PUBLIC_API_BASE_URL=http://127.0.0.1:8000
```

In another terminal run `cd frontend`, `npm ci`, then `npm run dev`. Open [localhost:3000](http://localhost:3000). Set `CORS_ORIGINS` on the API if using another origin. Restart Next after changing public environment variables.

## Reading the numbers

- Practice comparisons match eligible observations at common tyre ages. Fuel, traffic and deletion status can affect the result.
- The editor starts from the same saved pit loss and wear rates as the base report. The optional practice estimate substitutes practice trends and the circuit pit-loss estimate. Archive weekends use illustrative assumptions. Editing a plan leaves the saved report unchanged.
- Time delta is reference time minus comparison time. Positive means the reference trails. Traces align by fractional lap distance, scaled to the recorded lap times. Intermediate gaps are approximate.
- On two held-out races the fitted model had 2.436 s lap MAE versus 1.115 s for a historical baseline. Use the model to explore sensitivity. It does not establish predictive improvement or estimate race position. See the [model card](docs/prerace-model-card.md).

## Raw FastF1 development

For uncached sessions, install `requirements.txt`, set `NEXT_PUBLIC_PREPARED_ONLY=false` and use `python -m uvicorn api:app --port 8000` in place of the prepared service. The replay selector exposes raw practice, qualifying, sprint and race sessions. Provider access and writable cache directories may be required. `pregenerate.py` prepares tracks. `live_race.py` is a separate optional development service.

## Checks and architecture

From the root, install `requirements-dev.txt` and run `python -m pytest tests -q`. In `frontend` run `npm test`, `npm run lint` and `npm run build`.

- [Prepared artifacts and deployment](docs/deployment.md)
- [Pit wall integration](docs/mas-integration.md) explains the static recordings, data sources and limitations. Use `/#pit-wall` to open it directly.
- [Simulator source](https://github.com/EliteGamer007/F1-Strategy-MAS/tree/experiment/multi-circuit-race-calibration) runs the agents and exports the recordings. The timing and tyre editor work independently.

Independent educational project. No affiliation with Formula 1 or the teams.

