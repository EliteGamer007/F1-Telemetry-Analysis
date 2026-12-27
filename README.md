# F1 Telemetry Analysis

[Open the app](https://f1-telemetry-sooty.vercel.app/) · [Try the Pit Wall](https://f1-telemetry-sooty.vercel.app/#pit-wall) · [How it works](docs/mas-integration.md)

Would you pit before the rain? Compare real laps, watch four simulated teams respond to a shower, then test your own decision. The app runs on Next.js, TypeScript and FastAPI. A [Python simulator](https://github.com/EliteGamer007/F1-Strategy-MAS) produces the race recordings.

## A one-minute walkthrough

1. Open **Pit wall** with Miami, Verstappen, Changing shower and seed 42. See how the first stop changes from lap 8 in the dry to lap 5 in the shower.
2. Select **Watch simulation** to inspect the lap 4 radio call. Jump to the next call or rewind to the grid.
3. Return to the comparison and choose **Try your own call**. Test lap 3, then add a safety car from lap 4. See whether the gain survives. **Copy setup link** shares the experiment.
4. Open **Replay** for the recorded 2026 Miami Grand Prix. Compare the fastest laps under **Time delta**.

| View | What to try | Source |
| --- | --- | --- |
| Race Weekend | Compare Verstappen and Hadjar at matching tyre ages. Open Filters to change the compound or inspect every recorded lap. | Saved practice and qualifying timing, plus optional OpenF1 weekends |
| Strategy → Compare plans | Move a stop, compare the estimated finishing times, then open Model report to see the fitted assumptions and sensitivity grid. | Experimental, dry, free-air estimates |
| Strategy → Pit wall | Choose a shower or a virtual safety car. Watch a team revise its plan, then check the recorded 2026 and 2025 stints. | 360 offline multi-agent simulations and separate OpenF1 timing summaries |
| Replay | Watch Miami, scrub the timeline and compare two drivers’ fastest laps. | Prepared historical telemetry |

The driver pair travels with the weekend. The recorded Miami replay loads from static files. A missing file falls back to the API. The custom pit editor simulates 20 laps in the browser and estimates how each car’s time would change relative to the published run. A race recording is available only where the catalogue lists one. Other weekends retain their timing data when you switch away.

## Run the prepared application

Use Node 22.17 or later. For the included examples, create `frontend/.env.local` with `NEXT_PUBLIC_PREPARED_ONLY=true`, then run `npm ci` and `npm run dev` inside `frontend`. No account or API key is required.

For the optional OpenF1 weekend archive and API fallback, use Python 3.12. Start the server from the repository root.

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
- [Simulator source](https://github.com/EliteGamer007/F1-Strategy-MAS/tree/main) runs the agents and exports the recordings. The timing and tyre editor work independently.

Independent educational project. No affiliation with Formula 1 or the teams.

