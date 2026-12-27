# Pit wall in the telemetry app

## Try a decision

Start at Miami 2026 with Verstappen and Hadjar. Open **Strategy → Pit wall**, choose **Changing shower** and leave seed 42 selected. The coloured lines follow one car over 20 laps. Compare the first stop and finishing position with a dry race on the same grid. Open **Watch simulation** to inspect a team call, step to the next revision or restart from the grid. Click a driver in the tower to follow their calls. The age of the current tyre is measured in laps. The amber dashed line marks the simulated pit lane.

A recorded weekend, an editable estimate and a simulated race answer different questions. **Compare plans** keeps your edits while you look at Pit wall. **Replay** always uses recorded telemetry. The Pit wall uses its own clock and grid. You can link to it with `/#pit-wall`. No simulator needs to be running.

## Simulation contract

The [Python lab](https://github.com/EliteGamer007/F1-Strategy-MAS/tree/experiment/multi-circuit-race-calibration) runs four teams, eight drivers, five conditions and three random seeds for each of 24 circuit profiles. Seeds vary stochastic events. The starting tyres, drivers and grid are fixed for matched trials. The 2024 calendar provides a consistent set of layouts and reference pit losses across these experiments. Layout and calibration years can differ. Keep the independent validation races fixed when extending the timing archive.

- The browser reads `frontend/public/pit-wall/v1/index.json` only when opening Pit wall. It contains driver and circuit metadata, results, pit-entry laps, fitted tyres and aggregate validation checks.
- Playback requests only `runs/{circuit}-{seed}-{case}.json.gz`. Each file stores 0.2 s ticks, a distance-sampled racing line, pit lane, starting plans, frames, events and results. Frames are at most ten ticks apart. Positions are interpolated. Radio and plan changes appear at their original ticks. Rewinding hides subsequent events.
- The timing tower uses distance until cars finish, then the simulator’s classification. Stint lengths on the overview use pit entry as the boundary. Estimates at a decision can differ from the eventual outcome.
- This publication is about 14.6 MB on disk. The summary is 114 KB, a recording is 34–49 KB, and opening real races reads a separate 96 KB file. These are file sizes before any HTTP compression. There is no per-visitor simulation, polling, database, live data subscription or additional Render service. Requests still count towards static hosting limits.

To regenerate, run the following from the lab checkout. Use a temporary directory for review before replacing the published set.

```sh
python -m tools.export_playback ../F1-Telemetry-Analysis/frontend/public/pit-wall/v1 --workers 3
```

The exporter checks the result of each run against the independent trial file. Run `npm test` from the telemetry frontend to check all 360 recordings, filenames, finishes and tyre stops. `npm run lint` and `npm run build` check the client. A missing or mismatched file leaves a retry and a path back to the rest of the app.

## Recorded timing

**Real races** compares 23 sessions with usable timing in 2026 and 24 in 2025 by circuit ID and driver code. Bahrain and Jeddah have no qualifying 2026 lap sample in this snapshot. Madrid and Sepang have recorded timing only. The app flags missing sessions and partial timing. Drivers can retire early. A count through the final observed lap does not establish race completion. Stint starts may reflect interruptions or tyre changes outside a normal pit stop. Best and median lap durations include pit and caution laps. Different regulations and race conditions limit comparisons across seasons. These summaries do not provide full telemetry traces.

From the telemetry repository root, choose a cache outside the checkout.

```sh
python tools/publish_seasons.py --cache ../openf1-cache --download
python tools/publish_seasons.py --cache ../openf1-cache
```

The first command downloads missing historical sessions at a controlled rate. The second rebuilds from the cache alone. Only the per-driver summaries are published. [OpenF1](https://openf1.org/docs/) supplied the session, driver, lap and stint data. The filtered and aggregated OpenF1 data is shared under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The simulator adapts racing lines from [MultiViewer](https://api.multiviewer.app/api/v1/circuits/39/2024) and [FastF1](https://docs.fastf1.dev/). See [the lab’s data and validation notes](https://github.com/EliteGamer007/F1-Strategy-MAS/blob/experiment/multi-circuit-race-calibration/docs/CIRCUITS.md) for assumptions, calibration, held-out timing and experimental limitations.
