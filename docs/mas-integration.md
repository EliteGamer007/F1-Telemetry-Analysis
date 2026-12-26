# Bringing Silverstone decisions into F1 Telemetry Analysis

**Proposal for a later release.** The local telemetry and MAS applications remain separate. No additional service, cloud database or public agent command route is part of the current changes.

## A visitor’s first minute

1. In Miami, compare two recorded runs and open the tyre editor. The selected weekend and driver pair stay together.
2. A future **Simulation** entry offers a clearly marked Silverstone example. State the circuit, 20-lap distance, seed and preset before switching. Preserve the Miami selection on return.
3. Start at the first interesting decision, with the full race available from lap one. Select Russell on lap 5 in the seed 1 incident example. Show the previous plan, the rival’s action, the change and the eventual result. Offer a separate view of search nodes, alternatives and pruning.
4. Group radio traffic by driver and lap. Let the user jump between decisions, mute routine messages and rewind to a prior lap. Seeking must hide future information, including a verdict that arrives later.

Use the existing dark dashboard, tower, tyre colours, playback controls and keyboard-operable details. Always display **Recorded**, **Modelled** or **Simulated** next to the result. Keep measured timings separate from constructed incidents and hypothetical gains.

## Stages and acceptance criteria

| Stage | Implementation | Release check |
| --- | --- | --- |
| 1. Offline export | Keep the Python engine in the MAS repository. Add an offline exporter for seeded runs using Race and the message board. Convert commands to scheduled simulation ticks. | Two exports with identical inputs have the same ordered decisions, lap crossings and classification. Omit wall-clock timings from the equality check. |
| 2. Read-only playback | Publish versioned static files with the telemetry frontend. Translate frames into common map and timing components through a presentation adapter. | Play, pause, seek and reset work without a running Python process. A corrupted or absent chunk offers retry. Timing and Strategy still work. |
| 3. Decision inspection | Record the beliefs, alternatives, costs, selected action and eventual outcome for each strategic change. Distinguish predicted gains from observed positions. | A reviewer can explain a defensive stop and an attacking stop without a terminal. A decision with no observed outcome says so. |
| 4. Scenario coverage | Publish a few curated runs. Compare the same seed with one intervention changed. | Each run documents what was measured, fitted, assumed or scripted. Every advertised scenario has a reproducible fixture. |
| 5. Optional custom runs | Profile CPU, memory and response time locally first. Consider a bounded job on existing infrastructure only if it fits the measured spare capacity. | Keep the default static. If compute is unsuitable, offer local generation and file import. No extra paid service. |

## Data contract

Store a small manifest per run with a schema version, engine revision, circuit layout ID, model revision, seed, scenario, tick duration, lap count, tyre rules, event script, driver IDs, data provenance and ordered chunk references. Use integer ticks for the clock and explicit units for metres and seconds.

- **Frame** carries the tick, flag, weather, car positions, driver state, compound, age, last completed lap, pit status and current plan. Use reduced display samples with exact event ticks retained.
- **Event** carries a stable ID, tick, lap, category, sender, recipient and driver. Record weather changes and interventions alongside the radio.
- **Decision** carries a stable ID, triggering event, before and after plans, projected costs, rival and algorithm evidence. Link the subsequent outcome by ID. Missing evidence stays absent.
- **Checkpoint** provides enough visible state to resume at each chunk boundary. Render state as of the clock. Never reconstruct a driver’s private information from final results.

Keep simulation-only fields out of recorded session files. Recorded races use FastF1 coordinates and measured times. The simulator uses its own track geometry and seeded clock. A shared visual adapter must handle both coordinate systems, tyre vocabulary, absent sectors, lapped cars and retirements.

## Scenario and failure matrix

| Area | Cases to exercise | Invariant |
| --- | --- | --- |
| Dry baseline | Standard race, high wear, low wear, one or two stops | Valid compounds, nonnegative age, legal stints and a completed classification |
| Rival decisions | Undercut, overcut, defensive cover, same-lap rival stop, tied costs | Explain the information available at the decision tick and handle ties deterministically |
| Team coordination | Double stacking, partner already in pit lane, competing instructions | One pit box per team and a visible explanation for waiting |
| Weather | Rain onset, light and heavy rain, drying, repeated changes, rain during a stop | Respect wet-tyre rules and never select a future weather reading |
| Race control | Local yellow, safety car, manual retirement, simultaneous retirements, last-lap incident | No illegal passing under caution. Finish cleanly with zero active cars |
| Future rule extensions | Virtual safety car, red flag, restart, shortened race, sprint formats | Add distinct rule policies and fixtures before offering these in the UI |
| Evidence | Missing stints, insufficient history, different eras, unsupported circuit | Fall back to clearly labelled assumptions or disable the unsupported comparison |
| Playback | Rewind during a stop, stale chunk, missing frame, slow connection, background tab | Keep one clock, cancel obsolete loads, avoid duplicates and protect the recorded view |
| Optional interactive service | Duplicate command, rapid reset, multiple tabs, competing visitors, disconnect, resource saturation | Isolate sessions, sequence commands, bound queues, expire abandoned jobs, keep static examples available |

## Modelling and evaluation

Start with Silverstone. The current pace spread, initial tyre sets, scripted incidents and rain parameters are tuned for a short demonstration. Document them per preset. Before accepting another circuit, fit its layout, pit path, pit loss, overtaking zones, race distance and tyre model independently. Require held-out evaluation before making accuracy claims.

Check A* costs against uniform-cost search on small fixtures. Check minimax decisions against exhaustive two-ply search. Verify probability normalisation after sparse laps and a tyre change. Compare strategies under the same seeds and interventions. Report medians, ranges and unfinished runs. Do not train on simulated outcomes as if they were race observations.

## Hosting and rollback

Generate the example data offline. Load one run and the first chunk on demand. Compress, cache immutable files and prefetch at most one next chunk during playback. Avoid periodic requests and service keep-alives. Measure payload size, first usable frame, peak browser memory, dropped frames and requests per viewer before publishing. Preserve the current public API’s read budget.

For interactive experiments, keep the existing shared command server local. Any future hosted version needs isolated session ownership, input limits, origin checks, timeouts, backpressure and cancellation. Start with a single bounded worker and reject excess work gracefully. Ship behind a feature flag and retain the previous compatible manifest for rollback.
