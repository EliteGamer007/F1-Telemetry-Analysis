# Free pilot operations

Render runs Python 3.12 with `requirements-serve.txt` and `uvicorn race_strategy.service:app --host 0.0.0.0 --port $PORT --workers 1 --limit-concurrency 25` on the Free plan. Set `CORS_ORIGINS` to the exact Vercel production URL. The service keeps up to five recent archive weekends in memory, with one download in progress and one queued. Visitors can request evicted weekends again. A restart clears the cache and queue. Each browser tab keeps up to five requested archive weekends alongside the bundled examples. Per-peer API reads are limited to 120 per minute and global reads to 1,200 per minute. Render can take more than a minute to wake from idle.

On Vercel Hobby, set the project root to `frontend`, `NEXT_PUBLIC_API_BASE_URL` to the Render HTTPS URL and `NEXT_PUBLIC_PREPARED_ONLY=true` to serve prepared replays. Saved weekend timing and strategy reports work during backend outages. Strategy comparisons run in the browser. Hobby is for personal noncommercial use.

**Load another weekend** requests archived practice and Grand Prix qualifying from [OpenF1](https://openf1.org/docs/) from 2023 onward. The frontend waits for the job and retries temporary failures. Practice and qualifying arrive as the provider publishes them. The archive path excludes race laps and raw replay telemetry. Reopening an incomplete weekend after more sessions publish refreshes it after the cache expires.

To update a weekend: `python -m tools.prepare_weekend --year 2026 --round 4 --training 1,2 --cache-only`, then `python -m tools.build_prerace_report data/prepared/2026-4 --laps 57 --pit-loss 22`, inspect coverage and assumptions, then `python -m tools.publish_reports data/reports artifacts`. Copy the published reports/catalog to frontend/public/samples. Commit immutable reports before prospective race forecasts. With uncached sessions, current upstream access requires the provider's supported authentication; never put credentials in git or the public API.

Optional selected replay: `python -m tools.prepare_replay --year 2026 --round 4`. Raw cache is excluded. Revert the publishing commit to roll back. Republishing preserves old content-addressed reports. Check upstream data terms for your intended redistribution; the repository MIT license covers code, not ownership of upstream timing data.

Run `python -m pytest tests -q`, `npm --prefix frontend run lint`, `npm --prefix frontend run test` and `npm --prefix frontend run build`. CI uses local fixtures. To check a deployment against the provider, load a weekend outside the bundled samples from the production site and open Strategy from the loaded timing view.

## Production paths

- [Public frontend](https://f1-telemetry-sooty.vercel.app/) uses the `frontend` root. [Pit wall](https://f1-telemetry-sooty.vercel.app/#pit-wall) is an in-page link.
- [Prepared API health](https://f1-telemetry-api-4k13.onrender.com/health) returns the serving mode. The API serves additional archived weekends and provides a fallback for prepared files.
- Keep the Miami manifest and its eight compressed files from `artifacts/replays` in `frontend/public/replays` under their original names. The frontend test suite compares them byte-for-byte for compressed files and by content for the manifest. A replay uses at most three parallel chunk requests.
- Browser strategy experiments use a small bundled model and the existing recorded trials. See [Pit wall integration](mas-integration.md) to regenerate them. No paid compute, periodic refresh, extra database or second server is required.

## Release check

Run the Python tests and frontend tests, lint and build before merging. Open the frontend with the API offline. The bundled Miami timing, recorded replay and Pit wall should work. Then check the public API health and browser origin after deployment. Check any external archive changes with a single weekend. Keep concurrent load tests local. Site traffic and builds still count towards the respective hosting plans.
