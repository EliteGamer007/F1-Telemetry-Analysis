"""Export the Python lab's lap model and matched weather to a small client snapshot."""
import argparse
import gzip
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CLIENT = ROOT / "frontend" / "src" / "lib"


def conditions(path):
    frames = json.loads(gzip.decompress(path.read_bytes()))["frames"]
    wetness = [0.0] * 20
    ticks = [0] * 20
    for frame, following in zip(frames, frames[1:]):
        tick, lap, _, wet, _ = frame
        dt = following[0] - tick
        # The leader's lap clock includes time after the first finisher.
        if frame[2] != "CHEQUERED":
            wetness[lap - 1] += wet * dt
            ticks[lap - 1] += dt
    return [round(w / n, 1) for w, n in zip(wetness, ticks)]


def main(lab):
    sys.path.insert(0, str(lab.resolve()))
    from sim.circuits import circuits
    from sim.model import DATA, LapModel, PACE_SPREAD, WEAR_LEVELS
    from sim.pitwall import WARMUP, PROFILES

    model = LapModel()
    grid = {}
    for team in json.loads((DATA / "teams.json").read_text()):
        for d in team["drivers"]:
            code = d["code"]
            grid[code] = dict(slot=d["real_grid"], wear=WEAR_LEVELS[d["wear_level"]],
                              pace=model.driver_offsets[code] * PACE_SPREAD)
    tracks = {}
    for key, profile in circuits().items():
        m = LapModel(circuit=key, setup=PROFILES["standard"])
        tracks[key] = dict(base=m.base, fuel=m.fuel, passing=m.overtake_advantage,
                           traffic=m.traffic_penalty, length=profile["length"], sc=m.safety_car_pit_loss,
                           wear={t[0]: v.wear for t, v in m.tyres.items()})
    tyres = {t[0]: dict(offset=v.offset, life=v.life, warmup=WARMUP[t]) for t, v in model.tyres.items()}
    rain, finishes = {}, {}
    for path in sorted((ROOT / "frontend/public/pit-wall/v1/runs").glob("*.gz")):
        key = path.name.split(".")[0]
        results = json.loads(gzip.decompress(path.read_bytes()))["results"]
        finishes[key] = {code: car["time"] for code, car in results.items()}
        if path.name.endswith(("-mixed.json.gz", "-shower.json.gz")):
            rain[key] = conditions(path)
    assert len(finishes) == 360
    assert len(tracks) == 24 and len(rain) == 144 and len(grid) == 8
    data = dict(tracks=tracks, tyres=tyres, grid=grid, rain=rain, finishes=finishes)
    (CLIENT / "browserModel.json").write_text(json.dumps(data, sort_keys=True, separators=(",", ":"))+"\n")
    # Cross-language fixtures are kept outside the shipped app.
    samples = []
    for key in tracks:
        for n, t in enumerate(model.tyres):
            age = [1, 7, 14, 1, 17][n]
            temp = 22 + n * 8
            lap = age + 1
            wet = 0.19 * n
            wear = [1, 1.5][n % 2]
            m = LapModel(circuit=key, setup=PROFILES["standard"], track_c=temp)
            samples.append([key, t[0], age, lap, temp, wet, wear, m.lap_time(t, age, lap, wear, rain=wet)])
    (ROOT / "frontend/tests/pace-samples.json").write_text(json.dumps(samples)+"\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("lab", type=Path)
    main(parser.parse_args().lab)
