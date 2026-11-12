import { getCircuitPitLoss } from './circuitPitLoss.ts';
import { DRY_COMPOUNDS, PRACTICE_SESSIONS, practiceDegradation } from './practiceDegradation.ts';
import type { Compound, StrategyModelDriver } from './strategy';
import type { StrategyInputs } from './strategySandbox';
import { bestRecordedLap, unpackTimingLaps, type TimingSnapshot, type TimingWeekend } from './weekendTiming.ts';

const COMPOUND_OFFSETS = { SOFT: -0.55, MEDIUM: 0, HARD: 0.55 };

export function archiveStrategy(weekend: TimingWeekend, snapshot: TimingSnapshot): StrategyInputs | null {
  const circuit = getCircuitPitLoss(weekend.year, weekend.round, weekend.event);
  if (!circuit) return null;
  const practice = PRACTICE_SESSIONS.map(session => unpackTimingLaps(snapshot, session));
  const qualifying = unpackTimingLaps(snapshot, 'Q');
  const official = snapshot.qualifying_results;
  const models: Record<string, StrategyModelDriver> = {};

  for (const code of Object.keys(snapshot.drivers)) {
    const usable = practice.flatMap(session => (session[code] ?? []).filter(lap => lap.eligible && lap.seconds !== null));
    if (!usable.length) continue;
    const times = official?.[code]?.filter((seconds): seconds is number => typeof seconds === 'number' && Number.isFinite(seconds) && seconds > 0);
    const qualifyingBest = times?.length ? Math.min(...times) : bestRecordedLap(qualifying[code] ?? [])?.seconds;
    const practiceBest = Math.min(...usable.map(lap => lap.seconds as number));
    const evidence = practiceDegradation(snapshot, code);
    const compounds = {} as StrategyModelDriver['compounds'];
    for (const compound of DRY_COMPOUNDS) {
      compounds[compound] = { offset: COMPOUND_OFFSETS[compound], slope: evidence[compound].slope, slope_sigma: evidence[compound].slopeSigma };
    }
    // Both plans use the same reference pace. Only time differences are shown for archive scenarios.
    models[code] = { base_seconds: qualifyingBest ?? practiceBest, progression: 0, compounds };
  }

  return {
    schema_version: 1,
    model: { drivers: models },
    drivers: Object.fromEntries(Object.keys(models).map(code => [code, { code }])),
    policy: {
      laps: circuit.laps, pit_loss: circuit.seconds, pit_sigma: 1.5, pit_source: circuit.basis,
      inventory_source: 'Illustrative dry inventory', inventory: { SOFT: 2, MEDIUM: 2, HARD: 2 } satisfies Record<Compound, number>,
      min_stint: 5, max_stops: 2,
    },
  };
}
