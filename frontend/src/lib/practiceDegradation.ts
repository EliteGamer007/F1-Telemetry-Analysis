import type { Compound, StrategyModelDriver } from './strategy';
import { representativePracticeLaps, unpackTimingLaps, type TimingLap, type TimingSnapshot } from './weekendTiming.ts';

export const DRY_COMPOUNDS = ['SOFT', 'MEDIUM', 'HARD'] as const;
export const PRACTICE_SESSIONS = ['FP1', 'FP2', 'FP3'] as const;
export const MIN_DEGRADATION_LAPS = 10;

const GENERIC_SLOPES = { SOFT: 0.11, MEDIUM: 0.07, HARD: 0.045 };

export interface DegradationEvidence {
  samples: number;
  sessions: string[];
  slope: number;
  slopeSigma: number;
}

function median(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  return (sorted[Math.floor((sorted.length - 1) / 2)] + sorted[Math.floor(sorted.length / 2)]) / 2;
}

type FitLap = TimingLap & { stint: number; age: number; seconds: number };

export function practiceDegradation(snapshot: TimingSnapshot | null, driver: string, baseline?: StrategyModelDriver['compounds']) {
  const practice = PRACTICE_SESSIONS.map(session => ({
    session,
    laps: snapshot ? representativePracticeLaps(unpackTimingLaps(snapshot, session)[driver] ?? []) : [],
  }));

  const result = {} as Record<Compound, DegradationEvidence>;
  for (const compound of DRY_COMPOUNDS) {
    let samples = 0;
    const slopes: number[] = [];
    const sessions: string[] = [];
    for (const { session, laps } of practice) {
      const stints = new Map<number, FitLap[]>();
      for (const lap of laps) {
        if (!lap.eligible || lap.compound !== compound || lap.stint === null || lap.age === null || lap.age <= 0) continue;
        const stint = stints.get(lap.stint) ?? [];
        stint.push(lap as FitLap);
        stints.set(lap.stint, stint);
      }

      for (const stint of stints.values()) {
        const center = median(stint.map(lap => lap.seconds));
        const mad = median(stint.map(lap => Math.abs(lap.seconds - center)));
        const representative = stint.filter(lap => Math.abs(lap.seconds - center) <= Math.max(2.5, 4.45 * mad));
        if (new Set(representative.map(lap => lap.age)).size < 2) continue;
        samples += representative.length;
        if (!sessions.includes(session)) sessions.push(session);
        // Compare only laps on the same tyre set. Different runs can start with different fuel loads.
        for (const [index, a] of representative.entries()) {
          for (const b of representative.slice(index + 1)) {
            if (a.age !== b.age) slopes.push((b.seconds - a.seconds) / (b.age - a.age));
          }
        }
      }
    }

    const prior = baseline?.[compound]?.slope ?? GENERIC_SLOPES[compound];
    const priorSigma = baseline?.[compound]?.slope_sigma ?? 0.05;
    const fitted = slopes.length ? median(slopes) : prior;
    const weight = Math.min(1, samples / MIN_DEGRADATION_LAPS);
    const slope = weight * Math.max(0.005, Math.min(0.35, fitted)) + (1 - weight) * prior;
    const dispersion = slopes.length ? 1.4826 * median(slopes.map(slope => Math.abs(slope - fitted))) : priorSigma;
    const slopeSigma = Math.max(0.02, (1 - weight) * priorSigma + weight * Math.min(0.2, dispersion));
    result[compound] = { samples, sessions, slope: Number(slope.toFixed(4)), slopeSigma: Number(slopeSigma.toFixed(4)) };
  }
  return result;
}
