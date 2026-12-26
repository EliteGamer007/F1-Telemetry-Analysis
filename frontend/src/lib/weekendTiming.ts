export type SessionCode = 'FP1' | 'FP2' | 'FP3' | 'Q';
export type LapFilter = 'matched' | 'eligible' | 'all';
export type LapAxis = 'age' | 'lap';
export const QUALIFYING_PHASES = ['Q1', 'Q2', 'Q3'] as const;
export type QualifyingPhase = typeof QUALIFYING_PHASES[number];
export type QualifyingGroup = QualifyingPhase | 'unknown';
type QualifyingResults = Record<string, [number | null, number | null, number | null]>;

export interface TimingWeekend {
  year: number;
  round: number;
  event: string;
  location: string;
  date: string;
  file: string;
  sessions: { code: string; date: string; laps: number }[];
  missing: string[];
}

type PublishedLap = [
  lap: number, stint: number | null, compound: string | null, age: number | null,
  seconds: number | null, accurate: boolean | null, deleted: boolean | null,
  pitIn: boolean | null, pitOut: boolean | null, status: string | null,
  fresh: boolean | null, eligible: boolean, phase?: QualifyingPhase | null,
];

export interface TimingDriver {
  name: string | null;
  team: string | null;
  color: string | null;
}

export interface TimingSnapshot {
  schema_version: number;
  source?: string;
  evidence?: string;
  qualifying_results?: QualifyingResults;
  drivers: Record<string, TimingDriver>;
  sessions: Partial<Record<string, Record<string, PublishedLap[]>>>;
}

export interface TimingLap {
  lap: number;
  stint: number | null;
  compound: string | null;
  age: number | null;
  seconds: number | null;
  accurate: boolean | null;
  deleted: boolean | null;
  pitIn: boolean | null;
  pitOut: boolean | null;
  status: string | null;
  fresh: boolean | null;
  eligible: boolean;
  phase: QualifyingPhase | null;
}

export interface PaceComparison {
  ages: number[];
  counts: [number, number];
  unknownDeletion: [number, number];
  medians: [number, number] | null;
  incomplete: boolean;
}

export const MIN_MATCHED_LAPS = 5;

export function unpackTimingLaps(data: TimingSnapshot, session: string): Record<string, TimingLap[]> {
  return Object.fromEntries(Object.entries(data.sessions[session] ?? {}).map(([code, rows]) => [
    code,
    rows.map(([lap, stint, compound, age, seconds, accurate, deleted, pitIn, pitOut, status, fresh, eligible, phase]) => ({
      lap, stint, compound, age, seconds, accurate, deleted, pitIn, pitOut, status, fresh, eligible,
      phase: phase && QUALIFYING_PHASES.includes(phase) ? phase : null,
    })),
  ]));
}

type TimedLap = TimingLap & { seconds: number };

function validSeconds(seconds: number | null | undefined): seconds is number {
  return typeof seconds === 'number' && Number.isFinite(seconds) && seconds > 0;
}

function hasTime(lap: TimingLap): lap is TimedLap {
  return validSeconds(lap.seconds);
}

export function isValidRecordedLap(lap: TimingLap): lap is TimedLap {
  return hasTime(lap) && lap.accurate === true && lap.deleted !== true && lap.pitIn === false && lap.pitOut === false;
}

function quickestLap(laps: TimedLap[]) {
  let best: TimedLap | null = null;
  for (const lap of laps) {
    if (!best || lap.seconds < best.seconds) best = lap;
  }
  return best;
}

export function bestRecordedLap(laps: TimingLap[]) {
  return quickestLap(laps.filter(isValidRecordedLap));
}

export function bestEligibleLap(laps: TimingLap[]) {
  return quickestLap(laps.filter(hasTime).filter(lap => lap.eligible));
}

function median(values: number[]) {
  const sorted = [...values].sort((first, second) => first - second);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function eligibleAtAge(laps: TimingLap[], compound: string) {
  return laps.filter((lap): lap is TimingLap & { age: number; seconds: number } =>
    lap.compound === compound && lap.eligible && lap.age !== null && hasTime(lap));
}

export function matchedPace(first: TimingLap[], second: TimingLap[], compound: string): PaceComparison {
  const primary = eligibleAtAge(first, compound);
  const comparison = eligibleAtAge(second, compound);
  const comparisonAges = new Set(comparison.map(lap => lap.age));
  const ages = [...new Set(primary.map(lap => lap.age).filter(age => comparisonAges.has(age)))].sort((a, b) => a - b);
  const primaryMatched = primary.filter(lap => ages.includes(lap.age));
  const comparisonMatched = comparison.filter(lap => ages.includes(lap.age));
  const counts: [number, number] = [primaryMatched.length, comparisonMatched.length];
  const unknownDeletion: [number, number] = [primaryMatched, comparisonMatched].map(
    laps => laps.filter(lap => lap.deleted === null).length,
  ) as [number, number];
  const incomplete = [...first, ...second].some(lap => lap.compound === compound && hasTime(lap)
    && (lap.accurate === null || lap.pitIn === null || lap.pitOut === null || !/^\d+$/.test(lap.status ?? '')));

  return {
    ages, counts, unknownDeletion, incomplete,
    medians: counts.every(count => count >= MIN_MATCHED_LAPS)
      ? [median(primaryMatched.map(lap => lap.seconds)), median(comparisonMatched.map(lap => lap.seconds))]
      : null,
  };
}

export function timingLaps(laps: TimingLap[], compound: string, filter: LapFilter, comparison: PaceComparison | null) {
  return laps.filter(lap => hasTime(lap) && (compound === 'ALL' || lap.compound === compound)
    && (filter === 'all' || (lap.eligible && (filter !== 'matched' ||
      (lap.age !== null && comparison?.ages.includes(lap.age))))));
}

export function representativePracticeLaps(laps: TimingLap[]) {
  const timed = laps.filter(hasTime);
  const benchmarks = new Map<string | null, number>();
  const driverBest = bestEligibleLap(timed) ?? bestRecordedLap(laps);
  for (const compound of new Set(timed.map(lap => lap.compound))) {
    const sameCompound = timed.filter(lap => lap.compound === compound);
    const best = bestEligibleLap(sameCompound) ?? bestRecordedLap(sameCompound)
      ?? driverBest ?? quickestLap(sameCompound);
    if (best) benchmarks.set(compound, Math.round(best.seconds * 1000));
  }
  return timed.filter(lap => Math.round(lap.seconds * 1000) - (benchmarks.get(lap.compound) ?? Infinity) < 10_000);
}

export function practiceTraces(laps: TimingLap[], axis: LapAxis) {
  const traces: { lap: TimedLap; coordinate: number; seconds: number }[][] = [];
  for (const lap of laps) {
    const coordinate = lap[axis];
    if (coordinate === null || !hasTime(lap)) continue;
    const point = { lap, coordinate, seconds: lap.seconds };
    const trace = traces.at(-1);
    const previous = trace?.at(-1);
    if (trace && previous && lap.stint !== null && lap.stint === previous.lap.stint
      && lap.compound === previous.lap.compound && lap.lap === previous.lap.lap + 1) {
      trace.push(point);
    } else {
      traces.push([point]);
    }
  }
  return traces;
}

export function timeScale(minTime: number, maxTime: number, pad = true) {
  const minMs = Math.round(minTime * 1000);
  const maxMs = Math.round(maxTime * 1000);
  const target = Math.max(10, (maxMs - minMs) / 7);
  const magnitude = 10 ** Math.floor(Math.log10(target));
  const step = ([1, 2, 5, 10].find(value => value * magnitude >= target) ?? 10) * magnitude;
  const padding = pad ? step / 5 : 0;
  const first = Math.floor((minMs - padding) / step);
  const last = Math.max(first + 1, Math.ceil((maxMs + padding) / step));
  return {
    min: first * step / 1000,
    max: last * step / 1000,
    step: step / 1000,
    ticks: Array.from({ length: last - first + 1 }, (_, index) => (first + index) * step / 1000),
  };
}

export function officialQualifyingLap(laps: TimingLap[], seconds: number, phase: QualifyingPhase) {
  const matching = laps.filter(hasTime).filter(lap => Math.round(lap.seconds * 1000) === Math.round(seconds * 1000));
  const samePhase = matching.filter(lap => lap.phase === phase);
  if (samePhase.length === 1) return samePhase[0];
  return matching.length === 1 && !matching[0].phase ? matching[0] : null;
}

function fastestOfficial(times: (number | null | undefined)[]) {
  const available = times.filter(validSeconds);
  return available.length ? Math.min(...available) : null;
}

export function officialQualifyingBest(laps: TimingLap[], times: QualifyingResults[string] | undefined) {
  const seconds = fastestOfficial(times ?? []);
  if (!times || seconds === null) return { seconds: null, lap: null };
  const phase = QUALIFYING_PHASES[times.indexOf(seconds)];
  return { seconds, lap: officialQualifyingLap(laps, seconds, phase) };
}

export function qualifyingBars(sessionLaps: TimingLap[], drivers: { code: string; laps: TimingLap[] }[], phases: QualifyingGroup[],
  officialResults?: QualifyingResults, compound = 'ALL') {
  const officialTimes = Object.values(officialResults ?? {});
  const reference = officialResults ? fastestOfficial(officialTimes.flat()) : bestRecordedLap(sessionLaps)?.seconds ?? null;
  return {
    reference,
    groups: phases.map(phase => {
      const phaseIndex = phase === 'unknown' ? -1 : QUALIFYING_PHASES.indexOf(phase);
      const best = phase === 'unknown' ? null : officialResults
        ? fastestOfficial(officialTimes.map(times => times[phaseIndex]))
        : bestRecordedLap(sessionLaps.filter(lap => lap.phase === phase))?.seconds ?? null;
      const bars = drivers.flatMap(driver => {
        const recordedLap = officialResults ? null : bestRecordedLap(driver.laps.filter(lap => (lap.phase ?? 'unknown') === phase));
        const seconds = officialResults ? officialResults[driver.code]?.[phaseIndex] : recordedLap?.seconds;
        if (!validSeconds(seconds) || reference === null) return [];
        const lap = officialResults && phase !== 'unknown' ? officialQualifyingLap(driver.laps, seconds, phase) : recordedLap;
        if (officialResults && compound !== 'ALL' && !lap) return [];
        const gap = (Math.round(seconds * 1000) - Math.round(reference * 1000)) / 1000;
        return [{ code: driver.code, seconds, lap, gap }];
      });
      return { phase, best, bars };
    }),
  };
}

export function formatLapTime(seconds: number | null | undefined) {
  if (seconds == null) return '—';
  const milliseconds = Math.round(seconds * 1000 + 1e-8);
  return `${Math.floor(milliseconds / 60000)}:${(milliseconds % 60000 / 1000).toFixed(3).padStart(6, '0')}`;
}

export function selectFocus(pair: { primary: string; comparison: string } | undefined, primary: string) {
  const comparison = pair?.comparison === primary ? pair.primary : pair?.comparison;
  return { primary, comparison: comparison ?? '' };
}

export function findReplay<T extends { year: number; round: number }>(list: readonly T[], key: string) {
  return list.find(item => `${item.year}-${item.round}` === key);
}
