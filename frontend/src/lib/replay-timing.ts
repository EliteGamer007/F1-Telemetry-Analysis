import type { DriverRow, LapHistoryEntry, SessionData } from './api';

const SECTORS = ['S1', 'S2', 'S3'] as const;

export type TimingRow = Pick<DriverRow,
  'driver' | 'team' | 'color' | 'position' | 'compound' | 'tyreLife' | 'bestLapStr' |
  'S1' | 'S2' | 'S3' | 'S1_best' | 'S2_best' | 'S3_best' | 'gap'
> & {
  inPit?: boolean;
  retired?: boolean;
  gapDetail?: string;
  classification?: string;
};

function isObservedLap(lap: LapHistoryEntry, time: number) {
  return lap.lap > 0 && Number.isFinite(lap.trel) && lap.trel > 0 && lap.trel <= time;
}

export function getRaceLapAt(history: SessionData['lapHistory'], time: number, totalLaps?: number) {
  let completedLaps = 0;
  for (const laps of Object.values(history ?? {})) {
    for (const lap of laps) {
      if (isObservedLap(lap, time) && (lap.position === 1 || lap.lapTime > 0)) {
        completedLaps = Math.max(completedLaps, lap.lap);
      }
    }
  }
  return Math.min(completedLaps + 1, totalLaps || Infinity);
}

function displayTime(value?: string) {
  return value && value !== 'N/A' ? value : '—';
}

export function getRaceTimingAt(session: SessionData, time: number) {
  const isClassified = session.maxDuration > 0 && time >= session.maxDuration;
  const bestSectors = { S1: Infinity, S2: Infinity, S3: Infinity };
  const leaderByLap = new Map<number, { driver: string; trel: number }>();
  const observations = new Map<string, { lap?: LapHistoryEntry; inPit: boolean }>();

  for (const [driver, history] of Object.entries(session.lapHistory ?? {})) {
    let observedLap: LapHistoryEntry | undefined;
    let lastPitEvent = -Infinity;
    let inPit = false;
    for (const lap of history) {
      // Pit crossings have their own timestamps, including on an unfinished lap.
      if (typeof lap.pitInTrel === 'number' && lap.pitInTrel <= time && lap.pitInTrel > lastPitEvent) {
        lastPitEvent = lap.pitInTrel;
        inPit = true;
      }
      if (typeof lap.pitOutTrel === 'number' && lap.pitOutTrel <= time && lap.pitOutTrel >= lastPitEvent) {
        lastPitEvent = lap.pitOutTrel;
        inPit = false;
      }
      if (!isObservedLap(lap, time)) continue;

      if (!observedLap || lap.trel >= observedLap.trel) observedLap = lap;
      const leader = leaderByLap.get(lap.lap);
      if (lap.position === 1 && (!leader || lap.trel < leader.trel)) {
        leaderByLap.set(lap.lap, { driver, trel: lap.trel });
      }
      for (const sector of SECTORS) {
        const duration = Number(lap[sector]);
        if (duration > 0) bestSectors[sector] = Math.min(bestSectors[sector], duration);
      }
    }
    observations.set(driver, { lap: observedLap, inPit });
  }

  const rows: TimingRow[] = session.leaderboard.map(driver => {
    const observation = observations.get(driver.driver);
    const lap = observation?.lap;
    const classification = isClassified ? driver.status : undefined;
    const retired = classification === 'Retired';
    const leader = lap && leaderByLap.get(lap.lap);
    const hasGap = !isClassified && lap && lap.position > 0 && leader && lap.trel >= leader.trel;
    const gap = hasGap
      ? leader.driver === driver.driver ? 'LEAD' : `+${(lap.trel - leader.trel).toFixed(3)}`
      : '';

    return {
      driver: driver.driver,
      team: driver.team,
      color: driver.color,
      position: isClassified ? driver.position : lap?.position || 0,
      compound: lap?.compound || 'UNKNOWN',
      tyreLife: lap?.tyreLife ?? 0,
      bestLapStr: displayTime(lap?.lapTimeStr),
      S1: displayTime(lap?.S1),
      S2: displayTime(lap?.S2),
      S3: displayTime(lap?.S3),
      S1_best: Number(lap?.S1) === bestSectors.S1,
      S2_best: Number(lap?.S2) === bestSectors.S2,
      S3_best: Number(lap?.S3) === bestSectors.S3,
      gap,
      gapDetail: hasGap ? `Lap ${lap.lap} · to ${leader.driver} at the timing line` : undefined,
      classification,
      retired,
      inPit: !isClassified && !!observation?.inPit,
    };
  });

  rows.sort((a, b) =>
    (a.position || Infinity) - (b.position || Infinity) || a.driver.localeCompare(b.driver)
  );
  return { rows, isClassified };
}
