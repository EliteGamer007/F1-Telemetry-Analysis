import type { Compound, PreRaceReport, StrategyDriver, StrategyModelDriver, StrategyPolicy } from './strategy';

const COMPOUNDS: readonly Compound[] = ['SOFT', 'MEDIUM', 'HARD'];
const POLICY_UNAVAILABLE = 'The race distance or tyre policy is unavailable for this report.';
const MODEL_UNAVAILABLE = 'The pre-race pace model is unavailable for this driver.';
const DRAW_COUNT = 256;

export interface ManualPlan {
  compounds: Compound[];
  pits: number[];
}

export type StrategyInputs = Pick<PreRaceReport, 'schema_version' | 'model' | 'policy'> & {
  drivers: Record<string, Pick<StrategyDriver, 'code'>>;
};

export function pitLapBounds(pits: number[], index: number, laps: number, minimumStint: number) {
  return { min: (pits[index - 1] ?? 0) + minimumStint, max: (pits[index + 1] ?? laps) - minimumStint };
}

export function movePitLap(pits: number[], index: number, lap: number, laps: number, minimumStint: number) {
  const { min, max } = pitLapBounds(pits, index, laps, minimumStint);
  const target = Math.min(max, Math.max(min, Math.round(lap)));
  return pits.map((existing, stop) => stop === index ? target : existing);
}

export interface SandboxAssumptions {
  degradation: number;
  pitLoss: number;
}

export interface SandboxComparison {
  secondsA: number;
  secondsB: number;
  deltaSeconds: number;
  p10Delta: number;
  p90Delta: number;
  trace: { lap: number; deltaSeconds: number }[];
}

export interface SandboxResult {
  errorA: string | null;
  errorB: string | null;
  errorAssumptions: string | null;
  unavailable: string | null;
  comparison: SandboxComparison | null;
}

type SandboxPolicy = StrategyPolicy & Required<Pick<StrategyPolicy, 'min_stint' | 'max_stops' | 'inventory'>>;
type AvailableModel = StrategyModelDriver & { base_seconds: number };

function isCompound(value: string): value is Compound {
  return COMPOUNDS.some(compound => compound === value);
}

function hasSandboxPolicy(policy: StrategyPolicy | undefined): policy is SandboxPolicy {
  if (!policy) return false;
  const { laps, min_stint, max_stops, inventory, pit_sigma } = policy;
  return Number.isInteger(laps) && laps >= 6 && laps <= 90
    && typeof min_stint === 'number' && Number.isInteger(min_stint) && min_stint >= 1 && min_stint <= laps / 2
    && (max_stops === 1 || max_stops === 2)
    && Number.isFinite(pit_sigma) && pit_sigma >= 0 && pit_sigma <= 20
    && !!inventory && typeof inventory === 'object' && !Array.isArray(inventory)
    && Object.entries(inventory).every(([compound, count]) =>
      isCompound(compound) && Number.isInteger(count) && count >= 0 && count <= 3,
    );
}

function hasDriverModel(driver: StrategyModelDriver | undefined): driver is AvailableModel {
  return !!driver && typeof driver.base_seconds === 'number' && Number.isFinite(driver.base_seconds)
    && Number.isFinite(driver.progression)
    && COMPOUNDS.every(compound => {
      const data = driver.compounds?.[compound];
      return !!data && Number.isFinite(data.offset) && Number.isFinite(data.slope) && data.slope >= 0
        && Number.isFinite(data.slope_sigma) && data.slope_sigma >= 0;
    });
}

function planError(policy: SandboxPolicy, plan: ManualPlan): string | null {
  const { compounds, pits } = plan;
  if (pits.length < 1 || pits.length > policy.max_stops) {
    return policy.max_stops === 1 ? 'Choose one pit stop.' : 'Choose one or two pit stops.';
  }
  if (compounds.length !== pits.length + 1) return 'Choose one compound per stint.';
  if (compounds.some(compound => !isCompound(compound))) return 'Choose only dry compounds.';
  if (new Set(compounds).size < 2) return 'Use at least two different dry compounds.';
  for (const compound of COMPOUNDS) {
    const needed = compounds.filter(stint => stint === compound).length;
    const available = policy.inventory[compound] ?? 0;
    if (needed > available) {
      return `This plan needs ${needed} fresh ${compound} sets. The assumed inventory has ${available}.`;
    }
  }
  if (pits.some(pit => !Number.isInteger(pit))) return 'Enter each stop as a whole lap number.';
  if (pits.some(pit => pit <= 0 || pit >= policy.laps)) return 'Choose pit laps within the race distance.';
  if (pits.some((pit, index) => index > 0 && pit <= pits[index - 1])) return 'Enter pit laps in increasing order.';
  let start = 0;
  for (const end of [...pits, policy.laps]) {
    if (end - start < policy.min_stint) return `Each stint needs at least ${policy.min_stint} laps.`;
    start = end;
  }
  return null;
}

export function validateManualPlan(report: StrategyInputs, driverCode: string, plan: ManualPlan): string | null {
  if (report.schema_version !== 1 || !hasSandboxPolicy(report.policy)) return POLICY_UNAVAILABLE;
  if (!report.drivers?.[driverCode]) return MODEL_UNAVAILABLE;
  return planError(report.policy, plan);
}

function assumptionsError({ degradation, pitLoss }: SandboxAssumptions): string | null {
  if (!Number.isFinite(degradation) || degradation <= 0) return 'Enter a positive degradation multiplier.';
  if (!Number.isFinite(pitLoss) || pitLoss < 5 || pitLoss > 120) return 'Enter a pit loss between 5 and 120 seconds.';
  return null;
}

function sumLapNumbers(laps: number) {
  return laps * (laps + 1) / 2;
}

function scorePlan(plan: ManualPlan, driver: AvailableModel, laps: number, assumptions: SandboxAssumptions) {
  const tyreAges = { SOFT: 0, MEDIUM: 0, HARD: 0 };
  const tyreLaps = { SOFT: 0, MEDIUM: 0, HARD: 0 };
  const lapCosts: number[] = [];
  let start = 0;
  for (const [index, compound] of plan.compounds.entries()) {
    const pit = plan.pits[index];
    const end = pit ?? laps;
    const length = end - start;
    const { offset, slope } = driver.compounds[compound];
    tyreAges[compound] += sumLapNumbers(length);
    tyreLaps[compound] += length;
    for (let lap = start + 1; lap <= end; lap++) {
      // The old tyres run the pit lap. Charge the stop at its end and reset age next lap.
      lapCosts.push(offset + slope * assumptions.degradation * (lap - start) + (lap === pit ? assumptions.pitLoss : 0));
    }
    start = end;
  }

  let seconds = laps * driver.base_seconds + driver.progression * sumLapNumbers(laps);
  for (const compound of COMPOUNDS) {
    const { offset, slope } = driver.compounds[compound];
    seconds += tyreLaps[compound] * offset + tyreAges[compound] * (slope * assumptions.degradation);
  }
  const stops = plan.pits.length;
  seconds += stops * assumptions.pitLoss;
  return { seconds, tyreAges, stops, lapCosts };
}

function standardNormalSampler() {
  // Park–Miller uniforms and a Box–Muller transform make this repeatable across renders.
  let state = 42;
  const uniform = () => {
    state = state * 16807 % 2147483647;
    return state / 2147483647;
  };
  return () => Math.sqrt(-2 * Math.log(uniform())) * Math.cos(2 * Math.PI * uniform());
}

function quantile(sorted: number[], percentile: number): number {
  const position = (sorted.length - 1) * percentile;
  const lower = Math.floor(position);
  return sorted[lower] + (sorted[Math.ceil(position)] - sorted[lower]) * (position - lower);
}

function pairedDeltas(
  driver: AvailableModel,
  pitSigma: number,
  degradation: number,
  a: ReturnType<typeof scorePlan>,
  b: ReturnType<typeof scorePlan>,
): number[] {
  const slopeEffects = COMPOUNDS.map(compound => {
    const { slope, slope_sigma } = driver.compounds[compound];
    const mean = slope * degradation;
    const relative = slope_sigma * degradation / Math.max(mean, 0.001);
    return {
      weight: (b.tyreAges[compound] - a.tyreAges[compound]) * mean,
      logSigma: Math.sqrt(Math.log1p(relative ** 2)),
    };
  });
  const pitEffect = (b.stops - a.stops) * pitSigma;
  const central = b.seconds - a.seconds;
  const normal = standardNormalSampler();
  // Match the Python planner's centered lognormal slopes and normal pit-loss noise.
  // This seed uses a separate browser random stream. Shared pace and lap noise cancel.
  return Array.from({ length: DRAW_COUNT }, () => {
    let delta = central;
    for (const { weight, logSigma } of slopeEffects) {
      delta += weight * Math.expm1(normal() * logSigma - 0.5 * logSigma ** 2);
    }
    return delta + pitEffect * normal();
  }).sort((left, right) => left - right);
}

export function comparePlans(
  report: StrategyInputs,
  driverCode: string,
  planA: ManualPlan,
  planB: ManualPlan,
  assumptions: SandboxAssumptions,
): SandboxResult {
  const result: SandboxResult = {
    errorA: null, errorB: null, errorAssumptions: null, unavailable: null, comparison: null,
  };
  const policy = report.policy;
  if (report.schema_version !== 1 || !hasSandboxPolicy(policy)) {
    return { ...result, unavailable: POLICY_UNAVAILABLE };
  }
  result.errorA = planError(policy, planA);
  result.errorB = planError(policy, planB);
  result.errorAssumptions = assumptionsError(assumptions);
  const driver = report.model?.drivers?.[driverCode];
  if (!report.drivers?.[driverCode] || !hasDriverModel(driver)) return { ...result, unavailable: MODEL_UNAVAILABLE };
  if (result.errorA || result.errorB || result.errorAssumptions) return result;

  const a = scorePlan(planA, driver, policy.laps, assumptions);
  const b = scorePlan(planB, driver, policy.laps, assumptions);
  const deltaSeconds = b.seconds - a.seconds;
  const draws = pairedDeltas(driver, policy.pit_sigma, assumptions.degradation, a, b);
  const p10Delta = quantile(draws, 0.1);
  const p90Delta = quantile(draws, 0.9);
  if (![a.seconds, b.seconds, deltaSeconds, p10Delta, p90Delta].every(Number.isFinite)) {
    return { ...result, errorAssumptions: 'These assumptions produce a time outside the modeled range.' };
  }

  let cumulative = 0;
  const trace = b.lapCosts.map((cost, index) => {
    cumulative += cost - a.lapCosts[index];
    return { lap: index + 1, deltaSeconds: cumulative };
  });
  // Use the race total at the finish to eliminate accumulation error in exact ties.
  trace[trace.length - 1].deltaSeconds = deltaSeconds;
  return { ...result, comparison: { secondsA: a.seconds, secondsB: b.seconds, deltaSeconds, p10Delta, p90Delta, trace } };
}

export function planAssumptions(saved: number, circuit: number | undefined, practice: boolean) {
  return { pitLoss: practice ? circuit ?? saved : saved, practice };
}
