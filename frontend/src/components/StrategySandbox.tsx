'use client';

import { useEffect, useMemo, useRef, useState } from 'react';
import timingIndex from '../../public/samples/timing/index.json';
import { archiveStrategy } from '@/lib/archiveStrategy';
import type { LoadedWeekend } from '@/lib/archiveTiming';
import { getCircuitPitLoss, type CircuitPitLoss } from '@/lib/circuitPitLoss';
import { DRY_COMPOUNDS, MIN_DEGRADATION_LAPS, practiceDegradation } from '@/lib/practiceDegradation';
import {
  loadPreRaceReport,
  loadStrategyCatalog,
  type Compound,
  type PreRaceReport,
  type StrategyCatalog,
  type StrategyDriver,
  type Weekend,
} from '@/lib/strategy';
import PreRaceStrategy from './PreRaceStrategy';
import { comparePlans, planAssumptions, pitLapBounds, type ManualPlan, type StrategyInputs } from '@/lib/strategySandbox';
import type { TimingSnapshot } from '@/lib/weekendTiming';
import StrategyDeltaChart, { signedSeconds } from './StrategyDeltaChart';
import StintTimeline from './StintTimeline';

const PANEL = 'rounded-lg border border-white/10 bg-white/[0.025] p-4 sm:p-5';
const FIELD = 'w-full min-w-0 rounded-md border border-white/15 bg-[#171720] px-2.5 py-2 text-sm text-white focus-visible:ring-2 focus-visible:ring-rose-400';
const BUTTON = 'rounded-md border border-white/15 bg-white/5 px-3 py-2 text-xs font-medium text-zinc-200 hover:bg-white/10';

export interface SandboxTarget {
  year: number;
  round: number;
  driver: string;
}

function weekendKey(event: { year: number; round: number }) {
  return `${event.year}-${event.round}`;
}

function planKey(plan: ManualPlan) {
  return `${plan.compounds.join('-')}:${plan.pits.join('-')}`;
}

function planLabel(plan: ManualPlan) {
  const tyres = plan.compounds.map(compound => compound[0]).join(' → ');
  return `${tyres} · ${plan.pits.map(lap => `L${lap}`).join(' / ')}`;
}

function elapsed(seconds: number) {
  const tenths = Math.round(seconds * 10);
  const minutes = Math.floor(tenths / 600);
  return `${minutes}:${((tenths % 600) / 10).toFixed(1).padStart(4, '0')}`;
}

async function readSavedCatalog() {
  const response = await fetch('/samples/catalog.json');
  if (!response.ok) throw new Error('Saved catalog unavailable');
  const catalog: StrategyCatalog = await response.json();
  if (!Array.isArray(catalog.weekends)) throw new Error('Saved catalog is incomplete');
  return catalog;
}

async function readSnapshot(weekend: Weekend): Promise<PreRaceReport> {
  if (weekend.file) {
    try {
      const response = await fetch(`/samples/reports/${encodeURIComponent(weekend.file)}`);
      if (!response.ok) throw new Error('Saved snapshot unavailable');
      const report: PreRaceReport = await response.json();
      if (report.schema_version !== 1 || weekendKey(report) !== weekendKey(weekend) || !report.drivers) {
        throw new Error('Saved snapshot does not match this weekend');
      }
      return report;
    } catch {
      // Published API artifacts are also supported when the local sample is absent.
    }
  }
  return (await loadPreRaceReport(weekend.year, weekend.round)).data;
}

async function readPracticeTiming(weekend: Weekend): Promise<TimingSnapshot | null> {
  const entry = timingIndex.weekends.find(item => weekendKey(item) === weekendKey(weekend));
  if (!entry) return null;
  try {
    const response = await fetch(`/samples/timing/${encodeURIComponent(entry.file)}`);
    return response.ok ? await response.json() : null;
  } catch {
    return null;
  }
}

type PlanDriver = Pick<StrategyDriver, 'code' | 'name' | 'scenarios'>;

function suggestedPlans(driver: PlanDriver, laps: number) {
  const distinct = new Map<string, ManualPlan>();
  const base = driver.scenarios['base:base'] ?? [];
  for (const scenario of [base, ...Object.values(driver.scenarios)]) {
    for (const plan of scenario) {
      distinct.set(planKey(plan), { compounds: plan.compounds, pits: plan.pits });
    }
  }
  if (distinct.size) return [...distinct.values()];
  return [
    { compounds: ['MEDIUM', 'HARD'] as Compound[], pits: [Math.round(laps * 0.44)] },
    { compounds: ['SOFT', 'MEDIUM', 'HARD'] as Compound[], pits: [Math.round(laps * 0.25), Math.round(laps * 0.59)] },
  ];
}

function initialPlans(driver: PlanDriver, laps: number) {
  const suggestions = suggestedPlans(driver, laps);
  const a = suggestions[0] ?? { compounds: ['MEDIUM', 'HARD'] as Compound[], pits: [Math.floor(laps / 2)] };
  const b = suggestions.find(plan => plan.pits.length !== a.pits.length) ?? suggestions[1] ?? a;
  return { a, b };
}

interface PlanEditorProps {
  letter: 'A' | 'B';
  plan: ManualPlan;
  onChange: (plan: ManualPlan) => void;
  suggestions: ManualPlan[];
  laps: number;
  minimumStint: number;
  maxStops: number;
  error: string | null;
  seconds?: number;
  delta?: number;
}

function PlanEditor({ letter, plan, onChange, suggestions, laps, minimumStint, maxStops, error, seconds, delta }: PlanEditorProps) {
  const selected = suggestions.some(p => planKey(p) === planKey(plan)) ? planKey(plan) : '';
  const errorId = `plan-${letter.toLowerCase()}-error`;
  const validation = { 'aria-invalid': Boolean(error), 'aria-describedby': error ? errorId : undefined };
  const changeStops = (stops: number) => {
    const prepared = suggestions.find(candidate => candidate.pits.length === stops);
    if (prepared) {
      onChange(prepared);
      return;
    }
    onChange({
      compounds: stops === 1 ? ['MEDIUM', 'HARD'] : ['MEDIUM', 'HARD', 'MEDIUM'],
      pits: Array.from({ length: stops }, (_, i) => Math.round(laps * (i + 1) / (stops + 1))),
    });
  };
  return (
    <section className={`${PANEL}${error ? ' ring-1 ring-rose-400/60' : ''}`} aria-label={`Edit Plan ${letter}`}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-semibold">Plan {letter} <span className="ml-1 text-xs font-normal text-zinc-400">{letter === 'A' ? 'Reference' : 'Comparison'}</span></h2>
        <div className="flex flex-wrap items-baseline gap-2 font-mono text-sm text-zinc-300">
          {delta !== undefined && <span className="text-xs text-rose-200">{signedSeconds(delta)} vs A</span>}
          <span>{seconds !== undefined ? elapsed(seconds) : '—'}</span>
        </div>
      </div>
      <div className="mt-4 grid grid-cols-[minmax(0,1fr)_6rem] gap-2">
        <label className="min-w-0 text-xs text-zinc-400">
          Starting plan
          <select className={`${FIELD} mt-1`} aria-label={`Plan ${letter} starting plan`} value={selected} onChange={event => {
            const preset = suggestions.find(candidate => planKey(candidate) === event.currentTarget.value);
            if (preset) onChange(preset);
          }}>
            <option value="" disabled>Custom plan</option>
            {suggestions.map(candidate => <option key={planKey(candidate)} value={planKey(candidate)}>{planLabel(candidate)}</option>)}
          </select>
        </label>
        <label className="text-xs text-zinc-400">
          Stops
          <select className={`${FIELD} mt-1`} aria-label={`Plan ${letter} stops`} value={plan.pits.length} onChange={event => changeStops(Number(event.currentTarget.value))}>
            <option value={1}>1 stop</option>
            {maxStops >= 2 && <option value={2}>2 stops</option>}
          </select>
        </label>
      </div>
      <div className="mt-4 grid gap-2" style={{ gridTemplateColumns: `repeat(${plan.compounds.length}, minmax(0, 1fr))` }}>
        {plan.compounds.map((compound, i) => (
          <label key={i} className="text-xs text-zinc-400">
            {i === 0 ? 'Start tyre' : `Tyre after stop ${i}`}
            <select {...validation} className={`${FIELD} mt-1`} aria-label={`Plan ${letter} tyre ${i + 1}`} value={compound} onChange={event => {
              const tyre = event.currentTarget.value as Compound;
              onChange({ ...plan, compounds: plan.compounds.map((existing, index) => i === index ? tyre : existing) });
            }}>
              {DRY_COMPOUNDS.map(tyre => <option key={tyre} value={tyre}>{tyre[0] + tyre.slice(1).toLowerCase()}</option>)}
            </select>
          </label>
        ))}
      </div>
      <div className="mt-3 grid grid-cols-2 gap-2">
        {plan.pits.map((lap, i) => (
          <label key={i} className="text-xs text-zinc-400">
            {plan.pits.length === 1 ? 'Pit after lap' : `Stop ${i + 1} after lap`}
            <input
              {...validation}
              className={`${FIELD} mt-1 font-mono`}
              type="number"
              aria-label={`Plan ${letter} stop ${i + 1} lap`}
              {...pitLapBounds(plan.pits, i, laps, minimumStint)}
              step={1}
              value={Number.isFinite(lap) ? lap : ''}
              onChange={event => {
                const value = event.currentTarget.valueAsNumber;
                onChange({ ...plan, pits: plan.pits.map((existing, index) => index === i ? value : existing) });
              }}
            />
          </label>
        ))}
      </div>
      <div className="mt-4 min-h-12">
        {error ? <p id={errorId} role="alert" className="rounded-md bg-rose-500/10 px-3 py-2 text-xs leading-relaxed text-rose-200">{error}</p> : <StintTimeline letter={letter} plan={plan} laps={laps} minimumStint={minimumStint} onChange={onChange} />}
      </div>
    </section>
  );
}

function CompareWorkspace({ report, driver, snapshot, circuit, archived }: {
  report: StrategyInputs;
  driver: PlanDriver;
  snapshot: TimingSnapshot | null;
  circuit?: CircuitPitLoss;
  archived: boolean;
}) {
  const [plans, setPlans] = useState(() => initialPlans(driver, report.policy.laps));
  const [degradation, setDegradation] = useState(1);
  const [usePractice, setUsePractice] = useState(archived);
  const { pitLoss, practice } = planAssumptions(report.policy.pit_loss, circuit?.seconds, usePractice);
  const suggestions = useMemo(() => suggestedPlans(driver, report.policy.laps), [driver, report.policy.laps]);
  const base = report.model?.drivers[driver.code];
  const evidence = useMemo(() => practiceDegradation(snapshot, driver.code, archived ? undefined : base?.compounds), [snapshot, driver.code, base, archived]);
  const fitted = useMemo(() => {
    if (!base || archived || !practice) return report;
    const compounds = { ...base.compounds };
    for (const compound of DRY_COMPOUNDS) {
      compounds[compound] = { ...base.compounds[compound], slope: evidence[compound].slope, slope_sigma: evidence[compound].slopeSigma };
    }
    return { ...report, model: { drivers: { ...report.model?.drivers, [driver.code]: { ...base, compounds } } } };
  }, [base, archived, report, evidence, driver.code, practice]);
  const { comparison, errorA, errorB, unavailable } = useMemo(() => comparePlans(fitted, driver.code, plans.a, plans.b, { degradation, pitLoss }), [fitted, driver.code, plans, degradation, pitLoss]);
  const margin = comparison ? Number(Math.abs(comparison.deltaSeconds).toFixed(2)) : 0;
  const summary = comparison && (margin === 0 ? 'Equal modeled time' : `Plan ${comparison.deltaSeconds < 0 ? 'B' : 'A'} is ${margin.toFixed(2)} s quicker`);
  const rangeCrossesZero = comparison && comparison.p10Delta < 0 && comparison.p90Delta > 0;

  if (unavailable) return <p className={`${PANEL} text-sm text-zinc-300`}>{unavailable}</p>;

  return (
    <div className="space-y-4">
      {comparison ? (
        <section className="flex flex-wrap items-baseline justify-between gap-2 rounded-lg border border-white/10 border-l-[3px] border-l-red-500 bg-[#14161a] px-4 py-3" aria-label="Modeled finish comparison">
          <p aria-live="polite" className="text-xl font-semibold text-white">{summary}</p>
          <p className="font-mono text-xs text-zinc-300">Model range (middle 80%) · {signedSeconds(comparison.p10Delta)} to {signedSeconds(comparison.p90Delta)}</p>
          {rangeCrossesZero && <p className="w-full text-xs text-zinc-400">Either plan can be quicker within the model range.</p>}
        </section>
      ) : <p role="status" className={`${PANEL} text-sm text-zinc-300`}>Check the highlighted plan to see the comparison.</p>}

      <details className={PANEL}>
        <summary className="cursor-pointer text-sm font-semibold">
          Assumptions <span className="ml-2 text-xs font-normal text-zinc-400">{practice ? 'Practice estimates' : 'Saved model'} · {pitLoss.toFixed(2)} s per stop · {Math.round(degradation * 100)}% degradation</span>
        </summary>
        <section className="mt-4" aria-label="Assumptions for both plans">
        <div className="flex flex-wrap items-center justify-between gap-2">
          {!archived && <label className="flex flex-wrap items-center gap-2 text-xs text-zinc-300">
            Estimate source
            <select className={BUTTON + ' bg-zinc-900'} value={practice ? 'practice' : 'saved'} onChange={e => setUsePractice(e.target.value === 'practice')}>
              <option value="saved">Saved report model</option>
              <option value="practice" disabled={!snapshot}>Practice trends &amp; circuit estimate</option>
            </select>
          </label>}
          <span className="text-xs text-zinc-400">{report.policy.laps} laps · dry track · free air</span>
        </div>
        <div className="mt-3 grid gap-3 sm:grid-cols-[minmax(0,1fr)_10rem]">
          <label className="text-xs text-zinc-400">
            <span className="flex justify-between gap-2">Tyre degradation <output className="font-mono text-zinc-100">{Math.round(degradation * 100)}%</output></span>
            <input className="mt-3 w-full accent-rose-400 focus-visible:ring-2 focus-visible:ring-rose-400" type="range" min={0.5} max={1.75} step={0.01} value={degradation} onChange={event => setDegradation(event.currentTarget.valueAsNumber)} aria-label="Tyre degradation" />
          </label>
          <div className="text-xs text-zinc-400">
            <p>Green-flag pit loss</p>
            <p className="mt-1 font-mono text-lg text-zinc-100">{pitLoss.toFixed(2)} s<span className="ml-1 font-sans text-[11px] text-zinc-400">/ stop</span></p>
            {practice && circuit ? <a className="text-rose-300 underline underline-offset-2" href={circuit.sourceUrl}>{circuit.basis}</a> : <p>Saved race assumption</p>}
          </div>
        </div>
        <div className="mt-4 grid gap-2 sm:grid-cols-3" aria-label="Tyre degradation evidence by compound">
          {DRY_COMPOUNDS.map(compound => {
            const { samples, sessions } = evidence[compound];
            const slope = fitted.model?.drivers[driver.code]?.compounds[compound].slope ?? 0;
            return <div key={compound} className="rounded-md border border-white/10 bg-black/15 px-3 py-2 text-xs">
              <p className="flex items-baseline justify-between gap-2"><span className="capitalize text-zinc-300">{compound.toLowerCase()}</span><span className="font-mono text-zinc-100">+{(slope * degradation).toFixed(3)} s/lap</span></p>
              <p className="mt-1 text-zinc-400">{samples} representative {samples === 1 ? 'lap' : 'laps'}{sessions.length ? ` · ${sessions.join(' + ')}` : ''}</p>
              {practice && samples < MIN_DEGRADATION_LAPS && <p className="mt-1 text-amber-200">{samples ? 'Low sample · blended estimate' : 'No usable stint · baseline estimate'}</p>}
            </div>;
          })}
        </div>
        <details className="mt-3 text-xs leading-relaxed text-zinc-400">
          <summary className="w-fit cursor-pointer text-zinc-300">Assumptions and available tyres</summary>
          <p className="mt-2">{report.policy.inventory_source}. Each stint uses a fresh set. The dry-race policy requires at least two compounds and {report.policy.min_stint ?? 5} laps per stint.</p>
          <p className="mt-1">The saved model uses the report’s wear rates and pit loss. In practice mode, degradation at 100% uses the median within-stint pace trend across available practice sessions. With fewer than {MIN_DEGRADATION_LAPS} representative laps on a compound, the model blends the trend with its baseline. Fuel, traffic and track conditions can influence the trend.</p>
          {archived && <p className="mt-1">Archive scenarios use assumed compound pace gaps, fresh-set inventory and a dry, uninterrupted race.</p>}
        </details>
        </section>
      </details>

      <div className="flex flex-wrap items-center gap-2">
        <button type="button" className={BUTTON} onClick={() => setPlans(previous => ({ ...previous, b: previous.a }))}>Copy A to B</button>
        <button type="button" className={BUTTON} onClick={() => setPlans(previous => ({ a: previous.b, b: previous.a }))}>Swap plans</button>
        <button type="button" className={`${BUTTON} sm:ml-auto`} onClick={() => {
          setPlans(initialPlans(driver, report.policy.laps));
          setDegradation(1);
          setUsePractice(archived);
        }}>Reset comparison</button>
      </div>

      <div className="grid gap-3 lg:grid-cols-2">
        <PlanEditor letter="A" plan={plans.a} onChange={a => setPlans(previous => ({ ...previous, a }))} suggestions={suggestions} laps={report.policy.laps} minimumStint={report.policy.min_stint ?? 5} maxStops={report.policy.max_stops ?? 2} error={errorA} seconds={archived ? undefined : comparison?.secondsA} />
        <PlanEditor letter="B" plan={plans.b} onChange={b => setPlans(previous => ({ ...previous, b }))} suggestions={suggestions} laps={report.policy.laps} minimumStint={report.policy.min_stint ?? 5} maxStops={report.policy.max_stops ?? 2} error={errorB} seconds={archived ? undefined : comparison?.secondsB} delta={comparison?.deltaSeconds} />
      </div>

      {comparison && (
        <section className={PANEL} aria-label="Strategy comparison results">
          <StrategyDeltaChart trace={comparison.trace} />
        </section>
      )}
    </div>
  );
}

export default function StrategySandbox({ active, target, loadedWeekends, onTargetChange, onOpenWeekend, showReport, onView }: {
  active: boolean;
  target: SandboxTarget;
  showReport: boolean;
  onView: (report: boolean) => void;
  loadedWeekends: LoadedWeekend[];
  onTargetChange: (target: SandboxTarget) => void;
  onOpenWeekend: () => void;
}) {
  const heading = useRef<HTMLHeadingElement>(null);
  const [weekends, setWeekends] = useState<Weekend[]>([]);
  const selection = weekendKey(target);
  const driverCode = target.driver;
  const setDriverCode = (driver: string) => onTargetChange({ ...target, driver });
  const [loaded, setLoaded] = useState<{ key: string; report: PreRaceReport; snapshot: TimingSnapshot | null } | null>(null);
  const [error, setError] = useState('');
  const [retry, setRetry] = useState(0);
  const [catalogRetry, setCatalogRetry] = useState(0);
  const [refresh, setRefresh] = useState<{key: string} | null>(null);
  const [refreshNote, setRefreshNote] = useState('');
  const archive = loadedWeekends.find(({ weekend }) => weekendKey(weekend) === selection);
  const savedWeekend = archive ? undefined : weekends.find(weekend => weekendKey(weekend) === selection);
  const selected = archive?.weekend ?? savedWeekend;
  const saved = archive ? undefined : selected && loaded?.key === weekendKey(selected) ? loaded : undefined;
  const archiveReport = useMemo(() => {
    const source = loadedWeekends.find(({ weekend }) => weekendKey(weekend) === selection);
    return source ? archiveStrategy(source.weekend, source.snapshot) : null;
  }, [loadedWeekends, selection]);
  const report = archive ? archiveReport : saved?.report;
  const snapshot = archive?.snapshot ?? saved?.snapshot ?? null;
  const circuit = selected ? getCircuitPitLoss(selected.year, selected.round, selected.event) : undefined;

  useEffect(() => {
    if (active) heading.current?.focus({ preventScroll: true });
  }, [active]);

  useEffect(() => {
    let active = true;
    readSavedCatalog().catch(async () => (await loadStrategyCatalog()).data).then(catalog => {
      if (!active) return;
      setWeekends(catalog.weekends);
      if (!catalog.weekends.length) setError('No strategy snapshots are available.');
    }).catch(() => { if (active) setError('Could not load the weekend catalog.'); });
    return () => { active = false; };
  }, [catalogRetry]);

  const visible = active;
  useEffect(() => {
    if (!savedWeekend || !visible) return;
    const weekend = savedWeekend;
    let active = true;
    if (refresh?.key !== selection && loaded?.key === selection) return;
    const request = refresh?.key === selection
      ? loadPreRaceReport(weekend.year, weekend.round)
      : readSnapshot(weekend).then(data => ({ data, saved: true }));
    Promise.all([request, readPracticeTiming(weekend)]).then(([result, snapshot]) => {
      const report = result.data;
      if (!active) return;
      if (weekendKey(report) !== selection) throw new Error('Inconsistent report');
      setLoaded({ key: selection, report, snapshot });
      setRefreshNote(refresh?.key === selection ? (result.saved ? 'Using the saved copy.' : 'Report refreshed.') : '');
      setError('');
    }).catch(() => { if (active) setError('Could not load this weekend’s strategy snapshot.'); })
      .finally(() => { if (active && refresh) setRefresh(null); });
    return () => { active = false; };
  }, [savedWeekend, retry, selection, refresh, loaded?.key, visible]);

  const drivers: PlanDriver[] = archive
    ? Object.keys(archiveReport?.drivers ?? {}).map(code => ({ code, name: archive.snapshot.drivers[code]?.name ?? code, scenarios: {} }))
    : Object.values(saved?.report.drivers ?? {});
  const driver = drivers.find(candidate => candidate.code === driverCode) ?? drivers.find(candidate => candidate.scenarios['base:base']?.length) ?? drivers[0];
  const selectedDriver = driver?.code;

  useEffect(() => {
    if (active && !driverCode && selected && report && selectedDriver) onTargetChange({ year: selected.year, round: selected.round, driver: selectedDriver });
  }, [active, driverCode, selected, report, selectedDriver, onTargetChange]);

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-start justify-between gap-2">
        <div>
          <h1 ref={heading} tabIndex={-1} className="text-2xl font-semibold tracking-tight sm:text-3xl">Tyre strategy</h1>
          <p className="mt-1 text-sm text-zinc-400">Compare pit stops over a full race in dry, clear conditions.</p>
        </div>
        <span className="rounded-md border border-amber-300/20 bg-amber-300/[0.06] px-2.5 py-1.5 text-xs text-amber-200">{archive ? 'Archive scenario' : 'Experimental model'}</span>
      </div>

      <div className={`${PANEL} grid gap-3 sm:grid-cols-2 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)_auto] lg:items-end`}>
        <label className="text-xs text-zinc-400">
          Weekend
          <select className={`${FIELD} mt-1`} value={selected ? weekendKey(selected) : ''} onChange={event => { const next = [...weekends, ...loadedWeekends.map(x => x.weekend)].find(item => weekendKey(item) === event.currentTarget.value);
            if (next) onTargetChange({ year: next.year, round: next.round, driver: '' });
            setError('');
            setRetry(0);
            setRefresh(null);
            onView(false); }} disabled={!weekends.length && !loadedWeekends.length}>
            {!weekends.length && !loadedWeekends.length && <option value="">Loading weekends…</option>}
            {weekends.map(weekend => <option key={weekendKey(weekend)} value={weekendKey(weekend)}>{weekend.year} · {weekend.event}</option>)}
            {loadedWeekends.map(({ weekend }) => <option key={weekendKey(weekend)} value={weekendKey(weekend)}>{weekend.year} · {weekend.event} · Archive</option>)}
          </select>
        </label>
        <label className="text-xs text-zinc-400">
          Driver
          <select className={`${FIELD} mt-1`} value={driver?.code ?? ''} onChange={event => setDriverCode(event.currentTarget.value)} disabled={!drivers.length}>
            {!drivers.length && <option value="">Select a weekend</option>}
            {drivers.map(item => <option key={item.code} value={item.code}>{item.code} · {item.name}</option>)}
          </select>
        </label>
        <button className={BUTTON} type="button" onClick={onOpenWeekend}>Weekend timing</button>
      </div>

      {saved && <div className="flex flex-wrap items-center gap-2">
        <div className="inline-flex gap-1 rounded-md border border-white/10 bg-white/[.03] p-1" role="group" aria-label="Strategy view">
          {['Compare plans', 'Model report'].map((label, index) =>
            <button key={label} className="rounded px-3 py-1.5 text-sm font-medium text-zinc-400 hover:text-white aria-pressed:bg-white/10 aria-pressed:text-white" aria-pressed={showReport === !!index} onClick={() => onView(!!index)}>{label}</button>
          )}
        </div>
        <span className="ml-auto text-xs text-zinc-400">{saved.report.support === 'scenario-only' ? 'Scenario only' : 'Limited evidence'} · {saved.report.policy.laps} laps</span>
      </div>}
      {driver && driverCode && driver.code !== driverCode && <p role="status" className="text-sm text-amber-200">{driverCode} has no strategy data. Showing {driver.code}.</p>}
      {saved && showReport && driver && <PreRaceStrategy key={selection} report={saved.report} driverCode={driver.code} setDriverCode={setDriverCode} />}
      <div hidden={!!saved && showReport}>
      {report && driver && selected ? <CompareWorkspace key={`${weekendKey(selected)}:${driver.code}`} report={report} driver={driver} snapshot={snapshot} circuit={circuit} archived={!!archive} /> : archive ? (
        <p className={`${PANEL} text-sm text-zinc-400`}>{circuit ? 'This weekend needs usable dry practice laps to compare strategy plans.' : 'Circuit pit loss and race distance are unavailable for this weekend.'}</p>
      ) : error ? <div role="alert" className={`${PANEL} flex flex-wrap items-center justify-between gap-3 text-sm text-rose-200`}>{error}<button type="button" className={BUTTON} onClick={() => { setError(''); if (!weekends.length) setCatalogRetry(value => value + 1); else setRetry(attempt => attempt + 1); }}>Retry</button></div> : <p className={`${PANEL} text-sm text-zinc-400`} role="status">Loading strategy snapshot…</p>}

      </div>
      {error && saved && <p role="alert">{error}</p>}
      {saved && <details className={`${PANEL} text-xs leading-relaxed text-zinc-400`}>
        <summary className="w-fit cursor-pointer font-medium text-zinc-200">Model and data coverage</summary>
        <button type="button" className={BUTTON + ' mt-3'} disabled={!!refresh} onClick={() => { setRefreshNote(''); setRefresh({ key: selection }); }}>{refresh ? 'Refreshing…' : 'Refresh prepared data'}</button>
        <span className="ml-3" role="status">{refreshNote}</span>
        <p className="mt-3">{saved.report.coverage.sessions.map(session => session.code).join(' + ')} · {saved.report.manifest.era} car era · Inputs through {new Date(saved.report.manifest.cutoff).toLocaleString('en-GB', { timeZone: 'UTC' })} UTC</p>
        <p className="mt-2">The range covers the middle 80% of paired scenarios under the same sampled conditions. The original pace model was evaluated on two held-out races.</p>
        <a className="mt-2 inline-block text-rose-300 underline" href="https://github.com/EliteGamer007/F1-Telemetry-Analysis/blob/main/docs/prerace-model-card.md">Read model evaluation</a>
      </details>}
    </div>
  );
}
