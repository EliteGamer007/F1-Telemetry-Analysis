'use client';

import { useEffect, useMemo, useRef, useState, type DragEvent } from 'react';
import { ArrowRight, ChevronDown, Flag, GripVertical, Timer, Play, SlidersHorizontal } from 'lucide-react';
import strategyCatalog from '../../public/samples/catalog.json';
import timingIndex from '../../public/samples/timing/index.json';
import LoadWeekend from '@/components/LoadWeekend';
import type { LoadedWeekend } from '@/lib/archiveTiming';
import { getCircuitPitLoss } from '@/lib/circuitPitLoss';
import {
  bestEligibleLap, bestRecordedLap, formatLapTime, isValidRecordedLap, matchedPace, MIN_MATCHED_LAPS, officialQualifyingBest, practiceTraces,
  QUALIFYING_PHASES, qualifyingBars, representativePracticeLaps, timeScale, timingLaps, unpackTimingLaps,
  type LapAxis, type LapFilter, type PaceComparison, type SessionCode,
  type QualifyingGroup, type TimingDriver, type TimingLap, type TimingSnapshot, type TimingWeekend,
} from '@/lib/weekendTiming';

interface RaceWeekendProps {
  eventKey: string;
  selection?: DriverSelection;
  onEvent: (key: string) => void;
  onDrivers: (selection: DriverSelection) => void;
  onReplay: () => void;
  prepared: boolean;
  onWhatIf: (year: number, round: number, driver: string) => void;
  onReport: (year: number, round: number, driver: string) => void;
  loadedWeekends: LoadedWeekend[];
  onWeekendLoaded: (weekend: TimingWeekend, snapshot: TimingSnapshot) => void;
}

interface DriverSelection { primary: string; comparison: string }
interface DriverSeries { code: string; color: string; dashed: boolean; laps: TimingLap[] }
interface LapSelection { code: string; lap: TimingLap }

const SESSIONS: { code: SessionCode; label: string }[] = [
  { code: 'FP1', label: 'FP1' }, { code: 'FP2', label: 'FP2' },
  { code: 'FP3', label: 'FP3' }, { code: 'Q', label: 'Qualifying' },
];

const TYRES: Record<string, { color: string; label: string }> = {
  SOFT: { color: '#ff6573', label: 'Soft' },
  MEDIUM: { color: '#f6cf58', label: 'Medium' },
  HARD: { color: '#f1f1f5', label: 'Hard' },
  INTERMEDIATE: { color: '#54d491', label: 'Intermediate' },
  WET: { color: '#65a8fa', label: 'Wet' },
};

export const DEFAULT_DRIVERS: Record<string, DriverSelection> = {
  '2026-4': { primary: 'VER', comparison: 'HAD' },
  '2025-7': { primary: 'ALB', comparison: 'SAI' },
  '2024-24': { primary: 'LEC', comparison: 'SAI' },
};
const WEEKENDS: TimingWeekend[] = timingIndex.weekends;
const SELECT = 'min-h-9 rounded-lg border border-white/15 bg-[#161620] px-2.5 text-sm text-white hover:border-white/30';
const PANEL = 'min-w-0 rounded-lg border border-white/10 bg-[#111217]';
const NUMBER = 'font-mono tabular-nums';
const DRIVER_DRAG_TYPE = 'application/x-f1-timing-driver';

function phaseLabel(phase: QualifyingGroup) {
  return phase === 'unknown' ? 'Phase unknown' : phase;
}

function weekendKey(weekend: TimingWeekend) {
  return `${weekend.year}-${weekend.round}`;
}

function dateLabel(date: string) {
  return new Intl.DateTimeFormat('en-GB', { day: 'numeric', month: 'short', year: 'numeric', timeZone: 'UTC' })
    .format(new Date(date));
}

function Tyre({ compound }: { compound: string | null }) {
  const tyre = compound ? TYRES[compound] : null;
  return tyre ? (
    <span className="inline-flex items-center gap-1.5" title={tyre.label}>
      <span className="grid h-5 w-5 place-items-center rounded-full border text-[10px] font-bold leading-none"
        aria-label={tyre.label} style={{ color: tyre.color, borderColor: `${tyre.color}90` }}>{tyre.label[0]}</span>
      <span className="sr-only">{tyre.label}</span>
    </span>
  ) : <span className="text-white/45">—</span>;
}

function LineSample({ color, dashed }: { color: string; dashed: boolean }) {
  return <span aria-hidden="true" className="inline-block w-4 shrink-0 border-t-2"
    style={{ borderColor: color, borderTopStyle: dashed ? 'dashed' : 'solid' }} />;
}

function lapChecks(lap: TimingLap) {
  const checks = [
    lap.pitOut === true && 'Out-lap', lap.pitIn === true && 'In-lap',
    lap.deleted === true && 'Deleted', lap.accurate === false && 'Timing marked inaccurate',
    lap.status !== '1' && (/^\d+$/.test(lap.status ?? '') ? 'Non-green status' : 'Track status unknown'),
    (lap.pitIn === null || lap.pitOut === null) && 'Pit status unknown',
    lap.accurate === null && 'Accuracy unknown', lap.deleted === null && 'Deletion status unknown',
  ].filter(Boolean);
  return checks.length ? checks.join(' · ') : '—';
}

function useChartWidth() {
  const chartContainer = useRef<HTMLDivElement>(null);
  const [width, setWidth] = useState(600);
  useEffect(() => {
    const element = chartContainer.current;
    if (!element) return;
    const observer = new ResizeObserver(([entry]) => setWidth(Math.max(240, Math.floor(entry.contentRect.width))));
    observer.observe(element);
    return () => observer.disconnect();
  }, []);
  return { chartContainer, width };
}

function PaceChart({ series, axis, selected, onSelect }: {
  series: DriverSeries[]; axis: LapAxis; selected: LapSelection | null; onSelect: (lap: LapSelection) => void;
}) {
  const { chartContainer, width } = useChartWidth();
  const plotted = series.map(driver => {
    const traces = practiceTraces(driver.laps, axis);
    return { ...driver, traces, points: traces.flat() };
  });
  const points = plotted.flatMap(driver => driver.points);

  return (
    <div ref={chartContainer} className="min-w-0">
      {points.length ? (() => {
        const height = 224;
        const left = 58, right = width - 15, top = 12, bottom = height - 38;
        const minTime = Math.min(...points.map(point => point.seconds));
        const maxTime = Math.max(...points.map(point => point.seconds));
        const { min: minY, max: maxY, step: yStep, ticks: yTicks } = timeScale(minTime, maxTime);
        const minX = Math.min(...points.map(point => point.coordinate));
        const maxX = Math.max(...points.map(point => point.coordinate));
        const xStep = Math.max(1, Math.ceil((maxX - minX) / (width < 420 ? 5 : 8)));
        const xTicks = Array.from({ length: Math.floor((maxX - minX) / xStep) + 1 }, (_, i) => minX + i * xStep);
        const x = (value: number) => minX === maxX ? (left + right) / 2 : left + (value - minX) / (maxX - minX) * (right - left);
        const y = (value: number) => bottom - (value - minY) / (maxY - minY) * (bottom - top);

        return (
          <svg viewBox={`0 0 ${width} ${height}`} width="100%" height={height}
            role="img" aria-label={`Recorded lap time by ${axis === 'age' ? 'tyre age' : 'lap number'} for ${plotted.map(driver => driver.code).join(' and ')}`}>
            <rect x={left} y={top} width={right - left} height={bottom - top} fill="#0c0c14" rx="3" />
            {yTicks.map(tick => (
              <g key={tick}>
                <line x1={left} x2={right} y1={y(tick)} y2={y(tick)} stroke="#30303d" strokeDasharray="2 4" />
                <text x={left - 8} y={y(tick) + 3.5} textAnchor="end" fill="#a5a5b6" fontSize="11" className={NUMBER}>
                  {formatLapTime(tick).slice(0, yStep < 0.1 ? -1 : yStep < 1 ? -2 : -4)}
                </text>
              </g>
            ))}
            {xTicks.map(tick => (
              <g key={tick}>
                <line x1={x(tick)} x2={x(tick)} y1={top} y2={bottom} stroke="#22222f" strokeDasharray="2 5" />
                <text x={x(tick)} y={bottom + 15} textAnchor="middle" fill="#a5a5b6" fontSize="11" className={NUMBER}>{tick}</text>
              </g>
            ))}
            <text x={(left + right) / 2} y={height - 4} textAnchor="middle" fill="#bdbdcc" fontSize="11">
              {axis === 'age' ? 'Tyre age (laps)' : 'Session lap'}
            </text>
            {plotted.map(driver => (
                <g key={driver.code}>
                  {driver.traces.filter(trace => trace.length > 1).map(trace => (
                    <polyline key={trace[0].lap.lap} points={trace.map(point => `${x(point.coordinate)},${y(point.seconds)}`).join(' ')}
                      fill="none" stroke={driver.color} strokeWidth="1.8" strokeDasharray={driver.dashed ? '5 4' : undefined}
                      strokeOpacity="0.75" />
                  ))}
                  {driver.points.map(point => {
                    const active = selected?.code === driver.code && selected.lap === point.lap;
                    return (
                      <g key={point.lap.lap} className="cursor-pointer" onClick={() => onSelect({ code: driver.code, lap: point.lap })}>
                        <title>{driver.code} · lap {point.lap.lap} · {formatLapTime(point.seconds)} · stint {point.lap.stint ?? '—'}</title>
                        <circle cx={x(point.coordinate)} cy={y(point.seconds)} r="9" fill="transparent" />
                        <circle cx={x(point.coordinate)} cy={y(point.seconds)} r={active ? 5 : 3.2}
                          stroke={active ? '#fff' : driver.color} strokeWidth={active ? 2 : 1.5}
                          fill={driver.dashed ? '#0c0c14' : driver.color} />
                      </g>
                    );
                  })}
                </g>
            ))}
          </svg>
        );
      })() : <div className="grid min-h-40 place-items-center text-center text-sm text-white/60">No timed laps under these filters.</div>}
    </div>
  );
}

function QualifyingChart({ sessionLaps, series, phases, officialResults, compound, selected, onSelect }: {
  sessionLaps: TimingLap[]; series: DriverSeries[]; phases: QualifyingGroup[];
  officialResults?: TimingSnapshot['qualifying_results']; compound: string;
  selected: LapSelection | null; onSelect: (lap: LapSelection) => void;
}) {
  const { chartContainer, width } = useChartWidth();
  const { reference, groups } = qualifyingBars(sessionLaps, series, phases, officialResults, compound);
  const height = 222;
  const left = 44, right = width - 9, top = 37, bottom = height - 23;
  const groupWidth = (right - left) / Math.max(groups.length, 1);
  const slotWidth = groupWidth / Math.max(series.length, 1);
  const { max, step, ticks } = timeScale(0, Math.max(0.1, ...groups.flatMap(group => group.bars.map(bar => bar.gap))), false);
  const y = (value: number) => bottom - value / max * (bottom - top);

  return (
    <div ref={chartContainer} className="min-w-0 space-y-1.5">
      {reference === null ? (
        <p className="grid min-h-36 place-items-center text-center text-sm text-white/65">Qualifying reference time unavailable.</p>
      ) : <>
        <p className="text-xs text-white/65">{officialResults ? 'Official best by driver and phase' : 'Best valid lap per driver and phase'} · Gap to session best <span className={NUMBER}>{formatLapTime(reference)}</span></p>
        <svg viewBox={`0 0 ${width} ${height}`} width="100%" height={height} role="group"
          aria-label="Qualifying lap gaps in seconds by phase and driver">
          {groups.map(({ phase }, index) => (
            <rect key={phase} x={left + index * groupWidth + 2} y={top} width={groupWidth - 4} height={bottom - top}
              rx="3" fill="#0c0c14" />
          ))}
          {ticks.map(tick => (
            <g key={tick} aria-hidden="true">
              <line x1={left} x2={right} y1={y(tick)} y2={y(tick)} stroke={tick === 0 ? '#646475' : '#30303d'}
                strokeDasharray={tick === 0 ? undefined : '2 4'} />
              <text x={left - 6} y={y(tick) + 3.5} textAnchor="end" fill="#a5a5b6" fontSize="10" className={NUMBER}>
                {tick.toFixed(step < 0.1 ? 2 : step < 1 ? 1 : 0)}s
              </text>
            </g>
          ))}
          {groups.map(({ phase, best, bars }, index) => {
            const start = left + index * groupWidth;
            const center = start + groupWidth / 2;
            return (
              <g key={phase} role="group" aria-label={phaseLabel(phase)}>
                <text x={center} y={14} textAnchor="middle" fill="#eeeeF7" fontSize={groupWidth < 63 ? 9 : 12} fontWeight="600">
                  {phaseLabel(phase)}
                </text>
                {best !== null && groupWidth >= 62 && (
                  <text x={center} y={28} textAnchor="middle" fill="#a5a5b6" fontSize="9" className={NUMBER}>{formatLapTime(best)}</text>
                )}
                {series.map((driver, slot) => {
                  const bar = bars.find(bar => bar.code === driver.code);
                  const x = start + (slot + 0.5) * slotWidth;
                  const barWidth = Math.min(slotWidth - 6, 30);
                  const lap = bar?.lap;
                  const active = selected?.code === driver.code && selected.lap === lap;
                  const label = bar ? `${driver.code}, ${phaseLabel(phase)}, ${lap ? `lap ${lap.lap}, ` : ''}${formatLapTime(bar.seconds)}, gap +${bar.gap.toFixed(3)} seconds` : '';
                  const choose = () => { if (lap) onSelect({ code: driver.code, lap }); };
                  return (
                    <g key={driver.code}>
                      {bar ? (
                        <g role={lap ? 'button' : 'img'} tabIndex={lap ? 0 : undefined} aria-label={label} aria-pressed={lap ? active : undefined}
                          className={lap ? 'cursor-pointer rounded focus-visible:outline focus-visible:outline-1 focus-visible:outline-white' : undefined}
                          onClick={lap ? choose : undefined} onKeyDown={lap ? event => {
                            if (event.key === 'Enter' || event.key === ' ') { event.preventDefault(); choose(); }
                          } : undefined}>
                          <title>{label}</title>
                          <rect x={x - slotWidth / 2 + 2} y={top} width={slotWidth - 4} height={bottom - top} fill="transparent" />
                          <rect x={x - barWidth / 2} y={Math.min(bottom - 2, y(bar.gap))} width={barWidth}
                            height={Math.max(2, bottom - y(bar.gap))} rx="1" fill={driver.dashed ? '#191923' : driver.color}
                            stroke={active ? '#fff' : driver.color} strokeWidth={active ? 2 : 1.2} strokeDasharray={driver.dashed ? '3 2' : undefined} />
                        </g>
                      ) : <text x={x} y={bottom - 8} textAnchor="middle" fill="#a5a5b6" fontSize="11" aria-label={`${driver.code}, no valid lap shown`}>—</text>}
                      <text x={x} y={bottom + 15} textAnchor="middle" fill="#bdbdcc" fontSize="9" className={NUMBER} aria-hidden="true">{driver.code}</text>
                    </g>
                  );
                })}
              </g>
            );
          })}
        </svg>
      </>}
    </div>
  );
}

function LapDetails({ selected, onClose }: { selected: LapSelection; onClose: () => void }) {
  const { code, lap } = selected;
  const detail = useRef<HTMLDivElement>(null);
  useEffect(() => {
    detail.current?.scrollIntoView({ block: 'nearest' });
  }, [selected]);

  return (
    <div ref={detail} className="mt-3 scroll-mt-28 rounded-lg border border-white/10 bg-white/[0.04] p-3" aria-live="polite">
      <div className="flex flex-wrap items-center gap-2">
        <strong className="text-sm">{code}{lap.phase && ` · ${lap.phase}`} · Lap {lap.lap}</strong>
        <span className={`${NUMBER} text-sm`}>{formatLapTime(lap.seconds)}</span>
        <Tyre compound={lap.compound} />
        <span className="text-xs text-white/65">Age {lap.age ?? '—'} · Stint {lap.stint ?? '—'}</span>
        <button onClick={onClose} className="ml-auto min-h-8 rounded px-1 text-xs text-white/65 hover:text-white">Close lap</button>
      </div>
      <p className="mt-1 text-xs text-white/60">{lapChecks(lap)}</p>
      <p className="mt-1 text-xs text-white/55">Sectors — · Telemetry unavailable in this timing sample</p>
    </div>
  );
}

function Stints({ series }: { series: DriverSeries[] }) {
  return (
    <div className="grid gap-3 sm:grid-cols-2">
      {series.map(driver => {
        const stints = new Map<number, TimingLap[]>();
        for (const lap of driver.laps) {
          if (lap.stint === null) continue;
          const stint = stints.get(lap.stint) ?? [];
          stint.push(lap);
          stints.set(lap.stint, stint);
        }
        return (
          <div key={driver.code} className="min-w-0 rounded-lg border border-white/10 p-3">
            <h3 className="mb-2 flex items-center gap-2 text-sm font-semibold"><LineSample {...driver} />{driver.code}</h3>
            {[...stints].map(([number, laps]) => {
              const first = laps[0];
              const last = laps[laps.length - 1];
              const ages = laps.flatMap(lap => lap.age === null ? [] : [lap.age]);
              const timed = laps.filter(lap => lap.seconds !== null).length;
              return (
                <div key={number} className="flex flex-wrap items-center gap-x-2 gap-y-1 border-t border-white/8 py-2 text-xs text-white/65">
                  <Tyre compound={first.compound} />
                  <span className="font-medium text-white">Stint {number}</span>
                  <span>Laps {first.lap}–{last.lap}</span>
                  <span>Age {ages.length ? `${Math.min(...ages)}–${Math.max(...ages)}` : '—'}</span>
                  <span>{timed} timed</span>
                  <span>{first.fresh === null ? 'Tyre history —' : first.fresh ? 'Fresh set' : 'Used set'}</span>
                </div>
              );
            })}
            {!stints.size && <p className="text-sm text-white/60">No stint numbers recorded.</p>}
          </div>
        );
      })}
    </div>
  );
}

function SampleSummary({ session, compound, codes, comparison }: {
  session: string; compound: string; codes: [string, string]; comparison: PaceComparison;
}) {
  const tyre = TYRES[compound].label;
  const { ages, counts, medians, unknownDeletion, incomplete } = comparison;
  const delta = medians ? medians[0] - medians[1] : 0;
  const faster = delta < 0 ? codes[0] : codes[1];

  return (
    <section className="border-y border-white/10 py-3 text-xs" aria-label="Matched tyre-age comparison">
      <div className="flex flex-wrap items-baseline justify-between gap-x-3 gap-y-1">
        <h3 className="text-lg font-semibold tracking-tight sm:text-xl">
          {medians && !incomplete ? Math.abs(delta) < .001 ? 'Equal median pace' :
            <>{faster} faster by <span className="tabular-nums text-white">{Math.abs(delta).toFixed(3)} s</span></> : 'Matched lap pace'}
        </h3>
        <span className="text-zinc-300">{session} · {tyre} · {ages.length} shared tyre ages</span>
      </div>
      <div className="mt-2 flex flex-wrap gap-x-5 gap-y-1 text-zinc-400">
        {codes.map((code,index) => <span key={code}>
          <b className="text-zinc-200">{code}</b> {medians && <span className={NUMBER}>{formatLapTime(medians[index])} median · </span>}
          {counts[index]} {counts[index] === 1 ? 'lap' : 'laps'}
        </span>)}
      </div>
      {!medians && <p className="mt-1.5 text-white/60">Medians require {MIN_MATCHED_LAPS} eligible laps per driver at shared ages.</p>}
      {incomplete && <p className="mt-1.5 text-amber-200/85">Some timed laps are missing accuracy, flag or pit status. Their observations are available under All recorded laps.</p>}
      {unknownDeletion.some(count => count > 0) && <p className="mt-2 text-zinc-400">Deletion status unknown for {unknownDeletion[0] + unknownDeletion[1]} laps.</p>}
      {ages.length > 0 && (
        <details className="mt-1.5 text-white/65">
          <summary className="w-fit cursor-pointer hover:text-white">View matching tyre ages</summary>
          <p className={`mt-1 ${NUMBER}`}>{ages.join(', ')}</p>
        </details>
      )}
    </section>
  );
}

function LapTable({ series, qualifying, onSelect }: {
  series: DriverSeries[]; qualifying: boolean; onSelect: (lap: LapSelection) => void;
}) {
  return (
    <details className="rounded-lg border border-white/10 px-3 py-2 text-xs text-white/65">
      <summary className="cursor-pointer font-medium text-white">Lap list · {series.reduce((total, driver) => total + driver.laps.length, 0)} observations</summary>
      <div className="mt-2 max-h-56 overflow-auto">
        <table className="w-full text-left">
          <thead className="sticky top-0 bg-[#101019] text-white/65"><tr>
            <th className="py-1 pr-2 font-medium">Driver / lap</th>
            {qualifying && <th className="py-1 pr-2 font-medium">Phase</th>}
            <th className="py-1 pr-2 font-medium">Time</th>
            <th className="py-1 pr-2 font-medium">Tyre</th><th className="py-1 pr-2 font-medium">Age</th>
            <th className="py-1 font-medium">Stint</th>
          </tr></thead>
          <tbody>
            {series.flatMap(driver => driver.laps.map(lap => (
              <tr key={`${driver.code}-${lap.lap}`} className="border-t border-white/8">
                <td className="pr-2"><button type="button" onClick={() => onSelect({ code: driver.code, lap })}
                  className={`min-h-8 rounded px-0.5 text-white underline decoration-white/30 underline-offset-2 hover:decoration-white ${NUMBER}`}>
                  {driver.code} L{lap.lap}
                </button></td>
                {qualifying && <td className={`pr-2 ${NUMBER}`}>{lap.phase ?? '—'}</td>}
                <td className={`pr-2 ${NUMBER}`}>{formatLapTime(lap.seconds)}</td>
                <td className="pr-2"><Tyre compound={lap.compound} /></td>
                <td className={`pr-2 ${NUMBER}`}>{lap.age ?? '—'}</td>
                <td className={NUMBER}>{lap.stint ?? '—'}</td>
              </tr>
            )))}
          </tbody>
        </table>
      </div>
    </details>
  );
}

function DriverTiming({ data, rows, selection, qualifying, archive, onChange }: {
  data: TimingSnapshot;
  rows: { code: string; best: TimingLap | null; seconds: number | null }[];
  selection: DriverSelection; qualifying: boolean; archive: boolean; onChange: (selection: DriverSelection) => void;
}) {
  const [draggedCode, setDraggedCode] = useState<string | null>(null);
  const [dropSlot, setDropSlot] = useState<keyof DriverSelection | null>(null);
  const lead = rows[0]?.seconds;

  function focus(code: string) {
    onChange({ primary: code, comparison: code === selection.comparison ? selection.primary : selection.comparison });
  }

  function clearDrag() {
    setDraggedCode(null);
    setDropSlot(null);
  }

  function driverDropTarget(slot: keyof DriverSelection) {
    const canDrop = draggedCode && (slot === 'primary' || draggedCode !== selection.primary || Boolean(selection.comparison));
    return {
      className: `grid min-w-0 gap-1 rounded-lg text-xs text-white/65 ${dropSlot === slot ? 'ring-2 ring-red-400 ring-offset-2 ring-offset-[#101019]' : canDrop ? 'ring-1 ring-white/25 ring-offset-2 ring-offset-[#101019]' : ''}`,
      onDragOver: (event: DragEvent<HTMLLabelElement>) => {
        if (!canDrop || !event.dataTransfer.types.includes(DRIVER_DRAG_TYPE)) return;
        event.preventDefault();
        event.dataTransfer.dropEffect = 'move';
        setDropSlot(slot);
      },
      onDragLeave: (event: DragEvent<HTMLLabelElement>) => {
        if (!(event.relatedTarget instanceof Node && event.currentTarget.contains(event.relatedTarget))) setDropSlot(null);
      },
      onDrop: (event: DragEvent<HTMLLabelElement>) => {
        event.preventDefault();
        const code = event.dataTransfer.getData(DRIVER_DRAG_TYPE);
        clearDrag();
        if (!canDrop || code !== draggedCode || !rows.some(row => row.code === code)) return;
        if (slot === 'primary') focus(code);
        else if (code === selection.primary) focus(selection.comparison);
        else onChange({ ...selection, comparison: code });
      },
    };
  }

  return (
    <section className={`${PANEL} self-start`} aria-label="Driver timing">
      <div className="px-3 py-3.5 sm:px-4">
        <h2 className="flex items-center gap-2 text-base font-semibold"><Timer size={15} className="text-red-400" /> Driver timing</h2>
        <div className="mt-3 grid gap-2.5 min-[440px]:grid-cols-2">
          <label {...driverDropTarget('primary')}>Focus driver
            <select className={`${SELECT} w-full text-ellipsis !text-[13px]`} value={selection.primary} onChange={event => focus(event.target.value)}>
              {rows.map(({ code }) => <option key={code} value={code}>{code} · {data.drivers[code]?.name ?? code}</option>)}
            </select>
          </label>
          <label {...driverDropTarget('comparison')}>Compare with
            <select className={`${SELECT} w-full text-ellipsis !text-[13px]`} value={selection.comparison}
              onChange={event => onChange({ ...selection, comparison: event.target.value })}>
              <option value="">None</option>
              {rows.filter(({ code }) => code !== selection.primary).map(({ code }) => (
                <option key={code} value={code}>{code} · {data.drivers[code]?.name ?? code}</option>
              ))}
            </select>
          </label>
        </div>
        <p className="mt-2 text-xs text-white/60">Select a driver or drag a row to either field.</p>
      </div>
      <div className="max-h-[17rem] overflow-auto border-t border-white/10 sm:max-h-[25.25rem]" tabIndex={0} aria-label="Scroll driver times">
        <table className="w-full text-left text-xs">
          <thead className="sticky top-0 z-10 bg-[#171721] text-white/65"><tr>
            <th className="py-2 pl-3 pr-2 font-medium sm:pl-4">Driver</th>
            <th className="px-2 py-2 text-right font-medium">Best lap</th>
            {qualifying && <th className="px-2 py-2 text-right font-medium">Gap</th>}
            <th className="px-2 py-2 text-center font-medium">Tyre</th>
            {!qualifying && <th className="py-2 pl-2 pr-3 text-right font-medium sm:pr-4">Age</th>}
          </tr></thead>
          <tbody>
            {rows.map(({ code, best, seconds }) => {
              const primary = code === selection.primary;
              const secondary = code === selection.comparison;
              const driver = data.drivers[code];
              const gap = seconds !== null && lead != null ? seconds - lead : null;
              return (
                <tr key={code} draggable
                  onDragStart={event => {
                    event.dataTransfer.setData(DRIVER_DRAG_TYPE, code);
                    event.dataTransfer.effectAllowed = 'move';
                    setDraggedCode(code);
                  }}
                  onDragEnd={clearDrag}
                  className={`cursor-grab border-t border-white/7 active:cursor-grabbing ${draggedCode === code ? 'opacity-50' : ''} ${primary ? 'bg-red-500/11' : secondary ? 'bg-white/[0.065]' : 'hover:bg-white/[0.035]'}`}>
                  <td className="pl-3 pr-2 sm:pl-4">
                    <button type="button" onClick={() => focus(code)} aria-pressed={primary}
                      title={driver?.name ?? code} aria-label={`Focus ${driver?.name ?? code}`}
                      className="flex min-h-8 items-center gap-2 rounded text-sm font-semibold text-white">
                      <GripVertical size={12} className="-mr-1 text-white/40" aria-hidden="true" />
                      <LineSample color={driverColor(driver)} dashed={secondary} />{code}
                      {secondary && <span className="sr-only">Comparing</span>}
                    </button>
                  </td>
                  <td className={`whitespace-nowrap px-2 text-right ${NUMBER}`}>{formatLapTime(seconds)}</td>
                  {qualifying && <td className={`whitespace-nowrap px-2 text-right text-white/65 ${NUMBER}`}>{gap === null ? '—' : gap === 0 ? '0.000' : `+${gap.toFixed(3)}`}</td>}
                  <td className="px-2 text-center"><Tyre compound={best?.compound ?? null} /></td>
                  {!qualifying && <td className={`pl-2 pr-3 text-right text-white/75 sm:pr-4 ${NUMBER}`}>{best?.age ?? '—'}</td>}
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
      <p className="border-t border-white/10 px-3 py-2.5 text-xs text-white/60 sm:px-4">
        {qualifying ? archive ? 'Official qualifying times and gaps to the session best.' : 'Gaps in seconds to the fastest recorded lap. Sectors —'
          : `Tyre and age refer to the best ${archive ? 'eligible' : 'recorded'} lap.`}
        {!archive && rows.some(({ best }) => best?.deleted === null) && ' Deletion status unavailable for some best laps.'}
      </p>
    </section>
  );
}

function driverColor(driver?: TimingDriver) {
  const color = driver?.color;
  return color && /^#[0-9a-f]{6}$/i.test(color) ? color : '#d8d8e4';
}

function SessionTiming({ data, code, chosen, onSelection, onWhatIf, onReport, archive }: {
  data: TimingSnapshot; code: string; chosen: DriverSelection | undefined;
  onSelection: (selection: DriverSelection) => void;
  onWhatIf: ((driver: string) => void) | null; onReport: ((driver: string) => void) | null;
  archive: boolean;
}) {
  const qualifying = code === 'Q';
  const [tab, setTab] = useState<'pace' | 'stints'>('pace');
  const [axis, setAxis] = useState<LapAxis>('age');
  const [compoundChoice, setCompound] = useState<string | null>(null);
  const [filterChoice, setFilter] = useState<LapFilter | null>(null);
  const [phaseChoice, setPhase] = useState<QualifyingGroup | 'all'>('all');
  const [fullRange, setFullRange] = useState(false);
  const [selectedLap, setSelectedLap] = useState<LapSelection | null>(null);
  const officialResults = qualifying ? data.qualifying_results : undefined;
  const driverLaps = useMemo(() => {
    const laps = unpackTimingLaps(data, code);
    for (const driver of Object.keys(officialResults ?? {})) laps[driver] ??= [];
    return laps;
  }, [data, code, officialResults]);
  const sessionLaps = useMemo(() => Object.values(driverLaps).flat(), [driverLaps]);
  const rows = useMemo(() => Object.entries(driverLaps).map(([code, laps]) => {
    if (officialResults) {
      const { seconds, lap } = officialQualifyingBest(laps, officialResults[code]);
      return { code, best: lap, seconds };
    }
    const best = archive && !qualifying ? bestEligibleLap(laps) : bestRecordedLap(laps);
    return { code, best, seconds: best?.seconds ?? null };
  }).sort((a, b) => (a.seconds ?? Infinity) - (b.seconds ?? Infinity) || a.code.localeCompare(b.code)), [archive, driverLaps, officialResults, qualifying]);
  const primary = chosen?.primary && driverLaps[chosen.primary] ? chosen.primary : rows[0]?.code ?? '';
  const comparison = chosen?.comparison && chosen.comparison !== primary && driverLaps[chosen.comparison] ? chosen.comparison : '';
  const selection = { primary, comparison };
  useEffect(() => {
    if (primary && !chosen?.primary) {
      onSelection({ primary, comparison });
    }
  }, [primary, comparison, chosen, onSelection]);
  const series = [primary, comparison].filter(Boolean).map((code, index) => ({
    code, color: driverColor(data.drivers[code]), dashed: index > 0, laps: driverLaps[code],
  }));
  const availableCompounds = Object.keys(TYRES).filter(compound => series.some(driver => driver.laps.some(lap => lap.compound === compound)));
  const comparisons = !qualifying && comparison ? availableCompounds.map(compound => ({
    compound, result: matchedPace(driverLaps[primary], driverLaps[comparison], compound),
  })) : [];
  const bestOverlap = [...comparisons].filter(({ result }) => result.medians)
    .sort((a, b) => b.result.ages.length - a.result.ages.length)[0];
  const compound = compoundChoice && (compoundChoice === 'ALL' || availableCompounds.includes(compoundChoice))
    ? compoundChoice : bestOverlap?.compound ?? 'ALL';
  const matched = comparisons.find(entry => entry.compound === compound)?.result ?? null;
  const hasMatchedLaps = Boolean(matched?.ages.length);
  const hasEligible = series.some(driver => driver.laps.some(lap => lap.eligible && (compound === 'ALL' || lap.compound === compound)));
  const defaultFilter = !archive && matched?.incomplete ? 'all' : matched?.medians ? 'matched' : hasEligible ? 'eligible' : 'all';
  const filter = qualifying ? archive || filterChoice === 'all' ? 'all' : 'eligible'
    : filterChoice && (filterChoice !== 'matched' || hasMatchedLaps) ? filterChoice : defaultFilter;
  const knownPhases = qualifying ? QUALIFYING_PHASES.filter((phase, index) => sessionLaps.some(lap => lap.phase === phase)
    || Object.values(officialResults ?? {}).some(times => times[index] != null)) : [];
  const phaseOptions: QualifyingGroup[] = [...knownPhases];
  if (qualifying && sessionLaps.some(lap => !lap.phase)) phaseOptions.push('unknown');
  const phase = phaseChoice !== 'all' && phaseOptions.includes(phaseChoice) ? phaseChoice : 'all';
  const filtered = series.map(driver => {
    let laps = driver.laps;
    if (qualifying || filter === 'all') {
      laps = laps.filter(lap => (compound === 'ALL' || lap.compound === compound)
        && (!qualifying || (phase === 'all' || (lap.phase ?? 'unknown') === phase)
          && (filter === 'all' || isValidRecordedLap(lap))));
    } else {
      laps = timingLaps(laps, compound, filter, matched);
    }
    return { ...driver, laps };
  });
  const chartPhases: QualifyingGroup[] = phase === 'all' ? [...knownPhases] : [phase];
  if (phase === 'all' && (!knownPhases.length || (!officialResults && filtered.some(driver => driver.laps.some(lap => !lap.phase))))) {
    chartPhases.push('unknown');
  }
  const chartSeries = qualifying || fullRange ? filtered : filtered.map(driver => {
    const representative = new Set<TimingLap>(representativePracticeLaps(driverLaps[driver.code]));
    return { ...driver, laps: driver.laps.filter(lap => representative.has(lap)) };
  });
  const hiddenLaps = qualifying || fullRange ? 0 : filtered.reduce((count, driver, index) => (
    count + driver.laps.filter(lap => lap.seconds !== null && lap[axis] !== null && !chartSeries[index].laps.includes(lap)).length
  ), 0);
  const visibleLap = selectedLap && filtered.some(driver => driver.code === selectedLap.code && driver.laps.includes(selectedLap.lap))
    ? selectedLap : null;

  return (
    <>
      <div className="grid items-start gap-3 lg:grid-cols-[minmax(360px,0.7fr)_minmax(0,1.3fr)]">
        <DriverTiming data={data} rows={rows} qualifying={qualifying} archive={archive} selection={selection} onChange={onSelection} />
        <section className={`${PANEL} space-y-3 p-3.5 sm:p-4 max-lg:row-start-1`} aria-label="Lap and stint analysis">
          {chosen?.primary && chosen.primary !== primary && <p role="status" className="text-xs text-amber-200">{chosen.primary} has no laps in this session. Showing {primary} here.</p>}
          <div className="flex flex-wrap items-center justify-between gap-2">
            <div className="inline-flex rounded-lg border border-white/10 bg-black/20 p-0.5" role="group" aria-label="Timing detail">
              {([['pace', qualifying ? 'Qualifying gaps' : 'Lap pace'], ['stints', 'Stints']] as const).map(([value, label]) => (
                <button type="button" key={value} onClick={() => setTab(value)} aria-pressed={tab === value}
                  className={`min-h-8 rounded-md px-3 text-sm font-semibold ${tab === value ? 'bg-white/12 text-white' : 'text-white/60 hover:text-white'}`}>{label}</button>
              ))}
            </div>
            <div className="flex flex-wrap items-center gap-3 text-xs text-white/80" aria-label="Selected drivers">
              {series.map(driver => (
                <span key={driver.code} className="inline-flex items-center gap-1.5"><LineSample {...driver} />{driver.code}</span>
              ))}
            </div>
          </div>
          {tab === 'stints' ? <Stints series={series} /> : <>
            <details className="group text-xs text-zinc-300">
              <summary className="flex w-fit cursor-pointer items-center gap-2 hover:text-white">
                <SlidersHorizontal size={13} /> Filters
                <span className="text-zinc-400">{compound === 'ALL' ? 'All compounds' : TYRES[compound]?.label} · {qualifying ? phase === 'all' ? 'All phases' : phaseLabel(phase) : axis === 'age' ? 'Tyre age' : 'Lap number'} · {filter === 'all' ? 'All laps' : filter === 'matched' ? 'Matched ages' : 'Eligible laps'}{!qualifying && fullRange ? ' · Full range' : ''}</span>
                <ChevronDown size={13} className="group-open:rotate-180" />
              </summary>
              <div className="mt-3 grid grid-cols-2 gap-2 sm:flex sm:flex-wrap">
              {!qualifying && <label className="grid min-w-0 gap-1 text-xs text-white/65">Horizontal axis
                <select className={`${SELECT} min-w-0`} value={axis} onChange={event => setAxis(event.target.value as LapAxis)}>
                  <option value="age">Tyre age</option><option value="lap">Lap number</option>
                </select>
              </label>}
              {qualifying && knownPhases.length > 0 && <label className="grid min-w-0 gap-1 text-xs text-white/65">Phase
                <select className={`${SELECT} min-w-0`} value={phase} onChange={event => setPhase(event.target.value as QualifyingGroup | 'all')}>
                  <option value="all">All phases</option>
                  {phaseOptions.map(phase => <option key={phase} value={phase}>{phaseLabel(phase)}</option>)}
                </select>
              </label>}
              <label className="grid min-w-0 gap-1 text-xs text-white/65">Compound
                <select className={`${SELECT} min-w-0`} value={compound} onChange={event => setCompound(event.target.value)}>
                  <option value="ALL">All compounds</option>
                  {availableCompounds.map(compound => <option key={compound} value={compound}>{TYRES[compound].label}</option>)}
                </select>
              </label>
              {(!qualifying || !archive) && <label className="grid min-w-0 gap-1 text-xs text-white/65">{qualifying ? 'Lap list' : 'Laps shown'}
                <select className={`${SELECT} min-w-0`} value={filter} onChange={event => setFilter(event.target.value as LapFilter)}>
                  {!qualifying && <option value="matched" disabled={!hasMatchedLaps}>Matched ages</option>}
                  <option value="eligible">{qualifying ? 'Valid recorded laps' : 'Eligible laps'}</option>
                  <option value="all">All recorded laps</option>
                </select>
              </label>}
              {!qualifying && <label className="grid min-w-0 gap-1 text-xs text-white/65">Chart range
                <select className={`${SELECT} min-w-0`} value={fullRange ? 'full' : 'pace'} onChange={event => setFullRange(event.target.value === 'full')}>
                  <option value="pace">Pace range</option>
                  <option value="full">Full range</option>
                </select>
              </label>}
            </div>
            </details>
            {matched && comparison && filter === 'matched' && <SampleSummary session={code} compound={compound} codes={[primary, comparison]} comparison={matched} />}
            {!qualifying && comparison && compound === 'ALL' && (
              <p className="text-xs text-white/65">Choose one compound to check pace at shared tyre ages.</p>
            )}
            {qualifying ? (
              <QualifyingChart sessionLaps={sessionLaps} series={chartSeries} phases={chartPhases} officialResults={officialResults}
                compound={compound} selected={visibleLap} onSelect={setSelectedLap} />
            ) : (
              <PaceChart series={chartSeries} axis={axis} selected={visibleLap} onSelect={setSelectedLap} />
            )}
            {hiddenLaps > 0 && <p className="text-xs text-white/65">
              Pace range hides {hiddenLaps} {hiddenLaps === 1 ? 'lap' : 'laps'} at least 10 s slower than the driver’s compound benchmark.
            </p>}
            {qualifying && !knownPhases.length && <p className="text-xs text-white/65">Qualifying phase labels are unavailable in this snapshot.</p>}
            {visibleLap && <LapDetails selected={visibleLap} onClose={() => setSelectedLap(null)} />}
            <LapTable series={filtered} qualifying={qualifying} onSelect={setSelectedLap} />
          </>}
        </section>
      </div>
      <div className={`${PANEL} flex flex-wrap items-center gap-3 px-3.5 py-3 sm:px-4`}>
        <div className="min-w-0 flex-1 basis-48">
          <h2 className="text-sm font-semibold">Pre-race strategy{primary && ` · ${primary}`}</h2>
          <p className="mt-0.5 text-xs text-white/65">
            {archive ? onWhatIf ? 'Experimental what-ifs using archived practice timing.' : 'Strategy inputs are unavailable for this weekend.'
              : onWhatIf ? 'Compare pit stops and tyre choices using practice and qualifying data.' : 'No saved strategy snapshot for this weekend.'}
          </p>
        </div>
        {onReport && <button type="button" onClick={() => onReport(primary)} className="min-h-9 rounded-lg border border-white/15 px-3 text-sm font-medium text-white/80 hover:bg-white/8">
          Model report
        </button>}
        {onWhatIf && primary && <button type="button" onClick={() => onWhatIf(primary)}
          className="inline-flex min-h-9 items-center gap-2 rounded-lg bg-[#ba2128] px-3 text-sm font-semibold text-white hover:bg-[#d02b34]">
          Compare strategies <ArrowRight size={15} />
        </button>}
      </div>
    </>
  );
}

export default function RaceWeekend({ eventKey, selection, onEvent, onDrivers, onReplay, prepared, onWhatIf, onReport, loadedWeekends, onWeekendLoaded }: RaceWeekendProps) {
  const weekends = [...WEEKENDS, ...loadedWeekends.map(entry => entry.weekend)];
  const weekend = weekends.find(entry => weekendKey(entry) === eventKey) ?? WEEKENDS[0];
  const archive = loadedWeekends.find(entry => entry.weekend.file === weekend.file);
  const [session, setSession] = useState(weekend.sessions[0].code);
  const [snapshots, setSnapshots] = useState<Record<string, TimingSnapshot>>({});
  const [failed, setFailed] = useState<Record<string, boolean>>({});
  const [retry, setRetry] = useState(0);
  const snapshot = archive?.snapshot ?? snapshots[weekend.file];
  const sessionEntry = weekend.sessions.find(entry => entry.code === session) ?? weekend.sessions[0];
  const hasReport = strategyCatalog.weekends.some(entry => entry.year === weekend.year && entry.round === weekend.round);
  const hasReplay = strategyCatalog.replays.some(entry => entry.year === weekend.year && entry.round === weekend.round);
  const hasWhatIf = hasReport || Boolean(archive && weekend.sessions.some(entry => entry.code.startsWith('FP'))
    && getCircuitPitLoss(weekend.year, weekend.round, weekend.event));
  const timingSource = archive ? 'OpenF1 · Archive timing' : 'FastF1 · Saved timing';

  useEffect(() => {
    if (snapshot) return;
    const request = new AbortController();
    fetch(`/samples/timing/${weekend.file}`, { signal: request.signal })
      .then(response => {
        if (!response.ok) throw new Error('Timing unavailable');
        return response.json() as Promise<TimingSnapshot>;
      })
      .then(data => {
        if (data.schema_version !== 1) throw new Error('Unsupported timing format');
        if (!request.signal.aborted) setSnapshots(previous => ({ ...previous, [weekend.file]: data }));
      })
      .catch(() => {
        if (!request.signal.aborted) setFailed(previous => ({ ...previous, [weekend.file]: true }));
      });
    return () => request.abort();
  }, [snapshot, weekend.file, retry]);

  function selectWeekend(key: string) {
    const entry = weekends.find(weekend => weekendKey(weekend) === key);
    if (!entry) return;
    onEvent(key);
    setSession(entry.sessions[0].code);
  }

  return (
    <section className="space-y-3" aria-label="Race weekend workspace">
      <header className="border-b border-white/15 pb-3">
        <div className="flex flex-wrap items-center gap-x-3 gap-y-3">
          <div className="mr-auto min-w-0">
            <div className="flex items-center gap-2 text-xs font-medium text-zinc-400"><Flag size={13} /> {weekend.year} · {archive ? weekend.location : `Round ${weekend.round} · ${weekend.location}`}</div>
            <h1 className="mt-1 text-2xl font-bold tracking-tight sm:text-3xl">{weekend.event}</h1>
          </div>
          <label className="grid max-w-full gap-1 text-xs text-white/65"><span className="sr-only">Weekend</span>
            <select className={`${SELECT} max-w-full`} value={eventKey} onChange={event => selectWeekend(event.target.value)}>
              {weekends.map(entry => (
                <option key={entry.file} value={weekendKey(entry)}>{entry.year} · {entry.location} · {entry.sessions.map(session => session.code).join('/')}</option>
              ))}
            </select>
          </label>
          <LoadWeekend onLoaded={(loaded, data) => {
            onWeekendLoaded(loaded, data);
            onEvent(weekendKey(loaded));
            setSession(loaded.sessions[0].code);
          }} />
        </div>
        <div className="mt-4 flex flex-wrap items-center justify-between gap-x-4 gap-y-2">
          <div className="flex flex-wrap gap-1.5" role="group" aria-label="Session">
            {SESSIONS.map(({ code, label }) => {
              const available = weekend.sessions.some(entry => entry.code === code);
              if (!available && !weekend.missing.includes(code)) return null;
              const active = sessionEntry.code === code;
              const unavailable = weekend.missing.includes(code) ? 'Timing unavailable' : 'Not scheduled';
              return (
                <button key={code} type="button" disabled={!available} aria-pressed={active}
                  aria-label={available ? label : `${label} · ${unavailable}`} title={available ? undefined : unavailable}
                  onClick={() => setSession(code)} className={`min-h-9 rounded-lg border px-2.5 text-xs font-semibold sm:px-3 sm:text-sm ${active
                    ? 'border-red-400/40 bg-red-500/17 text-red-100' : available
                      ? 'border-white/12 bg-white/5 text-white/80 hover:border-white/30' : 'border-white/8 text-white/40'}`}>
                  {label}{!available && ' —'}
                </button>
              );
            })}
          </div>
          <p className="mr-auto text-xs text-white/65">{timingSource} · {dateLabel(sessionEntry.date)}</p>
          {hasReplay && prepared && <button type="button" onClick={onReplay} className="inline-flex items-center gap-2 rounded-md bg-red-600 px-4 py-2 text-sm font-semibold text-white hover:bg-red-500">
            <Play size={14} fill="currentColor" /> Watch race replay
          </button>}
        </div>
      </header>
      {snapshot ? (
        <SessionTiming key={`${weekend.file}-${sessionEntry.code}`} data={snapshot} code={sessionEntry.code} chosen={selection}
          onSelection={onDrivers}
          onWhatIf={hasWhatIf ? driver => onWhatIf(weekend.year, weekend.round, driver) : null}
          onReport={archive ? null : driver => onReport(weekend.year, weekend.round, driver)} archive={Boolean(archive)} />
      ) : (
        <div className={`${PANEL} flex min-h-56 items-center justify-center gap-3 p-4 text-sm text-white/70`} role="status">
          {failed[weekend.file] ? <>
            Saved timing could not load.
            <button type="button" className="rounded border border-white/15 px-2.5 py-1.5 text-white" onClick={() => {
              setFailed(previous => ({ ...previous, [weekend.file]: false }));
              setRetry(previous => previous + 1);
            }}>Retry</button>
            <button type="button" className="rounded border border-white/15 px-2.5 py-1.5 text-white"
              onClick={() => onReport(weekend.year, weekend.round, selection?.primary ?? '')}>Model report</button>
          </> : 'Loading saved timing…'}
        </div>
      )}
      <details className={`${PANEL} group px-3.5 py-2.5 text-xs text-white/65 sm:px-4`}>
        <summary className="flex w-fit cursor-pointer items-center gap-1.5 font-medium text-white/85">
          <ChevronDown size={14} className="-rotate-90 group-open:rotate-0" /> Source &amp; coverage
        </summary>
        <div className="mt-2.5 space-y-1.5">
          <p>{timingSource} · {sessionEntry.laps} lap records in {sessionEntry.code === 'Q' ? 'qualifying' : sessionEntry.code}. Untimed laps are included in the lap list under All recorded laps.</p>
          {archive && snapshot?.evidence ? <p>{snapshot.evidence}</p> : <p>Practice comparisons match exact tyre ages on one compound. Eligible laps use accurate green-flag timing outside pit-in and pit-out laps. Known deletions are excluded. Traffic, fuel and run plans are unmeasured.</p>}
          <p>Sectors and telemetry are unavailable in these timing samples.{hasReplay && ' Miami race replay and detailed channels are available in Replay.'}</p>
          {weekend.missing.length > 0 && <p>Timing unavailable for {weekend.missing.map(code => SESSIONS.find(session => session.code === code)?.label ?? code).join(', ')}.</p>}
        </div>
      </details>
    </section>
  );
}
