'use client';

import { useRef } from 'react';
import { movePitLap, pitLapBounds, type ManualPlan } from '@/lib/strategySandbox';

const TYRE_COLOR = { SOFT: '#fb7185', MEDIUM: '#facc15', HARD: '#e4e4e7' };

export default function StintTimeline({ letter, plan, laps, minimumStint, onChange }: {
  letter: string;
  plan: ManualPlan;
  laps: number;
  minimumStint: number;
  onChange: (plan: ManualPlan) => void;
}) {
  const track = useRef<HTMLDivElement>(null);
  const drag = useRef<{ pointer: number; offset: number } | null>(null);
  const boundaries = [0, ...plan.pits, laps];

  function move(index: number, lap: number) {
    const pits = movePitLap(plan.pits, index, lap, laps, minimumStint);
    if (pits[index] !== plan.pits[index]) onChange({ ...plan, pits });
  }

  return (
    <div>
      <div ref={track} className="relative flex h-8 rounded-md bg-white/5" aria-label={`Plan ${letter} stints over ${laps} laps`}>
        {plan.compounds.map((compound, i) => {
          const length = boundaries[i + 1] - boundaries[i];
          return (
            <span key={i} title={`${compound} · ${length} laps`} className="min-w-0 overflow-hidden whitespace-nowrap text-center font-mono text-[11px] font-bold leading-8 text-black first:rounded-l-md last-of-type:rounded-r-md" style={{ width: `${100 * length / laps}%`, backgroundColor: TYRE_COLOR[compound] }}>
              {compound[0]} {length}
            </span>
          );
        })}
        {plan.pits.map((pit, index) => {
          const { min, max } = pitLapBounds(plan.pits, index, laps, minimumStint);
          return (
            <button
              key={index}
              type="button"
              role="slider"
              aria-label={`Plan ${letter} stop ${index + 1} position`}
              aria-valuemin={min}
              aria-valuemax={max}
              aria-valuenow={pit}
              aria-valuetext={`After lap ${pit}`}
              title={`Drag stop ${index + 1} · after lap ${pit}`}
              className="group absolute inset-y-0 z-10 flex w-7 -translate-x-1/2 touch-none cursor-ew-resize items-center justify-center rounded focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-rose-300"
              style={{ left: `${100 * pit / laps}%` }}
              onPointerDown={event => {
                const rect = track.current?.getBoundingClientRect();
                if (!rect?.width || !event.isPrimary || event.button !== 0) return;
                drag.current = { pointer: event.pointerId, offset: event.clientX - rect.left - rect.width * pit / laps };
                event.currentTarget.setPointerCapture(event.pointerId);
              }}
              onPointerMove={event => {
                const rect = track.current?.getBoundingClientRect();
                if (!rect?.width || drag.current?.pointer !== event.pointerId) return;
                move(index, (event.clientX - rect.left - drag.current.offset) / rect.width * laps);
              }}
              onLostPointerCapture={() => { drag.current = null; }}
              onKeyDown={event => {
                const keys: Record<string, number> = { ArrowLeft: pit - 1, ArrowDown: pit - 1, ArrowRight: pit + 1, ArrowUp: pit + 1, PageDown: pit - 5, PageUp: pit + 5, Home: min, End: max };
                const lap = keys[event.key];
                if (lap === undefined) return;
                event.preventDefault();
                move(index, lap);
              }}
            >
              <span aria-hidden="true" className="flex h-6 w-3 items-center justify-center gap-[2px] rounded border border-white/55 bg-[#171720] shadow-md group-hover:bg-[#333340]">
                <span className="h-2 w-px bg-white/75" /><span className="h-2 w-px bg-white/75" />
              </span>
            </button>
          );
        })}
      </div>
      <div className="mt-1 flex justify-between gap-2 text-[11px] text-zinc-400"><span className="font-mono">L1</span><span>Drag stop markers</span><span className="font-mono">L{laps}</span></div>
    </div>
  );
}
