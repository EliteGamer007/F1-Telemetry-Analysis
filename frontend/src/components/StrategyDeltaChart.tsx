'use client';

import { useEffect, useRef, useState } from 'react';

export function signedSeconds(seconds: number) {
  const rounded = Number(seconds.toFixed(2));
  return `${rounded > 0 ? '+' : rounded < 0 ? '−' : ''}${Math.abs(rounded).toFixed(2)} s`;
}

export default function StrategyDeltaChart({ trace }: { trace: { lap: number; deltaSeconds: number }[] }) {
  const canvas = useRef<HTMLCanvasElement>(null);
  const [selectedLap, setSelectedLap] = useState<number | null>(null);
  const lastLap = trace.at(-1)?.lap ?? 0;
  const lap = Math.min(selectedLap ?? lastLap, lastLap);
  const point = trace.find(item => item.lap === lap);

  useEffect(() => {
    const element = canvas.current;
    if (!element || !lastLap) return;
    const paint = () => {
      const width = element.clientWidth;
      const height = element.clientHeight;
      if (width < 100 || height < 70) return;
      const ratio = Math.min(window.devicePixelRatio || 1, 2);
      element.width = width * ratio;
      element.height = height * ratio;
      const context = element.getContext('2d');
      if (!context) return;
      context.scale(ratio, ratio);
      const left = 49;
      const right = width - 15;
      const top = 16;
      const bottom = height - 26;
      const extent = Math.max(1, ...trace.map(item => Math.abs(item.deltaSeconds))) * 1.08;
      const x = (n: number) => left + (right - left) * n / lastLap;
      const y = (n: number) => top + (bottom - top) * (extent - n) / (2 * extent);

      context.font = '11px ui-monospace, monospace';
      context.fillStyle = '#a1a1aa';
      for (const value of [extent, 0, -extent]) {
        context.beginPath();
        context.strokeStyle = value === 0 ? '#777785' : '#ffffff16';
        context.setLineDash(value === 0 ? [4, 4] : []);
        context.moveTo(left, y(value));
        context.lineTo(right, y(value));
        context.stroke();
        context.fillText(`${value > 0 ? '+' : ''}${value.toFixed(1)}s`, 3, y(value) + 4);
      }
      context.setLineDash([]);
      context.fillText('Start', left, height - 7);
      context.textAlign = 'right';
      context.fillText(`L${lastLap}`, right, height - 7);

      context.beginPath();
      context.strokeStyle = '#fb7185';
      context.lineWidth = 2;
      context.moveTo(x(0), y(0));
      for (const item of trace) context.lineTo(x(item.lap), y(item.deltaSeconds));
      context.stroke();

      context.beginPath();
      context.strokeStyle = '#ffffff45';
      context.lineWidth = 1;
      context.moveTo(x(lap), top);
      context.lineTo(x(lap), bottom);
      context.stroke();
      if (point) {
        context.beginPath();
        context.fillStyle = '#fecdd3';
        context.arc(x(lap), y(point.deltaSeconds), 4, 0, 2 * Math.PI);
        context.fill();
      }
    };
    paint();
    const observer = new ResizeObserver(paint);
    observer.observe(element);
    return () => observer.disconnect();
  }, [trace, lap, lastLap, point]);

  return (
    <div>
      <div className="flex flex-wrap items-baseline justify-between gap-x-4 gap-y-1">
        <h2 className="text-base font-semibold">Time difference by lap</h2>
        <output className="font-mono text-sm text-rose-200" htmlFor="strategy-delta-lap">
          {lap === 0 ? 'Start' : `Lap ${lap}`} · {signedSeconds(point?.deltaSeconds ?? 0)}
        </output>
      </div>
      <p className="mt-1 text-xs text-zinc-400">Positive means Plan B takes longer. Pit loss is added at the end of the stop lap.</p>
      <canvas
        ref={canvas}
        className="mt-3 h-48 w-full rounded-lg bg-black/20 sm:h-56"
        role="img"
        aria-label={`Cumulative modeled time difference over ${lastLap} laps. At the finish, B minus A is ${signedSeconds(trace.at(-1)?.deltaSeconds ?? 0)}.`}
      />
      <label className="mt-3 flex items-center gap-3 text-xs text-zinc-300" htmlFor="strategy-delta-lap">
        Inspect lap
        <input
          className="min-w-0 flex-1 accent-rose-400"
          type="range"
          id="strategy-delta-lap"
          min={0}
          max={lastLap}
          value={lap}
          onChange={event => setSelectedLap(event.currentTarget.valueAsNumber)}
        />
      </label>
    </div>
  );
}
