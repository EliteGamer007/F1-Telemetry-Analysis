'use client';

import { useEffect, useRef, useState } from 'react';
import { API_BASE } from '@/lib/api';
import { archiveWeekend, type ArchiveJob, type ArchiveMeeting } from '@/lib/archiveTiming';
import type { TimingSnapshot, TimingWeekend } from '@/lib/weekendTiming';

const FIELD = 'min-w-0 rounded-md border border-white/15 bg-[#171720] px-2.5 py-2 text-sm text-white focus-visible:ring-2 focus-visible:ring-rose-400';
const BUTTON = 'rounded-md border border-white/15 bg-white/5 px-3 py-2 text-sm text-zinc-100 hover:bg-white/10 disabled:opacity-50';
const SEASONS = Array.from({ length: new Date().getUTCFullYear() - 2022 }, (_, index) => 2023 + index).reverse();

async function readJson<T>(url: string, signal: AbortSignal, method = 'GET'): Promise<T> {
  const response = await fetch(`${API_BASE}${url}`, { method, signal, cache: 'no-store' });
  const data = await response.json().catch(() => null);
  if (!response.ok) {
    const error = new Error(typeof data?.detail === 'string' ? data.detail : `Timing service returned ${response.status}.`);
    throw Object.assign(error, { status: response.status, retryAfter: Number(response.headers.get('Retry-After')) });
  }
  if (!data) throw Object.assign(new Error('Waiting for the timing service to respond.'), { status: 503 });
  return data;
}

function pause(ms: number, signal: AbortSignal) {
  return new Promise<void>((resolve, reject) => {
    if (signal.aborted) return reject(signal.reason);
    const timer = window.setTimeout(() => {
      signal.removeEventListener('abort', abort);
      resolve();
    }, ms);
    function abort() {
      window.clearTimeout(timer);
      reject(signal.reason);
    }
    signal.addEventListener('abort', abort, { once: true });
  });
}

function transient(error: unknown) {
  if (error instanceof TypeError) return true;
  if (error instanceof DOMException && error.name === 'TimeoutError') return true;
  const status = (error as { status?: number })?.status;
  return status === 408 || status === 429 || (status !== undefined && status >= 500);
}

function retryDelay(cause: unknown, failures: number) {
  const seconds = (cause as { retryAfter?: number })?.retryAfter;
  return seconds && Number.isFinite(seconds) ? Math.min(60, seconds) * 1000 : Math.min(20_000, 3_000 * 2 ** failures);
}

export default function LoadWeekend({ onLoaded }: { onLoaded: (weekend: TimingWeekend, snapshot: TimingSnapshot) => void }) {
  const [open, setOpen] = useState(false);
  const [year, setYear] = useState(SEASONS[0]);
  const [catalog, setCatalog] = useState<{ year: number; meetings: ArchiveMeeting[] }>();
  const [selected, setSelected] = useState<number>();
  const [message, setMessage] = useState('');
  const [error, setError] = useState('');
  const [catalogError, setCatalogError] = useState('');
  const [catalogAttempt, retryCatalog] = useState(0);
  const [busy, setBusy] = useState(false);
  const request = useRef<AbortController | null>(null);
  const meetings = catalog?.year === year ? catalog.meetings : null;
  const meeting = meetings?.find(row => row.meeting_key === selected) ?? meetings?.[0];

  useEffect(() => {
    if (!open || catalog?.year === year) return;
    const controller = new AbortController();
    async function loadCatalog() {
      for (let failures = 0; !controller.signal.aborted; failures++) {
        try {
          const { meetings } = await readJson<{ meetings: ArchiveMeeting[] }>(`/api/timing/meetings/${year}`, AbortSignal.any([controller.signal, AbortSignal.timeout(90_000)]));
          if (!controller.signal.aborted) setCatalog({ year, meetings });
          return;
        } catch (cause) {
          if (controller.signal.aborted) return;
          if (!transient(cause) || failures >= 2) {
            setCatalogError(cause instanceof Error ? cause.message : 'Could not reach the archive.');
            return;
          }
          await pause(retryDelay(cause, failures + 1), controller.signal).catch(() => {});
        }
      }
    }
    void loadCatalog();
    return () => controller.abort();
  }, [open, catalog?.year, year, catalogAttempt]);

  useEffect(() => () => request.current?.abort(), []);

  async function load() {
    if (!meeting || busy) return;
    const controller = new AbortController();
    request.current = controller;
    setBusy(true);
    setError('');
    setMessage(`Requesting ${meeting.event} timing…`);
    const url = `/api/timing/meetings/${year}/${meeting.meeting_key}`;
    let method = 'POST';
    let failures = 0;
    try {
      while (!controller.signal.aborted) {
        try {
          const job = await readJson<ArchiveJob>(url, AbortSignal.any([controller.signal, AbortSignal.timeout(90_000)]), method);
          if (controller.signal.aborted) return;
          if (job.status === 'ready' && job.weekend && job.snapshot) {
            onLoaded(archiveWeekend(job.weekend), job.snapshot);
            setMessage(`${job.weekend.event} loaded.`);
            setOpen(false);
            return;
          }
          if (job.status !== 'pending') throw new Error(job.message || 'No timing has been published for this weekend yet.');
          method = 'GET';
          failures = 0;
          setMessage(job.message || 'Building the weekend. You can switch tabs while it loads.');
          await pause(3_000, controller.signal);
        } catch (cause) {
          if (controller.signal.aborted) return;
          if ((cause as { status?: number })?.status === 404 && method === 'GET') {
            method = 'POST'; // The free service may restart and lose an in-memory job.
          } else if (!transient(cause) || ++failures >= 5) {
            throw cause;
          }
          setMessage('Waiting for the timing service. This may take a few minutes.');
          await pause(retryDelay(cause, failures), controller.signal);
        }
      }
    } catch (cause) {
      if (!controller.signal.aborted) setError(cause instanceof Error ? cause.message : 'Could not load this weekend.');
    } finally {
      if (request.current === controller) setBusy(false);
    }
  }

  return (
    <div className="space-y-2">
      <button className={BUTTON} type="button" aria-expanded={open} onClick={() => { setOpen(!open); setCatalogError(''); }}>{open ? 'Close archive' : 'Load another weekend'}</button>
      {open && <section aria-label="Load weekend from OpenF1" className="space-y-3 rounded-lg border border-white/10 bg-white/[0.025] p-3">
        <p className="text-xs text-zinc-400">OpenF1 archive · Completed practice and qualifying sessions as they become available.</p>
        <div className="grid gap-2 sm:grid-cols-[7rem_minmax(0,1fr)_auto] sm:items-end">
          <label className="grid gap-1 text-xs text-zinc-400">Season
            <select className={FIELD} disabled={busy} value={year} onChange={event => { setYear(Number(event.currentTarget.value)); setSelected(undefined); setError(''); setCatalogError(''); }}>
              {SEASONS.map(season => <option key={season} value={season}>{season}</option>)}
            </select>
          </label>
          <label className="grid gap-1 text-xs text-zinc-400">Grand Prix
            <select className={FIELD} disabled={busy || !meetings?.length} value={meeting?.meeting_key ?? ''} onChange={event => { setSelected(Number(event.currentTarget.value)); setError(''); }}>
              {!meeting && <option value="">{catalogError ? 'Archive unavailable' : meetings ? 'No sessions available' : 'Loading Grands Prix…'}</option>}
              {meetings?.map(row => <option key={row.meeting_key} value={row.meeting_key}>{row.event}</option>)}
            </select>
          </label>
          <button className={BUTTON} type="button" disabled={busy || !meeting} onClick={load}>{error ? 'Retry load' : 'Load timing'}</button>
        </div>
        {catalogError && <p role="alert" className="text-xs text-rose-200">{catalogError} <button type="button" className="underline" onClick={() => { setCatalogError(''); retryCatalog(attempt => attempt + 1); }}>Retry</button></p>}
        {error && <p role="alert" className="text-xs text-rose-200">{error}</p>}
      </section>}
      {busy && <div className="flex items-center gap-3 text-xs text-zinc-300">
        <p role="status" className="min-w-0"><span aria-hidden="true" className="mr-2 inline-block size-2 animate-pulse rounded-full bg-rose-400" />{message}</p>
        <button type="button" className="shrink-0 underline" onClick={() => request.current?.abort()}>Cancel</button>
      </div>}
    </div>
  );
}
