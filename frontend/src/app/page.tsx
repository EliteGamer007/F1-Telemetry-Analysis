'use client';

import { useEffect, useState, useCallback, useRef } from 'react';
import dynamic from 'next/dynamic';
import { motion, AnimatePresence } from 'framer-motion';
import { fetchPreparedReplay, fetchSchedule, fetchTrack, fetchSession, ScheduleRace, TrackData, SessionData, PUBLIC_MODE } from '@/lib/api';
import catalog from '../../public/samples/catalog.json';
import timingIndex from '../../public/samples/timing/index.json';
import { findReplay, selectFocus } from '@/lib/weekendTiming';
import RaceWeekend, { DEFAULT_DRIVERS } from '@/components/RaceWeekend';
import StrategySandbox, { type SandboxTarget } from '@/components/StrategySandbox';
import type { LoadedWeekend } from '@/lib/archiveTiming';
import type { TimingSnapshot, TimingWeekend } from '@/lib/weekendTiming';
import TrackMap from '@/components/TrackMap';
import TimingTower from '@/components/TimingTower';
import LapAnalysis from '@/components/LapAnalysis';
import TimeDeltaTab from '@/components/TimeDeltaTab';
import PracticeDriverCards from '@/components/PracticeDriverCards';
import QualifyingDriverCards from '@/components/QualifyingDriverCards';

const PitWall = dynamic(() => import('@/components/PitWall'), {
  loading: () => <p role="status" className="py-8 text-sm text-zinc-400">Opening the pit wall…</p>,
});

const YEARS = [2026, 2025, 2024];

type Tab = 'animation' | 'lapanalysis' | 'timedelta';
type Workspace = 'weekend' | 'what-if' | 'replay' | 'report' | 'pit-wall';

const MAX_ARCHIVE_WEEKENDS = 5;
const WORKSPACES = [
  { id: 'weekend', label: 'Race Weekend' },
  { id: 'what-if', label: 'Strategy' },
  { id: 'replay', label: 'Replay' },
] as const;

function Spinner({ status }: { status: string }) {
  const stages = PUBLIC_MODE ? [{key:'telemetry', label:'Recorded track and driver data', match:'telemetry'}] : [
    { key: 'track', label: 'Track Layout', match: 'track' },
    { key: 'telemetry', label: 'Telemetry', match: 'telemetry' },
  ];
  const activeStage = stages.findIndex(s => status.toLowerCase().includes(s.match));
  return (
    <div role="status" className="flex flex-col items-center justify-center gap-6 py-24">
      <div className="relative w-12 h-12">
        <div className="w-12 h-12 border-2 border-red-500/15 rounded-full" />
        <div className="absolute inset-0 w-12 h-12 border-2 border-transparent border-t-red-500 rounded-full animate-spin" />
      </div>
      {status && (
        <div className="text-center">
          <p className="text-white/70 text-sm font-medium">{status}</p>
          <div className="flex items-center gap-3 mt-3 justify-center">
            {stages.map((s, i) => (
              <div key={s.key} className="flex items-center gap-1.5">
                <div className={`w-2 h-2 rounded-full transition-all ${
                  i < activeStage ? 'bg-emerald-500' :
                  i === activeStage ? 'bg-red-500 animate-pulse' :
                  'bg-white/15'
                }`} />
                <span className={`text-[11px] ${
                  i < activeStage ? 'text-emerald-500/70' :
                  i === activeStage ? 'text-white/70' :
                  'text-white/20'
                }`}>{s.label}</span>
                {i < stages.length - 1 && <span className="text-white/10 text-[10px] ml-1">→</span>}
              </div>
            ))}
          </div>
        </div>
      )}
    </div>
  );
}

function StatusBar({ message }: { message: string }) {
  return (
    <div className="fixed bottom-4 left-1/2 -translate-x-1/2 bg-black/80 backdrop-blur border border-white/10 text-white/80 text-sm px-5 py-2.5 rounded-full z-50 shadow-xl">
      <span className="inline-block w-2 h-2 bg-red-500 rounded-full mr-2 animate-pulse" />
      {message}
    </div>
  );
}

export default function Home() {
  const [workspace, setWorkspace] = useState<Workspace>('weekend');
  const [pitQuery,setPitQuery] = useState('');
  const [sandboxOpened, setSandboxOpened] = useState(false);
  const [eventKey, setEventKey] = useState('2026-4');
  const [pairs, setPairs] = useState(DEFAULT_DRIVERS);
  const pair = pairs[eventKey];
  const [loadedWeekends, setLoadedWeekends] = useState<LoadedWeekend[]>([]);
  const weekend = [...timingIndex.weekends, ...loadedWeekends.map(entry => entry.weekend)]
    .find(item => `${item.year}-${item.round}` === eventKey) ?? timingIndex.weekends[0];
  const replay = findReplay(catalog.replays, eventKey);
  const [loadedKey, setLoadedKey] = useState('');
  const loadId = useRef(0);
  const [scheduleYear, setScheduleYear] = useState<number>();
  const [year, setYear] = useState(2026);
  const schedulePending = !PUBLIC_MODE && scheduleYear !== year;
  const [races, setRaces] = useState<ScheduleRace[]>([]);
  const [selectedRace, setSelectedRace] = useState('');
  const [sessionType, setSessionType] = useState<string>(PUBLIC_MODE ? 'Race' : 'Qualifying');
  const [qualSession, setQualSession] = useState<'Q1' | 'Q2' | 'Q3'>('Q3');

  const [trackData, setTrackData] = useState<TrackData | null>(null);
  const [sessionData, setSessionData] = useState<SessionData | null>(null);
  const [loading, setLoading] = useState(false);
  const [status, setStatus] = useState('');
  const [error, setError] = useState('');
  const [tab, setTab] = useState<Tab>('animation');
  const [currentTime, setCurrentTime] = useState(0);
  const [focusedDriver, setFocusedDriver] = useState<string | null>(null);
  const [seekToTrel, setSeekToTrel] = useState<number | null>(null);

  const choosePair = useCallback((selection: {primary: string; comparison: string}) => {
    setPairs(previous => ({ ...previous, [eventKey]: selection }));
  }, [eventKey]);

  const rememberTarget = useCallback(({ year, round, driver }: SandboxTarget) => {
    const key = `${year}-${round}`;
    setEventKey(key);
    if (driver) setPairs(previous => ({ ...previous, [key]: selectFocus(previous[key], driver) }));
  }, []);

  // A direct portfolio link goes straight to the pit wall. The weekend stays mounted.
  useEffect(() => {
    const sync = () => {
      if (/^#pit-wall(?:\?|$)/.test(window.location.hash)) {
        setPitQuery(window.location.hash.slice('#pit-wall?'.length, 1024));
        setWorkspace('pit-wall');
      }
      else setWorkspace(old => old === 'pit-wall' ? 'weekend' : old);
    };
    const frame = requestAnimationFrame(sync);
    window.addEventListener('hashchange', sync);
    return () => { cancelAnimationFrame(frame); window.removeEventListener('hashchange', sync); };
  }, []);

  function openWorkspace(next: Workspace) {
    if (next === 'pit-wall' || /^#pit-wall(?:\?|$)/.test(window.location.hash)) {
      setPitQuery('');
      const url = new URL(window.location.href);
      url.hash = next === 'pit-wall' ? 'pit-wall' : '';
      window.history.replaceState(window.history.state, '', url);
    }
    if (next === 'what-if' || next === 'report') setSandboxOpened(true);
    if (next === 'replay' && PUBLIC_MODE) {
      openReplay(eventKey);
      return;
    }
    if (next === 'replay' && workspace !== 'replay' && !loading && !PUBLIC_MODE) {
      if (year !== weekend.year || selectedRace !== weekend.event) {
        setSessionData(null);
        setTrackData(null);
        if (year !== weekend.year) { setRaces([]); setScheduleYear(undefined); }
        setSelectedRace(weekend.event);
        setYear(weekend.year);
      }
    }
    setWorkspace(next);
    window.scrollTo({ top: 0, behavior: 'instant' });
  }

  async function openReplay(key: string) {
    const entry = findReplay(catalog.replays, key);
    setWorkspace('replay');
    setTab('animation');
    window.scrollTo({ top: 0, behavior: 'instant' });
    if (loading && key === loadedKey) {
      setEventKey(key);
      setFocusedDriver(pairs[key]?.primary ?? null);
      return;
    }
    setError('');
    if (!entry) return;
    setEventKey(key);
    setFocusedDriver(pairs[key]?.primary ?? null);
    if (key === loadedKey && sessionData) return;
    const id = ++loadId.current;
    setLoading(true);
    setLoadedKey(key);
    setSessionData(null);
    setTrackData(null);
    setCurrentTime(0);
    setStatus(`Loading ${entry.event} telemetry…`);
    try {
      const result = await fetchPreparedReplay(entry.year, entry.round);
      if (id !== loadId.current) return;
      setTrackData(result.track);
      setSessionData(result.session);
    } catch {
      if (id === loadId.current) setError('Could not load the replay. Check your connection and select Replay to retry.');
    } finally {
      if (id === loadId.current) { setLoading(false); setStatus(''); }
    }
  }

  function rememberWeekend(weekend: TimingWeekend, snapshot: TimingSnapshot) {
    setLoadedWeekends(previous => [{ weekend, snapshot }, ...previous.filter(entry => entry.weekend.file !== weekend.file)].slice(0, MAX_ARCHIVE_WEEKENDS));
  }

  // Handle "Follow fastest lap" from driver cards
  const handleFocusDriver = useCallback((driver: string | null, startTrel: number) => {
    setFocusedDriver(driver);
    setSeekToTrel(startTrel);
    // Clear after brief delay so TrackMap can consume
    setTimeout(() => setSeekToTrel(null), 500);
  }, []);

  // Load schedule whenever year changes
  useEffect(() => {
    if (PUBLIC_MODE || workspace !== 'replay') return;
    let active = true;
    fetchSchedule(year)
      .then(r => {
        if (!active) return;
        setRaces(r);
        setSelectedRace(previous => r.some(race => race.EventName === previous) ? previous : r[0]?.EventName ?? '');
        setError('');
      })
      .catch(() => { if (active) setError('The data service may be waking up. Try again shortly.'); })
      .finally(() => { if (active) setScheduleYear(year); });
    return () => { active = false; };
  }, [year, workspace]);

  const handleLoad = useCallback(async () => {
    if (!selectedRace || schedulePending) return;
    setTab('animation');
    const match = [...timingIndex.weekends, ...loadedWeekends.map(entry => entry.weekend)]
      .find(item => item.year === year && item.event === selectedRace);
    const key = match ? `${match.year}-${match.round}` : '';
    if (key) setEventKey(key);
    setLoadedKey(key);
    setFocusedDriver(pairs[key]?.primary ?? null);
    setLoading(true);
    setError('');
    setTrackData(null);
    setSessionData(null);
    setCurrentTime(0);

    const sessionTypeMap: Record<string, string> = {
      'Practice 1': 'FP1',
      'Practice 2': 'FP2',
      'Practice 3': 'FP3',
      'Qualifying': 'Q',
      'Sprint Quali': 'SQ',
      'Sprint': 'S',
      'Race': 'R'
    };
    const sessionCode = sessionTypeMap[sessionType] ?? 'Q';
    const qual = (sessionCode === 'Q' || sessionCode === 'SQ') ? qualSession : undefined;

    try {
      setStatus(`Loading track layout for ${selectedRace}...`);
      const track = await fetchTrack(year, selectedRace, sessionCode);
      setTrackData(track);

      setStatus(`Loading ${selectedRace} ${year} ${qual ?? sessionType} telemetry...`);
      const session = await fetchSession(year, selectedRace, sessionCode, qual);
      setSessionData(session);
      setStatus('');
    } catch (e: unknown) {
      setError(e instanceof Error ? e.message : 'Failed to load session.');
      setStatus('');
    } finally {
      setLoading(false);
    }
  }, [year, selectedRace, sessionType, qualSession, schedulePending, loadedWeekends, pairs]);

  function selectReplayDrivers(primary: string, comparison: string) {
    if (loadedKey === eventKey) choosePair({ primary, comparison });
    setFocusedDriver(primary);
  }
  const drivers = loadedKey === eventKey && sessionData
    ? [pair?.primary, pair?.comparison].filter(code => code && sessionData.leaderboard.some(row => row.driver === code)) : [];
  const TABS: { id: Tab; label: string; qualOnly?: boolean }[] = [
    { id: 'animation', label: 'Track map' },
    { id: 'lapanalysis', label: 'Lap analysis' },
    { id: 'timedelta', label: 'Time delta' },
  ];

  return (
    <div className="min-h-screen bg-[#0b0c10] text-white">
      {/* Header */}
      <header className="border-b border-white/10 bg-[#101115] sticky top-0 z-40">
        <div className="max-w-[1600px] mx-auto px-4 sm:px-6 py-2.5 sm:py-3 flex flex-wrap items-center gap-x-3 gap-y-1">
          <div className="flex items-center gap-3">
            <div className="w-7 h-7 bg-red-500 rounded-md flex items-center justify-center text-sm font-black">F1</div>
            <span className="font-bold text-base tracking-tight">Telemetry Analysis</span>
          </div>
          <nav aria-label="Workspace" className="flex gap-1 text-xs sm:ml-auto sm:text-sm">
            {WORKSPACES.map(item => {
              const active = workspace === item.id || ((workspace === 'report' || workspace === 'pit-wall') && item.id === 'what-if');
              return <button key={item.id} type="button" onClick={() => openWorkspace(item.id)} aria-pressed={active} className={`border-b-2 px-2.5 py-2 font-semibold sm:px-3 ${active ? 'border-red-500 text-white' : 'border-transparent text-white/60 hover:text-white'}`}>{item.label}</button>;
            })}
          </nav>
          {workspace === 'replay' && !PUBLIC_MODE && sessionData && (
            <span className="text-white/40 text-sm">{selectedRace} · {year} · {sessionType === 'Qualifying' || sessionType === 'Sprint Quali' ? qualSession : sessionType}</span>
          )}
        </div>
      </header>

      <main className="max-w-[1600px] mx-auto px-4 sm:px-6 py-4 flex flex-col gap-4">
        <div hidden={workspace !== 'weekend'}>
          <RaceWeekend eventKey={eventKey} selection={pair} onEvent={setEventKey} onDrivers={choosePair}
            prepared={PUBLIC_MODE} onReplay={() => openWorkspace('replay')}
            onWhatIf={(year, round, driver) => { rememberTarget({ year, round, driver }); openWorkspace('what-if'); }}
            onPitWall={() => openWorkspace('pit-wall')}
            onReport={(year, round, driver) => { rememberTarget({ year, round, driver }); openWorkspace('report'); }}
            loadedWeekends={loadedWeekends} onWeekendLoaded={rememberWeekend} />
        </div>
        {(workspace === 'pit-wall' || workspace === 'what-if' || workspace === 'report') &&
          <div className={'flex flex-wrap items-center justify-between gap-3'+(workspace==='pit-wall'?' mx-auto w-full max-w-6xl':'')}>
            <div role="group" aria-label="Strategy view" className="inline-flex gap-1 rounded-md border border-white/10 bg-white/[.03] p-1">
              {(['what-if','pit-wall'] as const).map(view =>
                <button key={view} type="button" aria-pressed={view === 'pit-wall' ? workspace === view : workspace !== 'pit-wall'}
                  onClick={() => openWorkspace(view)} className="rounded px-3 py-2 text-sm font-medium text-zinc-400 hover:text-white aria-pressed:bg-white/10 aria-pressed:text-white">
                  {view === 'what-if' ? 'Compare plans' : 'Pit wall'}
                </button>)}
            </div>
            {workspace === 'pit-wall' && <button type="button" onClick={() => openWorkspace('weekend')}
              className="py-2 text-sm text-zinc-300 hover:text-white">← {weekend.location} {weekend.year} timing</button>}
          </div>}
        {workspace === 'pit-wall' && <PitWall key={pitQuery} query={pitQuery} location={weekend.location} primary={pair?.primary} comparison={pair?.comparison} />}
        {sandboxOpened && <div hidden={workspace !== 'what-if' && workspace !== 'report'}>
          <StrategySandbox active={workspace === 'what-if' || workspace === 'report'}
            showReport={workspace === 'report'} onView={report => openWorkspace(report ? 'report' : 'what-if')}
            target={{ year: weekend.year, round: weekend.round, driver: pair?.primary ?? '' }}
            loadedWeekends={loadedWeekends} onTargetChange={rememberTarget} onOpenWeekend={() => openWorkspace('weekend')} />
        </div>}
        {workspace === 'replay' && <>
        {PUBLIC_MODE ? <div className="flex flex-wrap items-center justify-between gap-3">
          <div>
            <p className="mb-1 text-xs font-medium text-zinc-400">{weekend.year} · {weekend.location} · Recorded race</p>
            <h1 className="text-2xl font-bold tracking-tight">{weekend.event}</h1>
          </div>
          <button className="rounded-md border border-white/15 px-3 py-2 text-sm hover:bg-white/10" onClick={() => openWorkspace('weekend')}>Weekend timing</button>
          {!replay && <section className="w-full rounded-lg border border-white/10 bg-[#14151a] p-5">
            <h2 className="font-semibold">No race recording for this weekend</h2>
            <p className="mt-1 text-sm text-zinc-400">Your timing selection is saved. Choose a recorded race to switch weekends.</p>
            {catalog.replays.map(entry => <button key={entry.manifest} className="mt-4 rounded-md bg-red-600 px-4 py-2 text-sm font-semibold" onClick={() => openReplay(`${entry.year}-${entry.round}`)}>Watch {entry.event} · {entry.year}</button>)}
          </section>}
          {replay && error && <p className="w-full text-sm text-amber-200" role="alert">{error} <button className="ml-2 underline" onClick={() => openReplay(eventKey)}>Retry</button></p>}
        </div> : <>
        {/* Session Selector */}
        <div className="bg-white/[0.03] rounded-lg border border-white/10 p-5">
          <h2 className="text-white/50 text-xs font-bold uppercase tracking-widest mb-4">Session Selection</h2>
          <div className="flex flex-wrap items-end gap-4">
            {/* Year */}
            <div>
              <label className="block text-white/40 text-xs mb-1.5 uppercase tracking-wider">Year</label>
              <div className="flex gap-1.5">
                {YEARS.map(y => (
                  <button key={y} disabled={loading} onClick={() => { if (y === year) return; setYear(y); setScheduleYear(undefined); setRaces([]); setSelectedRace(''); setSessionData(null); setTrackData(null); }}
                    className={`px-3 py-1.5 rounded-lg text-sm font-semibold transition-all ${year === y ? 'bg-red-500 text-white' : 'bg-white/10 text-white/60 hover:bg-white/20'}`}>
                    {y}
                  </button>
                ))}
              </div>
            </div>

            {/* Grand Prix */}
            <div className="flex-1 min-w-[200px]">
              <label className="block text-white/40 text-xs mb-1.5 uppercase tracking-wider">Grand Prix</label>
              <select disabled={loading} value={selectedRace} onChange={e => { setSelectedRace(e.target.value); setSessionData(null); }}
                className="w-full bg-white/10 text-white text-sm rounded-xl px-3 py-2 border border-white/15 focus:outline-none focus:border-red-500 transition">
                {races.map(r => (
                  <option key={r.EventName} value={r.EventName} style={{ background: '#0f0f1a' }}>{r.EventName}</option>
                ))}
              </select>
            </div>

            {/* Session Type */}
            <div>
              <label className="block text-white/40 text-xs mb-1.5 uppercase tracking-wider">Session</label>
              <div className="flex flex-wrap gap-1.5">
                {(PUBLIC_MODE ? ['Race'] : ['Practice 1', 'Practice 2', 'Practice 3', 'Qualifying', 'Sprint Quali', 'Sprint', 'Race']).map(s => (
                  <button key={s} disabled={loading} onClick={() => { setSessionType(s); setSessionData(null); }}
                    className={`px-3 py-1.5 rounded-lg text-sm font-semibold transition-all ${sessionType === s ? 'bg-red-500 text-white' : 'bg-white/10 text-white/60 hover:bg-white/20'}`}>
                    {s}
                  </button>
                ))}
              </div>
            </div>

            {/* Qual session */}
            {(sessionType === 'Qualifying' || sessionType === 'Sprint Quali') && (
              <div>
                <label className="block text-white/40 text-xs mb-1.5 uppercase tracking-wider">Phase</label>
                <div className="flex gap-1.5">
                  {(['Q1', 'Q2', 'Q3'] as const).map(q => (
                    <button key={q} disabled={loading} onClick={() => { setQualSession(q); setSessionData(null); }}
                      className={`px-3 py-1.5 rounded-lg text-sm font-bold transition-all ${qualSession === q ? 'bg-red-500 text-white' : 'bg-white/10 text-white/60 hover:bg-white/20'}`}>
                      {q}
                    </button>
                  ))}
                </div>
              </div>
            )}

            <button onClick={handleLoad} disabled={loading || schedulePending || !selectedRace || !races.some(r => r.EventName === selectedRace)}
              className="px-7 py-2.5 bg-red-500 hover:bg-red-600 disabled:opacity-40 disabled:cursor-not-allowed text-white font-bold rounded-md text-sm transition-colors">
              {loading ? 'Loading...' : 'Load Session'}
            </button>
          </div>

          {error && (
            <div className="mt-4 bg-red-500/10 border border-red-500/30 text-red-400 rounded-xl px-4 py-3 text-sm">
              {error}
            </div>
          )}
        </div>

        {schedulePending && <p role="status">Loading sessions…</p>}
        </>}
        {loading && (!PUBLIC_MODE || !!replay) && <Spinner status={status} />}

        {/* Main content */}
        {!loading && sessionData && trackData && (!PUBLIC_MODE || (replay && loadedKey === eventKey)) && (
          <>
            {/* Tabs */}
            <div className="flex flex-wrap gap-1 bg-white/5 p-1 rounded-md w-fit border border-white/10">
              {TABS.map(t => {
                const disabled = t.qualOnly && sessionType !== 'Qualifying';
                return (
                  <button key={t.id}
                    onClick={() => !disabled && setTab(t.id)}
                    disabled={disabled}
                    className={`px-2.5 py-2 rounded-md text-xs sm:text-sm font-semibold transition-colors ${tab === t.id ? 'bg-white/10 text-white' : disabled ? 'text-white/20 cursor-not-allowed' : 'text-white/60 hover:text-white hover:bg-white/10'}`}>
                    {t.label}
                    {disabled && <span className="ml-1.5 text-[10px] opacity-60">Qual only</span>}
                  </button>
                );
              })}
            </div>

            <AnimatePresence mode="wait">
              {tab === 'animation' && (
                <motion.div key="animation"
                  initial={{ opacity: 0 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}
                  className="flex flex-col gap-5">
                  {/* Track map + timing tower row */}
                  <div className="grid items-start lg:grid-cols-[minmax(0,1fr)_394px] gap-3">
                    <div className="bg-white/[0.03] rounded-lg border border-white/10 p-4 flex flex-col">
                      <h2 className="text-white font-bold text-sm uppercase tracking-widest mb-4 shrink-0 flex items-center gap-2">
                        <span className="w-1.5 h-4 bg-red-500 rounded-full" />Recorded Replay
                        {focusedDriver && (
                          <span className="ml-auto text-[10px] flex items-center gap-1.5 font-normal normal-case tracking-normal">
                            <span className="w-1.5 h-1.5 rounded-full bg-red-500 animate-pulse" />
                            Following {focusedDriver}
                            <button onClick={() => setFocusedDriver(null)} aria-label="Show all drivers" className="text-white/60 hover:text-white ml-1">✕</button>
                          </span>
                        )}
                      </h2>
                      <div className="flex-1 min-h-0">
                        <TrackMap
                          trackData={trackData}
                          sessionData={sessionData}
                          onTimeUpdate={setCurrentTime}
                          focusedDriver={focusedDriver}
                          seekTo={seekToTrel}
                          initialTime={currentTime}
                        />
                      </div>
                    </div>
                    <div className="bg-white/[0.03] rounded-lg border border-white/10 p-4 overflow-auto max-h-[calc(50vh+11rem)]">
                      <h2 className="text-white font-bold text-sm uppercase tracking-widest mb-4 flex items-center gap-2">
                        <span className="w-1.5 h-4 bg-red-500 rounded-full" />Timing Tower
                      </h2>
                      <TimingTower
                        leaderboard={sessionData.leaderboard}
                        sessionData={sessionData}
                        currentTime={currentTime}
                        isPractice={['Practice 1', 'Practice 2', 'Practice 3'].includes(sessionType)}
                      />
                    </div>
                  </div>

                  {/* Practice driver cards */}
                  {sessionData.practiceDriverData && ['Practice 1', 'Practice 2', 'Practice 3'].includes(sessionType) && (
                    <div className="bg-white/[0.03] rounded-lg border border-white/10 p-4">
                      <PracticeDriverCards
                        data={sessionData.practiceDriverData}
                        sessionData={sessionData}
                        currentTime={currentTime}
                        sessionName={`${sessionType} · ${selectedRace} ${year}`}
                      />
                    </div>
                  )}

                  {/* Qualifying driver cards */}
                  {sessionData.practiceDriverData && ['Qualifying', 'Sprint Qualifying'].includes(sessionType) && (
                    <div className="bg-white/[0.03] rounded-lg border border-white/10 p-4">
                      <QualifyingDriverCards
                        data={sessionData.practiceDriverData}
                        currentTime={currentTime}
                        sessionName={`${sessionType} · ${qualSession} · ${selectedRace} ${year}`}
                        onFocusDriver={handleFocusDriver}
                      />
                    </div>
                  )}
                </motion.div>
              )}

              {tab === 'lapanalysis' && (
                <motion.div key="lapanalysis"
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <LapAnalysis sessionData={sessionData} initialDrivers={drivers} onDrivers={selectReplayDrivers} />
                </motion.div>
              )}

              {tab === 'timedelta' && (
                <motion.div key="timedelta"
                  initial={{ opacity: 0, y: 10 }} animate={{ opacity: 1, y: 0 }} exit={{ opacity: 0 }}>
                  <TimeDeltaTab sessionData={sessionData} initialDrivers={drivers}
                    onDrivers={selectReplayDrivers} />
                </motion.div>
              )}
            </AnimatePresence>
          </>
        )}

        {!PUBLIC_MODE && !loading && !sessionData && !schedulePending && (
          <div className="flex flex-col items-center justify-center py-28 gap-5">
            <div className="text-center">
              <p className="text-white/60 text-base font-semibold">No session loaded</p>
              <p className="text-white/30 text-sm mt-1">Select a year, Grand Prix and session type above, then click <span className="text-red-400 font-medium">Load Session</span></p>
            </div>
            <div className="flex gap-6 text-[11px] text-white/20 mt-2">
              {['Track Map', 'Timing Tower', 'Lap Analysis', 'Time Delta'].map(f => (
                <span key={f} className="flex items-center gap-1.5">
                  <span className="w-1 h-1 rounded-full bg-red-500/50" />{f}
                </span>
              ))}
            </div>
          </div>
        )}
        </>}
      </main>

      {workspace === 'replay' && !PUBLIC_MODE && status && <StatusBar message={status} />}
    </div>
  );
}
