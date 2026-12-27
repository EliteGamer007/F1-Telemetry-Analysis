'use client';

import dynamic from 'next/dynamic';
import { useEffect, useRef, useState } from 'react';
import { ArrowRight, ChevronDown, Play } from 'lucide-react';
import {
  CASES, SEEDS, PIT_BASE, circuitFor, colours, compounds, validIndex, validSeasons,
  type Case, type Seed, type PitIndex, type Result, type Seasons, type Tyre,
} from '@/lib/pitWall';

const Experiment = dynamic(() => import('./PitExperiment'), { loading: () => <p role="status">Preparing the strategy model…</p> });
const Playback = dynamic(() => import('./PitPlayback'), { loading: () => <p role="status">Opening the race…</p> });
const panel = 'rounded-lg border border-white/10 bg-[#14151a] p-4 sm:p-5';
const field = 'mt-1 w-full min-w-0 rounded-md border border-white/15 bg-[#191a20] px-2 py-2.5 text-sm text-white';
const secondary = 'rounded-md border border-white/15 px-3 py-2 text-sm text-zinc-200 hover:bg-white/5';
const toggle = 'flex w-full cursor-pointer items-center justify-between gap-2 text-sm font-semibold';
type Context = {query:string;location: string; primary?: string; comparison?: string};

function useFile<T>(file: string, valid: (x: unknown) => x is T) {
  const [data,setData] = useState<T | null>(null);
  const [failed,setFailed] = useState(false);
  const [attempt,setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    fetch(PIT_BASE + '/' + file, {signal: controller.signal, cache: attempt ? 'reload' : 'default'})
      .then(res => { if (!res.ok) throw Error(); return res.json(); })
      .then(result => {
        if (!valid(result)) throw Error();
        if (!controller.signal.aborted) setData(result);
      }).catch(() => { if (!controller.signal.aborted) setFailed(true); });
    return () => controller.abort();
  }, [attempt,file,valid]);
  return {data, failed, retry: () => {setFailed(false);setAttempt(a=>a+1);}};
}

function Outline({points,name}: {points: string; name: string}) {
  const pts = points.split(' ').map(point=>point.split(',').map(Number));
  const span = (i: number) => Math.max(...pts.map(p=>p[i])) - Math.min(...pts.map(p=>p[i]));
  const scale = Math.min(144/span(1),76/span(0));
  const line = span(1)>span(0)*1.2 ? pts.map(([x,y])=>[80+(y-44)*scale,44-(x-80)*scale]) : pts;
  return <svg role="img" aria-label={name + ' circuit'} viewBox="0 0 160 88" className="w-20 shrink-0 sm:w-36">
    <polygon points={line.map(p=>p.join(',')).join(' ')} stroke="#d1d5db" fill="none" strokeWidth="3" strokeLinejoin="round"/>
    <circle cx={line[0][0]} cy={line[0][1]} r="4" fill="#ef4444"/>
  </svg>;
}

function TyrePlan({label, result, start}: {label: string; result: Result; start: Tyre}) {
  const [pos, stops] = result;
  const stints: [number,Tyre][] = [[0,start], ...stops];
  return <div className="grid grid-cols-[1fr_auto] items-center gap-x-4 gap-y-1 sm:grid-cols-[9rem_minmax(0,1fr)_3rem]">
    <span className="text-sm font-medium">{label}</span>
    <div className="col-span-2 row-start-2 sm:col-span-1 sm:col-start-2 sm:row-start-1">
      <div aria-hidden className="mb-1.5 flex h-2.5 gap-[3px]">
        {stints.map(([lap,tyre],i)=><span key={lap} className="rounded-sm" style={{backgroundColor:colours[tyre],flex:(stints[i+1]?.[0] ?? 20)-lap}}/>)}
      </div>
      <div className="flex flex-wrap gap-x-2 text-xs text-zinc-300">{stints.map(([lap,t],i)=>
        <span key={lap}>{i>0 && <span className="mr-2 text-zinc-500">→</span>}{lap ? 'L'+lap : 'Start'} {compounds[t]}</span>)}</div>
    </div>
    <strong className="text-right text-lg">P{pos}</strong>
  </div>;
}

function RealSeasons({index, track, driver}: {index: PitIndex; track: string; driver: string}) {
  const {data,failed,retry} = useFile<Seasons>('seasons.json', validSeasons);
  const [pick,setPick] = useState(track);
  const [focus,setFocus] = useState(driver);
  if (!data) return <div className="mt-4 text-sm" role="status">{failed ? <>Season timing unavailable. <button className={secondary} onClick={retry}>Retry</button></> : 'Loading race timing…'}</div>;
  const years = ['2026','2025'] as const;
  const names = (key:string) => index.circuits[key]?.name ?? data[key]?.['2026']?.location ?? key;
  const codes = [...new Set(years.flatMap(year=>Object.keys(data[pick]?.[year]?.drivers ?? {})))].sort();
  const selected = codes.includes(focus) ? focus : codes[0];
  return <div className="mt-4 space-y-4">
    <div className="flex flex-wrap gap-3 text-xs text-zinc-400">
      <label className="min-w-36 flex-1">Recorded circuit<select className={field} value={pick} onChange={e=>setPick(e.target.value)}>
        {Object.keys(data).sort((a,b)=>names(a).localeCompare(names(b))).map(key=><option value={key} key={key}>{names(key)}</option>)}
      </select></label>
      <label className="min-w-32 flex-1">Recorded driver<select className={field} value={selected} onChange={e=>setFocus(e.target.value)}>
        {codes.map(code=><option key={code}>{code}</option>)}
      </select></label>
    </div>
    {focus !== selected && <p className="text-xs text-amber-200">{focus} has no lap times here. Showing {selected}.</p>}
    <div className="divide-y divide-white/10 border-y border-white/10" aria-live="polite">
      {years.map(year=>{
        const event = data[pick]?.[year];
        const d = event?.drivers[selected];
        return <div key={year} className="grid grid-cols-[4rem_1fr] gap-2 py-3 text-sm sm:grid-cols-[5rem_1fr_1fr]">
          <strong>{year}</strong>
          {event && d ? <>
            <div><div>{d.sets.map(([lap,t])=>'L'+lap+' '+compounds[t]).join(' → ') || 'No tyre data'}</div>
              <p className="mt-1 text-xs text-zinc-400">{event.date} · Session {event.session}</p></div>
            <div className="col-start-2 sm:col-start-3">Best {d.best.toFixed(3)} s · Median {d.median.toFixed(3)} s
              <p className={'mt-1 text-xs '+(d.timed < d.through ? 'text-amber-300' : 'text-zinc-400')}>
                {d.timed} timed laps through L{d.through}{d.timed < d.through && ' · Partial timing'}
              </p></div>
          </> : <span className="col-start-2 text-zinc-400 sm:col-span-2">{event ? 'No recorded laps for '+selected : 'No verified race timing in this archive'}</span>}
        </div>;
      })}
    </div>
    <p className="text-xs leading-relaxed text-zinc-400">Recorded stint starts and available lap times from <a className="underline" href="https://openf1.org/docs/">OpenF1</a> · <a className="underline" href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>. Includes pit and caution laps. Tyre changes can occur during interruptions. These full races use different cars and conditions from the 20-lap simulation.</p>
  </div>;
}

function Evidence({index,track}: {index: PitIndex;track: string}) {
  const meta = index.circuits[track];
  const {confirmation,team_trials: pairs,rejoin_validation: cycles} = index.validation;
  const near = cycles.near;
  return <details className={panel+' group'}>
    <summary className={toggle}>Model and validation<ChevronDown size={16} className="group-open:rotate-180" /></summary>
    <div className="mt-4 space-y-3 text-sm leading-relaxed text-zinc-300">
      <p><b className="text-white">{meta.name}</b> · {meta.event.slice(-4)} race calibration · {meta.layout} layout · {meta.pit.toFixed(2)} s green pit loss {meta.stops<4 ? '(reference estimate)' : '('+meta.stops+' stops)'} · {meta.vsc.toFixed(2)} s under VSC.</p>
      <p>Four strategists use A* to plan tyre stops, update estimates of rival wear from lap times and use minimax in close battles. The same eight drivers run at each circuit. Wear and fuel are scaled to 20 laps.</p>
      <p><b className="text-white">Real timing.</b> Across {confirmation.all.laps.toLocaleString('en-US')} eligible laps in {Object.keys(confirmation.events).length} separate races, the historical estimator missed by {confirmation.all.forecast.toFixed(3)} s on average. Repeating the last lap missed by {confirmation.all.last.toFixed(3)} s. The sprint uses different wear rates.</p>
      <p><b className="text-white">Close pit calls.</b> The estimator predicted the order after the out-lap in {near.correct}/{near.pairs} rival comparisons. Using the last-lap difference got {near.persistence} right. Pairs can share a stop.</p>
      <p><b className="text-white">Weather.</b> Changing just Mercedes’ forecast method across {pairs.pairs} matched showers made the team faster {pairs.faster} times and slower {pairs.slower} times. The forecast range averaged {Math.abs(pairs.mean_saved).toFixed(3)} s {pairs.mean_saved<0?'slower':'faster'} per car.</p>
      <p className="text-xs text-zinc-400">Illustrative passing thresholds, tyre stock and driver offsets. Timing checks cannot establish an optimal strategy. Circuit shapes adapted from MultiViewer and FastF1. <a href="https://github.com/EliteGamer007/F1-Strategy-MAS/blob/main/docs/CIRCUITS.md" className="underline">Method and sources</a></p>
    </div>
  </details>;
}

function Workspace({index,location,primary,comparison,query}: Context & {index: PitIndex}) {
  const requested = circuitFor(location);
  const available = requested && index.circuits[requested];
  const params = new URLSearchParams(query);
  const circuit=params.get('track')??'', code=params.get('driver')??'';
  const kind=params.get('scenario') as Case, run=Number(params.get('seed')) as Seed;
  const linked=Object.hasOwn(index.circuits,circuit) && Object.hasOwn(index.drivers,code) &&
    Object.hasOwn(CASES,kind) && SEEDS.includes(run);
  const [track,setTrack] = useState(linked ? circuit : available && requested ? requested : 'miami');
  const [driver,setDriver] = useState(linked ? code : primary && index.drivers[primary] ? primary : 'RUS');
  const [customDriver,setCustomDriver] = useState(linked);
  const [customTrack,setCustomTrack] = useState(linked);
  const recordedDriver = !customDriver && primary ? primary : driver;
  const recordedTrack = !customTrack && requested ? requested : track;
  const [scenario,setScenario] = useState<Case>(linked ? kind : 'mixed');
  const [seed,setSeed] = useState<Seed>(linked ? run : 42);
  const [experiment,setExperiment] = useState(linked && params.has('plan'));
  const trialButton=useRef<HTMLButtonElement>(null);
  const [watch,setWatch] = useState(false);
  const [history,setHistory] = useState(false);
  const runner = index.drivers[driver];
  const profile = index.circuits[track];
  const trials = index.runs[track][seed];
  const a = trials.standard[driver], b = trials[scenario][driver];
  const [lap, compound] = b[1][0], diff = lap - a[1][0][0];
  const event = {standard:'Dry race at 32°C.',mixed:'Rain starts on lap 4 and stops on lap 11.',
    shower:'A heavier shower starts on lap 4 and stops on lap 11.',heat:'Track temperature is 52°C throughout the race.',
    vsc:'A virtual safety car slows the field on lap 4.'}[scenario];
  const first = (entry:Result) => 'L'+entry[1][0][0]+' '+compounds[entry[1][0][1]];
  const compare = [comparison,primary].find(code => code && code !== driver && index.drivers[code]);
  const results = trials[scenario];
  const control = 'min-w-0 text-xs font-medium text-zinc-400';
  const open = useRef<HTMLButtonElement>(null);
  function choose(code: string) {setCustomDriver(true);setDriver(code);}
  return <section aria-label="Pit wall" className="mx-auto w-full max-w-6xl space-y-4">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <div><h1 className="text-2xl font-semibold tracking-tight sm:text-3xl">Pit wall</h1>
        <p className="mt-1 text-sm text-zinc-400">Follow four teams through a race or test a different pit stop.</p></div>
      <span className="rounded-md border border-amber-300/20 bg-amber-300/[.06] px-2.5 py-1.5 text-xs text-amber-200">Simulated · 20 laps · 8 cars</span>
    </div>
    {(!available || (primary && !index.drivers[primary])) && <p role="status" className="text-sm text-amber-200">
      {!available && location+' has no matching simulation. '}{primary && !index.drivers[primary] && primary+' is outside the eight-car grid. '}
      Simulating {runner.name} at {profile.name}. Your weekend selection is saved.</p>}
    <div className="grid grid-cols-2 gap-3 md:grid-cols-[1fr_1fr_1fr_6rem]">
      <label className={control}>Circuit<select className={field} value={track} onChange={e=>{setCustomTrack(true);setTrack(e.target.value);}}>
        {Object.keys(index.circuits).sort((a,b)=>index.circuits[a].name.localeCompare(index.circuits[b].name)).map(k=><option value={k} key={k}>{index.circuits[k].name}</option>)}
      </select></label>
      <label className={control}>Driver<select className={field} value={driver} onChange={e=>choose(e.target.value)}>
        {Object.entries(index.drivers).map(([c,d])=><option key={c} value={c}>{c} · {d.name}</option>)}
      </select></label>
      <label className={control}>Race conditions<select className={field} value={scenario} onChange={e=>setScenario(e.target.value as Case)}>
        {Object.entries(CASES).map(([k,v])=><option key={k} value={k}>{v}</option>)}
      </select></label>
      <label className={control} title="Repeat a race with different random events">Race seed<select className={field} value={seed} onChange={e=>setSeed(Number(e.target.value) as Seed)}>
        {SEEDS.map(value=><option key={value}>{value}</option>)}
      </select></label>
    </div>
    {experiment ? <Experiment key={[track,driver,scenario,seed].join('-')} index={index}
      ctx={{track,driver,scenario,seed}} shared={linked && circuit===track && driver===code && seed===run && scenario===kind ? params.get('plan') : null}
      close={()=>{window.history.replaceState(window.history.state,'','#pit-wall');setExperiment(false);requestAnimationFrame(()=>trialButton.current?.focus());}}/>
    : watch ? <Playback key={[track,scenario,seed].join('-')} index={index} track={track} driver={driver}
      select={choose} scenario={scenario} seed={seed} close={()=>{setWatch(false);requestAnimationFrame(()=>open.current?.focus());}}/>
    : <>
      <section className={panel}>
        <div className="flex items-center justify-between gap-2 border-b border-white/10 pb-4" aria-live="polite">
          <div>
            <div className="mb-1.5 flex items-center gap-2 text-xs font-semibold text-zinc-400">
              <span className="h-3 w-1 rounded-sm" style={{backgroundColor:runner.color}}/>{runner.team} · {profile.name}
            </div>
            <h2 className="text-xl font-semibold tracking-tight sm:text-2xl">{runner.name} {scenario==='standard' ? 'pits on lap '+lap :
              diff ? 'pits '+Math.abs(diff)+(Math.abs(diff)===1?' lap':' laps')+(diff<0?' earlier':' later') : 'keeps the lap '+lap+' stop'}</h2>
            <p className="mt-1 text-sm text-zinc-400">{event} {scenario!=='standard' && (compound===a[1][0][1] ? 'Both plans switch to '+compounds[compound].toLowerCase()+' tyres.' :
              'The first stop changes from '+compounds[a[1][0][1]].toLowerCase()+' to '+compounds[compound].toLowerCase()+' tyres.')}</p>
          </div>
          <Outline points={profile.outline} name={profile.name}/>
        </div>
        <div className="space-y-5 py-5">
          <TyrePlan label="Dry · 32°C" result={a} start={runner.start}/>
          {scenario!=='standard' && <TyrePlan label={CASES[scenario]} result={b} start={runner.start}/>}
        </div>
        <div className="flex flex-wrap items-center justify-between gap-3 border-t border-white/10 pt-4">
          <button ref={open} className="inline-flex items-center gap-2 rounded-md bg-[#ba2128] px-4 py-2.5 text-sm font-semibold text-white hover:bg-[#d02b34]" onClick={()=>setWatch(true)}><Play size={15} fill="currentColor"/> Watch simulation</button>
          <button ref={trialButton} onClick={()=>setExperiment(true)} className={secondary+' font-semibold'}>Try your own call</button>
          {compare && <button onClick={()=>choose(compare)} className="inline-flex items-center gap-1 text-sm text-zinc-300 hover:text-white">Follow {index.drivers[compare].name} <ArrowRight size={14}/></button>}
          <span className="text-xs text-zinc-400">Stop laps mark pit entry</span>
        </div>
        <details className="group mt-4 border-t border-white/10 pt-4">
          <summary className={toggle}>See all eight drivers<ChevronDown className="group-open:rotate-180" size={16}/></summary>
          <table className="mt-3 w-full text-left text-xs sm:text-sm">
            <thead className="text-zinc-400"><tr><th>Driver</th><th>Dry stop</th>{scenario!=='standard' && <th>Scenario stop</th>}<th className="text-right">Finish</th></tr></thead>
            <tbody>{Object.keys(results).sort((x,y)=>results[x][0]-results[y][0]).map(c=>
              <tr key={c} className={'border-t border-white/10 '+(driver===c?'bg-white/[.05]':'')}>
                <td><button aria-pressed={c===driver} onClick={()=>choose(c)} className="py-3 pr-2 font-bold hover:underline" style={{color:index.drivers[c].color}}>{c}</button></td>
                <td>{first(trials.standard[c])}</td>{scenario!=='standard' && <td>{first(results[c])}</td>}
                <td className="text-right tabular-nums">{scenario!=='standard' && 'P'+trials.standard[c][0]+' → '}P{results[c][0]}</td>
              </tr>)}</tbody>
          </table>
        </details>
      </section>
      <details className={panel+' group'} onToggle={e=>setHistory(e.currentTarget.open)}>
        <summary className={toggle}>Real races · 2026 and 2025<ChevronDown size={16} className="group-open:rotate-180"/></summary>
        {history && <RealSeasons key={recordedTrack+recordedDriver} index={index} track={recordedTrack} driver={recordedDriver}/>}
      </details>
      <Evidence index={index} track={track}/>
    </>}
  </section>;
}

export default function PitWall(props:Context) {
  const {data,failed,retry} = useFile<PitIndex>('index.json',validIndex);
  if(!data) return <div role="status" className={panel}>{failed ? <>Pit wall data unavailable. <button className={secondary} onClick={retry}>Retry</button></> : 'Loading the simulated grid…'}</div>;
  return <Workspace key={props.location+props.primary} index={data} {...props}/>;
}
