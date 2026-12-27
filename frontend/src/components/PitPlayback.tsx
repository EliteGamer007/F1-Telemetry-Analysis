'use client';

import { useEffect, useMemo, useState } from 'react';
import { ArrowLeft, Pause, Play, RotateCcw } from 'lucide-react';
import {
  colours, compounds, eventsAt, frameAt, positionAt, readRecording,
  type Case, type Decision, type PitIndex, type Radio, type Recording, type Seed,
} from '@/lib/pitWall';

type Props = {
  index: PitIndex; track: string; driver: string; select: (code:string)=>void;
  scenario: Case; seed: Seed; close: ()=>void;
};
const surface = 'rounded-lg border border-white/10 bg-[#14151a]';
const button = 'rounded-md border border-white/15 px-3 py-2 text-sm hover:bg-white/5 disabled:opacity-40';
const clock = (seconds:number) => Math.floor(seconds/60)+':'+String(Math.floor(seconds%60)).padStart(2,'0');

export default function PitPlayback(props: Props) {
  const {track, seed, scenario, index} = props;
  const [attempt, retry] = useState(0);
  const [failed, setFailed] = useState(false);
  const [race, setRace] = useState<Recording>();
  useEffect(() => {
    const controller = new AbortController();
    readRecording(track,seed,scenario,controller.signal).then(run => {
      if (!run.drivers.every(code => Object.hasOwn(index.drivers,code))) throw Error();
      if (!controller.signal.aborted) setRace(run);
    }).catch(() => {if (!controller.signal.aborted) setFailed(true);});
    return () => controller.abort();
  }, [track,seed,scenario,attempt,index]);
  return <div className="space-y-3">
    <button type="button" className="flex items-center gap-2 py-1.5 text-sm text-zinc-300 hover:text-white" onClick={props.close}>
      <ArrowLeft size={16}/> Back to comparison
    </button>
    {race ? <Player {...props} race={race}/> : <div role="status" className={surface+' p-5 text-sm'}>
      {failed ? <>Recording unavailable. <button className={button} onClick={()=>{setFailed(false);retry(x=>x+1);}}>Try again</button></> : 'Loading the simulation…'}
    </div>}
  </div>;
}

type Point = [number,number];
function mapProjection({line,pit}: Recording['track']) {
  const bounds = (i:number) => {
    const values = [...line,...pit].map(p=>p[i]);
    const low = Math.min(...values), high = Math.max(...values);
    return {mid:(low+high)/2, size:high-low};
  };
  const x = bounds(0), y = bounds(1), rotate = y.size > x.size*1.2;
  const scale = Math.min(534/(rotate?y.size:x.size),248/(rotate?x.size:y.size));
  function project([a,b]:Point):Point {
    const dx = (a-x.mid)*scale, dy = (b-y.mid)*scale;
    return rotate ? [310+dy,172+dx] : [310+dx,172-dy];
  }
  const path = (points:Point[]) => points.map(p=>project(p).map(c=>c.toFixed(1)).join(',')).join(' ');
  return {project, main:path(line), lane:path(pit), start:project(line[0])};
}

function initialTick(race:Recording, driver:string) {
  const calls = race.events.filter((e): e is Decision => e.type==='decision' && e.driver===driver);
  const trigger = race.case==='vsc' ? 'incident' : 'weather';
  return (calls.find(e=>e.cause===trigger) ?? calls[0])?.tick ?? 0;
}

function Player({race,index,driver,select,track}: Props & {race: Recording}) {
  const [tick,setTick] = useState(()=>initialTick(race,driver));
  const [playing,setPlaying] = useState(false);
  const [speed,setSpeed] = useState(24);
  const duration = race.frames.at(-1)![0];
  const ended = tick >= duration;
  const map = useMemo(()=>mapProjection(race.track), [race]);
  const calls = useMemo(()=>race.events.filter((e):e is Decision =>
    e.type==='decision' && e.driver===driver), [driver,race]);
  const [sample,lap,flag,water,cars] = frameAt(race,tick);
  const past = calls.filter(e=>e.tick<=tick);
  const latest = past.at(-1);
  const previous = past.findLast(e=>e.tick<tick);
  const next = calls.find(e=>e.tick>tick);
  const radio = eventsAt(race,sample).filter((e):e is Radio =>
    e.type==='radio' && (e.driver===driver || e.sender==='Race control')).reverse();
  const outcome = radio.find(msg=>msg.driver===driver && /after both stops|was superseded/.test(msg.text));
  const person = index.drivers[driver];
  const [plan,tyre] = race.grid[driver];
  const field = race.drivers.map((code,i)=>({code, car:cars[i], xy:map.project(positionAt(race,tick,i))}));
  const tower = [...field].sort((a,b) => {
    if (a.car[3]===2 && b.car[3]===2) return race.results[a.code].position - race.results[b.code].position;
    return b.car[0]-a.car[0];
  });

  function seek(t:number) { setPlaying(false); setTick(t); }
  useEffect(() => {
    if (!playing || ended) return;
    let id = 0, last = performance.now();
    const advance = (now:number) => {
      const elapsed = Math.max(0,Math.min(now-last,100));
      if (elapsed >= 1000/35) {
        last = now;
        setTick(t=>Math.min(duration,t+elapsed*speed/(1000*race.tickSeconds)));
      }
      id = requestAnimationFrame(advance);
    };
    function background() { if (document.hidden) setPlaying(false); }
    document.addEventListener('visibilitychange',background);
    id = requestAnimationFrame(advance);
    return () => {
      cancelAnimationFrame(id);
      document.removeEventListener('visibilitychange',background);
    };
  }, [playing,ended,speed,race,duration]);

  return <>
    <section className={surface+' p-3 sm:p-4'} aria-label="Simulation player">
      <div className="flex flex-wrap items-center justify-between gap-2 border-b border-white/10 pb-3 text-sm tabular-nums">
        <h2 className="font-semibold">{index.circuits[track].name} · Lap {lap} / 20</h2>
        <span className="text-xs text-zinc-300">{water ? water+'% wet' : latest?.tick===sample && latest.cause==='weather' && lap===4 ? 'Rain starting' : 'Dry'} · <span className={flag==='VSC'?'text-yellow-300':flag==='GREEN'?'text-emerald-300':'text-white'}>{flag==='GREEN'?'Green flag':flag==='VSC'?'Virtual safety car':'Chequered flag'}</span></span>
      </div>
      <div className="grid items-center gap-2 py-3 md:grid-cols-[minmax(0,1fr)_13rem]">
        <svg viewBox="0 0 620 336" role="img" aria-label={driver+' at '+index.circuits[track].name+' on lap '+lap} className="mx-auto w-full max-w-[640px]">
          <g fill="none" strokeLinejoin="round" strokeLinecap="round">
            <polyline points={map.main} stroke="#53565f" strokeWidth="12" />
            <polyline points={map.main} stroke="#2c2e37" strokeWidth="9"/>
            <polyline points={map.lane} stroke="#c4ad7a" strokeWidth="3" strokeDasharray="5 4"/>
            <circle cx={map.start[0]} cy={map.start[1]} r="5" fill="#fff"/>
          </g>
          {[...field].sort((a,b)=>Number(a.code===driver)-Number(b.code===driver)).map(({code,xy:[x,y],car})=>{
            const active = code===driver;
            if (car[3]===2 && !active) return null;
            return <g key={code} transform={'translate('+x+','+y+')'}>
              {active && <>
                <circle r="13" stroke="white" strokeWidth="1.5" fill="#14151a"/>
                <rect x="-27" y="-45" width="54" height="25" rx="5" fill="white"/>
                <text y="-27" textAnchor="middle" fontSize="16" fill="#101116" fontWeight="700">{code}</text>
              </>}
              <circle r={active ? 9 : 7} fill={index.drivers[code].color} stroke="#09090b" strokeWidth="2"/>
            </g>;
          })}
        </svg>
        <div className="grid grid-cols-2 gap-1 text-xs tabular-nums md:grid-cols-1" role="group" aria-label="Follow a driver">
          {tower.map(({code,car:[,t,age,state]},rank)=>
            <button key={code} aria-pressed={driver===code} onClick={()=>{setPlaying(false);select(code);}}
              className={'flex items-center gap-2 rounded px-2 py-2 hover:bg-white/10 '+(code===driver?'bg-white/10':'')}>
              <span className="text-zinc-400">{rank+1}</span>
              <span className="h-3 w-1" style={{background:index.drivers[code].color}}/>
              <b>{code}</b><span className="ml-auto text-zinc-400">{state===1?'PIT':state===2?'FIN':age+'L'}</span>
              <b title={compounds[t]} style={{color:colours[t]}}>{t}</b>
            </button>)}
        </div>
      </div>
      <input className="block h-6 w-full cursor-pointer accent-red-500" type="range" min={0} max={duration} step={1} value={Math.floor(tick)}
        aria-label="Simulation time" aria-valuetext={'Lap '+lap+', '+clock(tick*race.tickSeconds)} onChange={e=>seek(+e.target.value)}/>
      <div className="mt-2 flex flex-wrap items-center gap-2">
        <button className="flex min-w-24 items-center justify-center gap-2 rounded-md bg-[#ba2128] px-3 py-2 text-sm font-semibold hover:bg-[#d02b34]"
          onClick={()=>{if(ended) setTick(0); setPlaying(ended || !playing);}}>
          {playing && !ended ? <><Pause size={14}/>Pause</> : <><Play size={14} fill="currentColor"/>{ended?'Replay':'Play'}</>}
        </button>
        <button className={button} onClick={()=>seek(0)} aria-label="Restart from the grid"><RotateCcw size={16}/></button>
        <select aria-label="Playback speed" className={button+' bg-[#191a20]'} value={speed} onChange={e=>setSpeed(+e.target.value)}>
          {[1,8,24,48].map(n=><option key={n} value={n}>{n}×</option>)}
        </select>
        <span className="ml-auto text-xs tabular-nums text-zinc-400">{clock(tick*race.tickSeconds)} / {clock(duration*race.tickSeconds)}</span>
      </div>
    </section>
    <section aria-label="Decision history" className={surface+' p-4 sm:p-5'}>
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2 className="font-semibold">{person.name} · {ended ? 'Finished P'+race.results[driver].position : latest?'Latest call · L'+latest.lap:'Starting plan'}</h2>
        <div className="flex gap-2">
          <button className={button} disabled={!previous && tick===0} onClick={()=>seek(previous?.tick ?? 0)}>{previous?'Previous call':'Grid plan'}</button>
          <button className={button} disabled={!next} onClick={()=>next && seek(next.tick)}>Next call</button>
        </div>
      </div>
      {latest ? <div className="mt-3 space-y-2 text-sm leading-relaxed">
        <p>{latest.because}</p>
        <div className="grid grid-cols-[4rem_auto] gap-y-1">
          <span className="text-zinc-400">Before</span><span className="text-zinc-300 first-letter:uppercase">{latest.before}</span>
          <span className="text-zinc-400">New call</span><strong className="first-letter:uppercase">{latest.after}</strong>
        </div>
        {latest.detail && <p className="text-xs text-zinc-400">{latest.detail} Estimates describe the moment of the call.</p>}
      </div> : <p className="mt-2 text-sm text-zinc-300">Start on {compounds[person.start].toLowerCase()} tyres and change to {tyre.toLowerCase()} on lap {plan}. {calls.length ? 'Jump to the next call to see why the plan changed.' : 'Use Play to follow the original plan.'}</p>}
      {outcome && <p className="mt-3 border-l-2 border-zinc-600 pl-3 text-sm leading-relaxed text-zinc-300">
        <strong className="text-white">Last battle · L{outcome.lap}</strong> {outcome.text}
      </p>}
      {past.length>1 && <details className="mt-4 border-t border-white/10 pt-3 text-sm">
        <summary className="cursor-pointer">Earlier calls ({past.length-1})</summary>
        {past.slice(0,-1).reverse().map(c=><button key={c.id} className="block py-2 text-left text-zinc-300 hover:text-white" onClick={()=>seek(c.tick)}>
          L{c.lap} · {c.after}</button>)}
      </details>}
      <details className="mt-4 border-t border-white/10 pt-3 text-sm">
        <summary className="cursor-pointer">Team radio and race control ({radio.length})</summary>
        <ol className="mt-2 max-h-64 divide-y divide-white/5 overflow-y-auto">
          {radio.map(msg=><li key={msg.id}><button className="block w-full py-2 text-left text-zinc-300 hover:text-white" onClick={()=>seek(msg.tick)}>
            <span className="mr-2 text-xs text-zinc-400">L{msg.lap} · {msg.sender}</span>{msg.text}</button></li>)}
        </ol>
      </details>
    </section>
  </>;
}
