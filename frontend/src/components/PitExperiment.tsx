'use client';

import { useEffect, useMemo, useState } from 'react';
import { ArrowLeft, ChevronDown, RotateCcw, Share2, X } from 'lucide-react';
import { compare, decodeTrial, encodeTrial, initialTrial, type Trial, type Context } from '@/lib/experiment';
import { colours, compounds, type Tyre, type PitIndex } from '@/lib/pitWall';
import model from '@/lib/browserModel.json';

const panel='min-w-0 rounded-lg border border-white/10 bg-[#14151a] p-4 sm:p-5';
const select='min-w-0 rounded-md border border-white/15 bg-[#1c1d23] px-2 py-2 text-sm text-zinc-100';
const action='rounded-md border border-white/15 px-3 py-2 text-sm font-medium hover:bg-white/5';
const coloursFor = (gain:number)=>Math.abs(gain)<.005?'text-zinc-300':gain>0?'text-emerald-300':'text-red-300';
const describe = (gain:number)=> Math.abs(gain)<.005?'Level':Math.abs(gain).toFixed(2)+' s '+(gain>0?'faster':'slower');
const tyres:Tyre[]=['S','M','H','I','W'];
type Props = {index:PitIndex;ctx:Context;close:()=>void;shared:string|null};

function Slider({name,value,min,max,unit,onChange}:{
  name:string;value:number;min:number;max:number;unit:string;onChange:(n:number)=>void
}) {
  return <label className="block text-xs text-zinc-300">
    <span className="flex justify-between gap-1">{name}<b className="text-white">{value}{unit}</b></span>
    <input className="my-3 w-full" aria-label={name} type="range" min={min} max={max} value={value} onChange={e=>onChange(+e.target.value)}/>
  </label>;
}

function GapChart({result}: {result:ReturnType<typeof compare>}) {
  const [selected,setSelected]=useState(20);
  const gaps=result.plan.map((row,i)=>result.reference[i].time-row.time);
  const point=result.plan[selected-1];
  const scale=Math.max(1,...gaps.map(Math.abs));
  const y=(gap:number)=>75-57*gap/scale;
  const x=(lap:number)=>lap*25+40;
  const trace='M40 75 '+gaps.map((g,i)=>'L'+x(i+1)+' '+y(g)).join(' ');
  return <div className="mt-5 border-t border-white/10 pt-4">
    <div className="flex flex-wrap justify-between gap-1 text-sm"><h4 className="font-semibold">Time gained by lap</h4>
      <span className={coloursFor(gaps[selected-1])}>L{selected} · {describe(gaps[selected-1])}</span></div>
    <svg role="img" aria-label="Cumulative time gained against the team plan. Above zero is faster." viewBox="0 0 560 166" className="mt-2 w-full">
      {result.plan.map(p=><g key={p.lap}>
        {p.water>0 && <rect x={x(p.lap)-12.5} y="9" width="25" height="131" fill="#60a5fa" opacity={.06+.18*p.water}/>}
        {p.flag!=='Green' && <rect x={x(p.lap)-12.5} y="9" width="25" height="131" fill="#facc15" opacity=".17"/>}
        {p.lap%5===0 && <text x={x(p.lap)} y="159" fill="#a1a1aa" fontSize="13" textAnchor="middle">{p.lap}</text>}
      </g>)}
      {[-scale,0,scale].map(g=><g key={g}>
        <text x="34" y={y(g)+4} textAnchor="end" fill="#a1a1aa" fontSize="12">{g>0?'+':''}{g.toFixed(0)}</text>
        <line x1="40" x2="552" y1={y(g)} y2={y(g)} stroke={g===0?'#777984':'#383940'} strokeDasharray={g?'3 4':undefined}/>
      </g>)}
      <path d={trace} stroke="#f1f2f5" strokeWidth="2.8" fill="none" strokeLinejoin="round"/>
      {result.plan.map((p,i)=>p.pit>0 && <circle key={i} cx={x(i+1)} cy={y(gaps[i])} r="5.5" fill={colours[result.plan[i+1].tyre]} stroke="#15151b" strokeWidth="2"/>)}
      <line x1={x(selected)} x2={x(selected)} y1="8" y2="140" stroke="#fff" strokeDasharray="3 4" opacity=".7"/>
      <circle cx={x(selected)} cy={y(gaps[selected-1])} r="7" stroke="white" fill="#be1f2b" strokeWidth="2"/>
      {result.plan.map(p=><rect key={p.lap} x={x(p.lap)-12.5} y="0" width="25" height="150" fill="transparent" className="cursor-pointer" onClick={()=>setSelected(p.lap)}/>)}
    </svg>
    <input type="range" min="1" max="20" value={selected} onChange={e=>setSelected(+e.target.value)} aria-label="Inspect lap" className="my-3 w-full cursor-pointer"/>
    <div className="flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-zinc-300">
      <b className="text-white">Lap {selected} · P{point.rank}</b><span style={{color:colours[point.tyre]}}>{compounds[point.tyre]}</span>
      <span>{point.flag==='Green'?'Green flag':point.flag} · {Math.round(point.water*100)}% wet</span>
      {point.pit>0 && <span>Pit loss {(point.pit+point.queue).toFixed(2)} s</span>}
    </div>
    <div className="mt-3 flex flex-wrap gap-x-2 gap-y-1 text-xs text-zinc-400">{point.order.map((code,i)=>
      <span key={code} className={i+1===point.rank?'font-bold text-white':''}>{i+1} {code}</span>)}</div>
    <p className="mt-3 text-xs leading-relaxed text-zinc-400">Move the slider to inspect each lap. Dots mark stops. Blue shows rain and yellow marks a caution.</p>
  </div>;
}

export default function PitExperiment({index,ctx,close,shared}:Props) {
  const {track,driver,scenario,seed}=ctx;
  const original=initialTrial(index,ctx);
  const [trial,setTrial]=useState(()=>{
    const linked=decodeTrial(shared);
    if(linked || shared) return linked??original;
    // Show a concrete one-lap undercut on entry. Reset restores exact parity.
    const example=initialTrial(index,ctx);
    example.stops[0][0]=Math.max(1,example.stops[0][0]-1);
    return example;
  });
  const urlHash='#pit-wall?'+new URLSearchParams({track,driver,scenario,seed:String(seed),plan:encodeTrial(trial)});
  useEffect(()=>{
    window.history.replaceState(window.history.state,'',urlHash);
  },[urlHash]);
  const [share,setShare]=useState('');
  const result=useMemo(()=>compare(model,index,ctx,trial),[index,ctx,trial]);
  const {gain,plan,best,reference}=result;
  const {stops}=trial;
  const rain=scenario==='mixed'||scenario==='shower';
  const shift=stops[0][0]-original.stops[0][0];
  const queue=plan.reduce((total,p)=>total+p.queue,0);
  const runner=index.drivers[driver];
  function edit(changes:Partial<Trial>) {setShare('');setTrial(t=>({...t,...changes}));}
  function update(i:number,lap:number,t:Tyre) {
    const next=stops.slice();
    next[i]=[lap,t];
    edit({stops:next});
  }
  async function copy() {
    const link=window.location.origin+window.location.pathname+urlHash;
    try { await navigator.clipboard.writeText(link);setShare('Copied'); }
    catch {setShare(link);}
  }
  const boundaries=[0,...stops.map(([lap])=>lap),20];
  const longest=boundaries.slice(1).map((end,i)=>({start:boundaries[i],length:end-boundaries[i]}))
    .reduce((a,b)=>a.length>=b.length?a:b);
  const nextOpen=longest.start+Math.floor(longest.length/2);
  const repeatedHard=stops.filter(([,t])=>t==='H').length>1;
  return <section aria-label="Try a pit call" className="space-y-3">
    <div className="flex flex-wrap items-center justify-between gap-2">
      <button onClick={close} className="flex items-center gap-2 py-2 text-sm text-zinc-300 hover:text-white"><ArrowLeft size={15}/> Back to comparison</button>
      <div className="flex gap-2">
        <button onClick={()=>edit(original)} className={action+' flex items-center gap-2'}><RotateCcw size={14}/>Match team</button>
        <button onClick={copy} className={action+' flex items-center gap-2'}><Share2 size={14}/>{share==='Copied'?'Copied':'Copy setup link'}</button>
      </div>
    </div>
    {share.startsWith('http') && <input aria-label="Setup link" onFocus={e=>e.target.select()} value={share} readOnly className={select+' w-full'}/>}
    <div className="grid items-start gap-4 lg:grid-cols-[.85fr_1.15fr]">
      <div className={panel}>
        <div className="flex items-center justify-between gap-2">
          <h2 className="text-lg font-semibold">{runner.name} · Your stops</h2>
          <span className="text-xs" style={{color:colours[runner.start]}}>Start on {compounds[runner.start]}</span>
        </div>
        <p className="my-3 text-sm leading-relaxed text-zinc-400">Pick a pit lap and the tyre for the next stint. Match team resets the stops and conditions.</p>
        <div className="space-y-2">
          {stops.map(([lap,t],i)=>{
            const low=(stops[i-1]?.[0]??0)+1, high=(stops[i+1]?.[0]??20)-1;
            return <div key={i} className="grid grid-cols-[5.5rem_minmax(0,1fr)_2rem] items-center gap-2">
              <select className={select} aria-label={'Stop '+(i+1)+' lap'} value={lap} onChange={e=>update(i,+e.target.value,t)}>
                {Array.from({length:high-low+1},(_,j)=><option key={j} value={j+low}>Lap {j+low}</option>)}
              </select>
              <select className={select} style={{borderLeft:'3px solid '+colours[t]}} aria-label={'Stop '+(i+1)+' tyre'} value={t} onChange={e=>update(i,lap,e.target.value as Tyre)}>
                {tyres.map(a=><option key={a} value={a}>{compounds[a]}</option>)}
              </select>
              {stops.length>1 && <button aria-label={'Remove stop '+(i+1)} className="grid h-9 place-items-center rounded text-zinc-400 hover:bg-white/10" onClick={()=>edit({stops:stops.filter((_,j)=>i!==j)})}><X size={16}/></button>}
            </div>;
          })}
        </div>
        {stops.length<3 && <button className="mt-3 py-1 text-sm font-medium hover:underline" onClick={()=>edit({stops:[...stops,[nextOpen,'M'] as [number,Tyre]].sort((a,b)=>a[0]-b[0])})}>+ Add stop</button>}
        {repeatedHard && <p className="mt-2 text-xs text-amber-200">This plan needs an extra hard set beyond the team’s usual stock.</p>}
        <div className="my-4 border-y border-white/10 py-4">
          <h3 className="text-xs font-medium text-zinc-400">Team plan · {runner.team}</h3>
          <p className="mt-1 text-sm">{original.stops.map(([n,t])=>'L'+n+' '+compounds[t]).join(' → ')}</p>
        </div>
        <details className="group">
          <summary className="flex items-center justify-between text-sm font-semibold">Conditions and pit crew<ChevronDown size={16} className="group-open:rotate-180"/></summary>
          <div className="mt-4 grid gap-3">
            <Slider name="Track temperature" value={trial.temp} min={15} max={55} unit="°C" onChange={temp=>edit({temp})}/>
            {rain && <>
              <Slider name="Rain intensity" value={trial.rain} min={0} max={150} unit="%" onChange={rain=>edit({rain})}/>
              <Slider name="Shower shift" value={trial.delay} min={-3} max={6} unit=" laps" onChange={delay=>edit({delay})}/>
            </>}
            <Slider name={driver+' tyre wear'} value={trial.wear} min={70} max={150} unit="%" onChange={wear=>edit({wear})}/>
            <Slider name="Extra service per stop" value={trial.service} min={0} max={8} unit=" s" onChange={service=>edit({service})}/>
            <select className={select} aria-label="Caution" value={trial.flag} onChange={e=>edit({flag:e.target.value as Trial['flag']})}>
              <option value="Green">Green flag</option><option value="VSC">Virtual safety car · 2 laps</option><option value="SC">Safety car · 2 laps</option>
            </select>
            {trial.flag!=='Green' && <Slider name="Caution starts on lap" min={1} max={19} value={trial.caution} unit="" onChange={caution=>edit({caution})}/>}
          </div>
        </details>
        <p className="mt-2 text-xs leading-relaxed text-zinc-400">{trial.temp}°C · {trial.flag==='Green'?'Green flag':trial.flag+' from L'+trial.caution} · {trial.wear}% wear · +{trial.service} s per stop{rain && ' · '+trial.rain+'% rain intensity · shift '+trial.delay+' laps'}</p>
      </div>
      <div className={panel}>
        <div className="flex flex-wrap justify-between gap-2" aria-live="polite">
          <div><p className="mb-1 text-xs font-medium text-zinc-400">Your time vs team plan</p>
            <h2 className={'text-2xl font-semibold tracking-tight '+coloursFor(gain)}>{describe(gain)}</h2></div>
          <div><p className="mb-1 text-xs text-zinc-400">Estimated finish</p>
            <strong className="text-xl">P{reference[19].rank} → P{plan[19].rank}</strong></div>
        </div>
        <div className="mt-4 flex flex-wrap items-center justify-between gap-3 rounded-md border border-white/10 bg-white/[.025] px-3 py-3">
          <div className="text-sm">Quickest first stop <b>· Lap {best.lap}</b>
            <p className="mt-1 text-xs text-zinc-400">{best.gain-gain<.005?'Already quickest for these tyres and later stops.':(best.gain-gain).toFixed(2)+' s available with the same tyres and later stops.'}</p>
          </div>
          {stops[0][0]!==best.lap && <button className="rounded-md bg-[#ba2128] px-3 py-2 text-sm font-semibold hover:bg-[#d02b34]" onClick={()=>update(0,best.lap,stops[0][1])}>Try lap {best.lap}</button>}
        </div>
        {shift!==0 && <p className="mt-3 text-xs text-zinc-300">Your first stop is {Math.abs(shift)} {Math.abs(shift)===1?'lap':'laps'} {shift<0?'earlier':'later'} than the team’s.</p>}
        {queue>.005 && <p className="mt-3 text-xs text-amber-200">Waiting for the other {runner.team} car costs {queue.toFixed(2)} s in the pits.</p>}
        <GapChart result={result}/>
      </div>
    </div>
    <p className="text-xs leading-relaxed text-zinc-400">Both plans face the same conditions. Rivals keep their stops. Lap positions use a simplified traffic model. At the finish we add each car’s estimated time change to its original simulation time.</p>
  </section>;
}
