import type { Case, PitIndex, Result, Seed, Tyre } from './pitWall';

export type Context = { track:string; driver:string; scenario:Case; seed:Seed };
type Stop = Result[1][number];
type Conditions = {
  temp:number; rain:number; delay:number; caution:number; flag:'Green'|'SC'|'VSC';
  service:number; wear:number;
};
export type Trial = Conditions & { stops:Stop[] };
export type Model = {
  grid:Record<string,{slot:number;pace:number;wear:number}>;
  tracks:Record<string,{base:number;fuel:number;passing:number;traffic:number;length:number;sc:number;wear:Record<Tyre,number>}>;
  tyres:Record<Tyre,{offset:number;life:number;warmup:number}>;
  rain:Record<string,number[]>;
  finishes:Record<string,Record<string,number>>;
};

export function initialTrial(index:PitIndex, ctx:Context):Trial {
  const {track,driver,scenario,seed} = ctx;
  return {
    stops:index.runs[track][seed][scenario][driver][1].map(([n,t])=>[n,t]),
    temp:scenario==='heat'?52:32, rain:100, delay:0, caution:4, flag:scenario==='vsc'?'VSC':'Green',
    service:0, wear:100
  };
}

// Links are untrusted input. Reconstruct only known fields and cap the search space.
export const encodeTrial = (trial:Trial) => JSON.stringify(trial);
export function decodeTrial(raw:string|null):Trial|null {
  if (!raw || raw.length>400) return null;
  try {
    const {stops,temp,rain,delay,caution,flag,service,wear} = JSON.parse(raw);
    const bounded = (n:number,min:number,max:number) => Number.isInteger(n) && n>=min && n<=max;
    if (!Array.isArray(stops) || !bounded(stops.length,1,3) ||
      !stops.every((s,i)=>Array.isArray(s) && s.length===2 && bounded(s[0],i?stops[i-1][0]+1:1,19) &&
        typeof s[1]==='string' && /^[SMHIW]$/.test(s[1])) ||
      !bounded(temp,15,55) || !bounded(rain,0,150) || !bounded(delay,-3,6) || !bounded(caution,1,19) ||
      !['Green','SC','VSC'].includes(flag) || !bounded(service,0,8) || !bounded(wear,70,150)) return null;
    return {stops,temp,rain,delay,caution,flag,service,wear};
  } catch {return null;}
}

// Mirror sim/model.py. Inputs are in seconds, tyre age includes the lap being driven.
export function lapSeconds(model:Model,key:string,t:Tyre,age:number,lap:number,temp:number,water:number,wear:number) {
  const track=model.tracks[key], tyre=model.tyres[t];
  const heat=(temp-32)/20;
  const sensitivity={S:0.36,M:0.23,H:0.12,I:0.08,W:0.08}[t];
  const used=age*wear*(1+heat*sensitivity);
  const warm=age===1 && lap>1 ? tyre.warmup*Math.max(0.35,1-heat*0.65) : 0;
  const weather=t==='I' ? 1.45+5*Math.abs(water-0.35) : t==='W' ? 3-water : 12*water;
  return track.base+track.fuel*lap+tyre.offset+track.wear[t]*used+Math.max(0,used-tyre.life)+warm+weather;
}

type Point = {times:Record<string,number>;lap:number;order:string[];rank:number;time:number;tyre:Tyre;pit:number;queue:number;water:number;flag:Trial['flag']};

// Two matched rolls of the same grid. Rivals retain the calls made by the Python agents.
// Crossing order and time lost to traffic are recalculated at every lap boundary.
function run(model:Model,index:PitIndex,ctx:Context,trial:Trial,stops:Stop[]) {
  const {driver,track,scenario,seed}=ctx;
  const course=model.tracks[track], profile=index.circuits[track];
  const field=index.runs[track][seed][scenario];
  const weather=model.rain[[track,seed,scenario].join('-')];
  const cars=Object.keys(field).map(code=>{
    const setup=model.grid[code];
    return {code,setup,team:index.drivers[code].team,tyre:index.drivers[code].start,age:0,
      stops:code===driver ? stops : field[code][1],time:(setup.slot-1)*8/course.length*course.base};
  }).sort((a,b)=>a.time-b.time);
  const history:Point[]=[];
  for(let lap=1;lap<=20;lap++) {
    const water=Math.min(1,(weather?.[lap-1-trial.delay]??0)*trial.rain/10000);
    const flag=lap>=trial.caution && lap<trial.caution+2 ? trial.flag : 'Green';
    const pitLoss=flag==='SC'?course.sc:flag==='VSC'?profile.vsc:profile.pit;
    const fieldTimes=cars.map(car=>{
      const wear=car.setup.wear*(car.code===driver ? trial.wear/100 : 1);
      const speed=lapSeconds(model,track,car.tyre,++car.age,lap,trial.temp,water,wear)+car.setup.pace;
      const stop=car.stops.find(([n])=>n===lap);
      const extra=car.code===driver ? trial.service : 0;
      return {car,stop,arrival:car.time+speed,pit:stop?pitLoss+extra:0,queue:0,service:2.5+extra};
    });
    // Hold order through a caution. Under green a small pace edge can be lost in dirty air.
    for(let i=1;i<fieldTimes.length;i++) {
      const ahead=fieldTimes[i-1], current=fieldTimes[i];
      if(flag!=='Green') {
        current.arrival=Math.max(current.arrival,ahead.arrival+0.08);
      } else if(current.arrival>=ahead.arrival-course.passing && current.arrival<ahead.arrival+1) {
        current.arrival=Math.max(current.arrival+course.traffic,ahead.arrival+0.08);
      }
    }
    const boxes=new Map<string,number>();
    for(const row of fieldTimes.sort((a,b)=>a.arrival-b.arrival)) {
      if(row.stop) {
        row.queue=Math.max(0,(boxes.get(row.car.team)??0)-row.arrival);
        boxes.set(row.car.team,row.arrival+row.queue+row.service);
      }
      row.car.time=row.arrival+row.pit+row.queue;
    }
    cars.sort((a,b)=>a.time-b.time);
    const focus=fieldTimes.find(row=>row.car.code===driver)!;
    const order=cars.map(car=>car.code);
    history.push({times:Object.fromEntries(cars.map(c=>[c.code,c.time])),lap,order,rank:order.indexOf(driver)+1,time:focus.car.time,tyre:focus.car.tyre,
      pit:focus.pit,queue:focus.queue,water,flag});
    for(const {car,stop} of fieldTimes) if(stop) {car.tyre=stop[1];car.age=0;}
  }
  return history;
}

export function compare(model:Model,index:PitIndex,ctx:Context,trial:Trial) {
  const initial=initialTrial(index,ctx);
  const baseline=run(model,index,ctx,initial,initial.stops)[19].times;
  const recorded=model.finishes[[ctx.track,ctx.seed,ctx.scenario].join('-')];
  const field=index.runs[ctx.track][ctx.seed][ctx.scenario];
  // Anchor the finish to the published race. Only the lap model's change in
  // elapsed time is applied. This preserves the original order on reset.
  function estimate(stops:Stop[]) {
    const laps=run(model,index,ctx,trial,stops);
    const last=laps[19];
    const finish=(code:string)=>recorded[code]+(last.times[code]-baseline[code]);
    last.order.sort((a,b)=>finish(a)-finish(b) || field[a][0]-field[b][0]);
    last.rank=last.order.indexOf(ctx.driver)+1;
    return laps;
  }
  const reference=estimate(initial.stops);
  const plan=estimate(trial.stops);
  const gain=reference[19].time-plan[19].time;
  const choices=Array.from({length:(trial.stops[1]?.[0]??20)-1},(_,i)=>{
    const stops=trial.stops.slice();
    stops[0]=[i+1,stops[0][1]];
    const last=estimate(stops)[19];
    return {lap:i+1,gain:reference[19].time-last.time,rank:last.rank};
  });
  const best=choices.reduce((a,b)=>b.gain>a.gain ? b : a);
  return {plan,reference,gain,choices,best};
}
