// A simulation has its own clock, grid and tyre assumptions. Never pass its data to recorded Replay.
export const PIT_BASE = '/pit-wall/v1';
export const CASES = { mixed: 'Changing shower', shower: 'Heavy shower', heat: 'Hot track', vsc: 'Virtual safety car', standard: 'Dry race' };
export const SEEDS = [42, 7, 1] as const;
export type Case = keyof typeof CASES;
export type Seed = typeof SEEDS[number];
export type Tyre = 'S' | 'M' | 'H' | 'I' | 'W';
export const compounds = { S: 'Soft', M: 'Medium', H: 'Hard', I: 'Intermediate', W: 'Wet', '?': 'Unknown' };
export const colours = { S: '#f45a62', M: '#f6d14e', H: '#e2e5ed', I: '#50c291', W: '#589fff', '?': '#787982' };
type Driver = { name: string; start: Tyre; team: string; color: string };
type Profile = {name: string; event: string; layout: number; turns: number; outline: string; pit: number; vsc: number; stops: number};
export type Result = [position: number, stops: [number, Tyre][]];
type Score = {laps: number; forecast: number; last: number; rolling3: number};
type CycleScore = {pairs: number; stops: number; correct: number; persistence: number; baseline: number; forecast_mae: number; last_mae: number};
export interface PitIndex {
  version: 1;
  circuits: Record<string, Profile>;
  drivers: Record<string, Driver>;
  runs: Record<string, Record<Seed, Record<Case, Record<string, Result>>>>;
  validation: {
    confirmation: {all: Score; events: Record<string, Score>};
    rejoin_validation: {all: CycleScore; near: CycleScore};
    team_trials: {pairs: number; faster: number; slower: number; mean_saved: number};
  };
}

type History = {best: number; median: number; timed: number; through: number; sets: [number, Tyre | '?'][]};
type Meeting = {date: string; session: number; location: string; drivers: Record<string, History>};
export type Seasons = Record<string, Partial<Record<'2025' | '2026', Meeting>>>;

const locations: Record<string, string> = {
  miami: 'miami', 'miami gardens': 'miami', 'yas island': 'yas', 'yas marina': 'yas', 'abu dhabi': 'yas',
  'monte carlo': 'monaco', 'marina bay': 'singapore', 'mexico city': 'mexico', 'las vegas': 'vegas',
  'sao paulo': 'interlagos', 'kuala lumpur': 'sepang', 'spa-francorchamps': 'spa', 'albert park': 'melbourne',
  'red bull ring': 'spielberg', 'hungaroring': 'budapest', bahrain: 'sakhir', montmelo: 'barcelona',
};
const venues = 'sakhir jeddah melbourne suzuka shanghai miami imola monaco montreal barcelona spielberg silverstone budapest spa zandvoort monza baku singapore austin mexico interlagos vegas lusail yas madrid sepang'.split(' ');
export function circuitFor(location: string): string | undefined {
  const key = location.normalize('NFD').replace(/[\u0300-\u036f]/g, '').trim().toLowerCase();
  return Object.hasOwn(locations, key) ? locations[key] : venues.includes(key) ? key : undefined;
}

type EventBase = {id: number; tick: number; lap: number; team: string | null};
export type Decision = EventBase & {type: 'decision'; driver: string; before: string; after: string; because: string; detail: string; cause: string};
export type Radio = EventBase & {type: 'radio'; driver: string | null; text: string; sender: string; to: string; kind: string};
type Point = [number, number];
type Sample = [progress: number, tyre: Tyre, age: number, state: 0 | 1 | 2];
type Frame = [tick: number, lap: number, flag: string, wetness: number, cars: Sample[]];
export interface Recording {
  version: 1; circuit: string; case: Case; seed: Seed; tickSeconds: number; laps: number;
  drivers: string[]; grid: Record<string, [number,string]>;
  track: {line: Point[]; pit: Point[]; entry: number; span: number};
  frames: Frame[]; events: (Decision | Radio)[];
  results: Record<string, {position: number; time: number; fitted: [number, string][]}>;
}

const obj = (x: unknown): x is Record<string, unknown> => !!x && typeof x === 'object' && !Array.isArray(x);
const nums = (...values: unknown[]) => values.every(Number.isFinite);
const tyre = (t: string) => /^[SMHIW]$/.test(t);
function validStops(stops: Result[1]) {
  return Array.isArray(stops) && stops.length > 0 && stops.every((s,i) => Array.isArray(s) &&
    Number.isInteger(s[0]) && s[0] > (i ? stops[i-1][0] : 0) && s[0] < 20 && tyre(s[1]));
}

export function validIndex(value: unknown): value is PitIndex {
  try {
    const d = value as PitIndex;
    const codes = Object.keys(d.drivers);
    return d.version === 1 && codes.length === 8 && codes.includes('RUS') && codes.every(code =>
      /^[A-Z]{3}$/.test(code) && typeof d.drivers[code].name === 'string' && tyre(d.drivers[code].start)) &&
      Object.keys(d.circuits).length > 0 && Object.entries(d.circuits).every(([key,c]) =>
        /^[a-z]+$/.test(key) && typeof c.name === 'string' && typeof c.outline === 'string' && typeof c.event === 'string' &&
        nums(c.pit,c.vsc,c.stops,c.layout) && SEEDS.every(seed => (Object.keys(CASES) as Case[]).every(test =>
          codes.every(code => {
            const [n, stops] = d.runs[key][seed][test][code];
            return Number.isInteger(n) && n > 0 && n <= 8 && validStops(stops);
          })))) && nums(d.validation.confirmation.all.forecast,d.validation.team_trials.mean_saved,
          d.validation.rejoin_validation.near.correct,d.validation.rejoin_validation.all.forecast_mae);
  } catch { return false; }
}

export function validSeasons(value: unknown): value is Seasons {
  try {
    return obj(value) && Object.values(value as Seasons).length > 0 &&
      Object.values(value as Seasons).every(rows => Object.entries(rows).every(([year, event]) =>
        ['2025','2026'].includes(year) && event.date.startsWith(year + '-') && Number.isInteger(event.session)
        && Object.values(event.drivers).every(d => nums(d.best,d.median,d.timed,d.through) && d.sets.every(([n,t]) => n > 0 && (t === '?' || tyre(t))))));
  } catch { return false; }
}

export function validRecording(value: unknown, key: string, seed: Seed, scenario: Case): value is Recording {
  try {
    const r = value as Recording;
    const points = (x: Point[]) => x.length > 1 && x.every(p => p.length === 2 && nums(...p));
    return r.version === 1 && r.circuit === key && r.seed === seed && r.case === scenario && r.laps === 20 &&
      r.tickSeconds === 0.2 && r.drivers.length === 8 && new Set(r.drivers).size === 8 &&
      r.drivers.every(code => Number.isInteger(r.results[code].position) && Array.isArray(r.grid[code])) &&
      points(r.track.line) && points(r.track.pit) && nums(r.track.span,r.track.entry) && r.track.span > 0 &&
      r.frames.length > 1 && r.frames[0][0] === 0 && r.frames.at(-1)![1] === 20 &&
      r.frames.at(-1)![4].every(c => c[3] === 2) &&
      r.frames.every(([tick,lap,flag,water,cars],i) => nums(tick,lap,water) && typeof flag === 'string' &&
        (!i || (tick > r.frames[i-1][0] && tick-r.frames[i-1][0] <= 10)) && cars.length === 8 &&
        cars.every(([p,t,a,s]) => nums(p,a) && tyre(t) && [0,1,2].includes(s))) &&
      r.events.every((event,i) => event.id === i+1 && nums(event.tick,event.lap) && event.tick >= 0 &&
        event.tick <= r.frames.at(-1)![0] && (!i || event.tick >= r.events[i-1].tick) &&
        (event.type === 'radio' ? typeof event.text === 'string' : event.type === 'decision' &&
          r.drivers.includes(event.driver) && [event.before,event.after,event.because,event.detail].every(s=>typeof s === 'string')));
  } catch { return false; }
}

export async function readRecording(key: string, seed: Seed, scenario: Case, signal: AbortSignal) {
  const res = await fetch(PIT_BASE + '/runs/' + key + '-' + seed + '-' + scenario + '.json.gz', {signal});
  if (!res.ok) throw Error('Missing recording');
  const raw = await res.arrayBuffer();
  // Some hosts decode gzip automatically, others send the stored bytes.
  const data = new Uint8Array(raw);
  const body = data[0] === 31 && data[1] === 139
    ? new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip'))) : new Response(raw);
  const decoded: unknown = await body.json();
  if (!validRecording(decoded,key,seed,scenario)) throw Error('Invalid recording');
  return decoded;
}

function currentIndex(r: Recording, tick: number) {
  let lo = 0, hi = r.frames.length;
  while (lo + 1 < hi) {
    const middle = Math.floor((lo + hi)/2);
    if (r.frames[middle][0] <= tick) lo = middle;
    else hi = middle;
  }
  return lo;
}
export const frameAt = (r: Recording, tick: number) => r.frames[currentIndex(r,tick)];
export const eventsAt = (r: Recording, tick: number) => r.events.filter(event => event.tick <= tick);

export function positionAt(r: Recording, tick: number, car: number): Point {
  const i = currentIndex(r,tick);
  const a = r.frames[i], b = r.frames[i+1] ?? a;
  const from = a[4][car], to = b[4][car];
  const frac = Math.max(0, Math.min(1, (tick - a[0]) / Math.max(1,b[0]-a[0])));
  const distance = (from[0] + (to[0]-from[0])*frac)/10000;
  const pit = from[3] === 1;
  const path = pit ? r.track.pit : r.track.line;
  const progress = pit ? Math.min(1,(distance - r.track.entry + 1) % 1 / r.track.span) : (distance + 1) % 1;
  const step = progress * (path.length - 1), index = Math.floor(step);
  const p = path[index], q = path[index+1] ?? p;
  return [p[0]+(q[0]-p[0])*(step-index), p[1]+(q[1]-p[1])*(step-index)];
}
