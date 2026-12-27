// API client for the FastAPI backend
export const API_BASE = (process.env.NEXT_PUBLIC_API_BASE_URL || 'http://localhost:8000').replace(/\/$/, '');
export const PUBLIC_MODE = process.env.NEXT_PUBLIC_PREPARED_ONLY === 'true';

export interface ScheduleRace {
  EventName: string;
  EventDate: string;
  EventFormat: string;
  RoundNumber?: number;
  sessions?: string[];
}

export interface TrackData {
  track: { x: number[]; y: number[]; distance: number[] };
  corners: { Number: number; Letter: string; x: number; y: number; label_x: number; label_y: number; distance: number }[];
  bounds: { xMin: number; xMax: number; yMin: number; yMax: number };
}

export interface DriverRow {
  driver: string;
  team: string;
  lapTime: number;
  bestLapStr: string;
  compound: string;
  tyreLife: number;
  S1: string; S2: string; S3: string;
  S1_sec: number; S2_sec: number; S3_sec: number;
  S1_best: boolean; S2_best: boolean; S3_best: boolean;
  position: number;
  gap: string;
  color: string;
  status?: string; // 'Finished' | 'Lapped' | 'Retired'
}

export interface LapHistoryEntry {
  lap: number;
  position: number;
  trel: number;
  lapTime: number;
  lapTimeStr: string;
  compound: string;
  tyreLife: number;
  S1: string;
  S2: string;
  S3: string;
  pitInTrel: number | null;
  pitOutTrel: number | null;
}

export interface TrackStatusEvent {
  trel: number;
  endTrel: number;
  status: string; // 'AllClear' | 'Yellow' | 'SCDeploying' | 'SafetyCar' | 'RedFlag' | 'VSCDeployed' | 'VSCEnding'
  code: string;
}

export interface PracticeStint {
  compound: string;
  startLap: number;
  endLap: number;
  laps: number;
  fresh: boolean;
}

export interface QualLap {
  lap: number;
  lapType: 'out' | 'hot' | 'in' | 'prep' | 'unknown';
  lapTime: number | null;
  lapTimeStr: string;
  lapStartTrel: number | null;
  lapEndTrel: number | null;
  compound: string;
  tyreLife: number;
  S1: string;
  S2: string;
  S3: string;
  isAccurate: boolean;
}

export interface TrafficIncident {
  trel: number;
  driver1: string;
  driver2: string;
  x: number;
  y: number;
  severity: 'green' | 'yellow' | 'red' | 'blue';
  color: string;
  lapType1: string;
  lapType2: string;
  pushDriver: string | null;
  prepDriver: string | null;
  distance: number;
}

export interface PracticeDriverInfo {
  driver: string;
  team: string;
  number: string;
  color: string;
  teamColor: string;
  headshotUrl?: string | null;
  totalLaps: number;
  stints: PracticeStint[];
  currentCompound: string;
  currentTyreLife: number;
  lastLapTime: number | null;
  lastLapStr: string;
  bestLapTime: number | null;
  bestLapStr: string;
  bestLapStartTrel?: number | null;
  bestLapEndTrel?: number | null;
  compoundCounts: Record<string, number>;
  qualLaps?: QualLap[];
}

export interface SessionData {
  leaderboard: DriverRow[];
  telemetry: Record<string, { Distance: number[]; Trel: number[]; Speed?: number[]; X?: number[]; Y?: number[]; Throttle?: number[]; Brake?: number[]; RPM?: number[]; nGear?: number[]; DRS?: number[]; maxTrel?: number }>;
  fastestLapTelemetry?: Record<string, { Distance: number[]; Trel: number[]; Speed?: number[]; X?: number[]; Y?: number[]; Throttle?: number[]; Brake?: number[]; RPM?: number[]; nGear?: number[]; DRS?: number[]; maxTrel?: number }>;
  driverColors: Record<string, { color: string; team: string }>;
  maxDuration: number;
  isRace?: boolean;
  totalLaps?: number;
  lapHistory?: Record<string, LapHistoryEntry[]>;
  trackStatusEvents?: TrackStatusEvent[];
  practiceDriverData?: Record<string, PracticeDriverInfo> | null;
  trafficIncidents?: TrafficIncident[];
}

export interface TimeDeltaData {
  distance: number[];
  delta: number[];
  speed1: number[];
  speed2: number[];
}

export async function fetchSchedule(year: number): Promise<ScheduleRace[]> {
  const res = await fetch(`${API_BASE}/api/schedule/${year}`);
  if (!res.ok) throw new Error(`Schedule fetch failed: ${res.statusText}`);
  const data = await res.json();
  return data.races;
}

export async function fetchTrack(year: number, gp: string, sessionCode: string): Promise<TrackData> {
  const res = await fetch(`${API_BASE}/api/track?year=${year}&gp=${encodeURIComponent(gp)}&session_code=${sessionCode}`);
  if (!res.ok) throw new Error(`Track fetch failed: ${res.statusText}`);
  return res.json();
}

type ReplayManifest = {track:TrackData; session:SessionData; chunks:{id:string}[]};
type ReplayPart = Pick<SessionData,'telemetry'|'fastestLapTelemetry'>;

// Vercel can serve the exact published bytes without waking the API. Some hosts
// transparently decode gzip via Content-Encoding, others serve the stored bytes.
async function replayFile<T>(path:string, fallback:string, parse:(data:unknown)=>T):Promise<T> {
  async function request(url:string,timeout:number) {
    const res=await fetch(url,{signal:AbortSignal.timeout(timeout)});
    if (!res.ok) throw new Error('Replay file unavailable');
    const raw=await res.arrayBuffer();
    const bytes=new Uint8Array(raw);
    const body=bytes[0]===31 && bytes[1]===139
      ? new Response(new Blob([raw]).stream().pipeThrough(new DecompressionStream('gzip')))
      : new Response(raw);
    return parse(await body.json());
  }
  try {return await request(path,15000);}
  catch {return request(fallback,65000);}
}

export async function fetchPreparedReplay(year:number, round:number) {
  const base = '/replays/'+year+'-'+round+'-';
  const server = API_BASE+'/api/replay/'+year+'/'+round;
  const manifest = await replayFile(base+'manifest.json',server+'/manifest', raw=>{
    const item=raw as ReplayManifest;
    if (!item.track?.track?.x?.length || !item.session?.leaderboard?.length ||
        !Array.isArray(item.chunks) || !item.chunks.length || item.chunks.length>64 ||
        item.chunks.some(c=>!/^\w{1,64}$/.test(c.id))) throw new Error('Invalid replay manifest');
    return item;
  });
  const data=manifest.session;
  data.telemetry={};
  data.fastestLapTelemetry={};
  for(let start=0; start<manifest.chunks.length; start+=3) {
    const chunks=await Promise.all(manifest.chunks.slice(start,start+3).map(({id})=>
      replayFile(base+id+'.json.gz',server+'/chunks/'+id,raw=>{
        const chunk=raw as ReplayPart;
        if (!chunk.telemetry || !chunk.fastestLapTelemetry) throw new Error('Incomplete replay chunk');
        return chunk;
      })
    ));
    for(const chunk of chunks) {
      Object.assign(data.telemetry,chunk.telemetry);
      Object.assign(data.fastestLapTelemetry,chunk.fastestLapTelemetry);
    }
  }
  return {track:manifest.track,session:data};
}

export async function fetchSession(year: number, gp: string, sessionCode: string, qualSession?: string): Promise<SessionData> {
  if (PUBLIC_MODE) {
    const races = await fetchSchedule(year);
    const race = races.find(r => r.EventName === gp);
    if (!race?.RoundNumber || sessionCode !== 'R') throw new Error('This public pilot offers the prepared race replays in the catalog.');
    return (await fetchPreparedReplay(year, race.RoundNumber)).session;
  }
  let url = `${API_BASE}/api/session?year=${year}&gp=${encodeURIComponent(gp)}&session_code=${sessionCode}`;
  if (qualSession) url += `&qual_session=${qualSession}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}

export async function fetchTimeDelta(year: number, gp: string, sessionCode: string, qualSession: string | undefined, d1: string, d2: string): Promise<TimeDeltaData> {
  let url = `${API_BASE}/api/time-delta?year=${year}&gp=${encodeURIComponent(gp)}&session_code=${sessionCode}&driver1=${d1}&driver2=${d2}`;
  if (qualSession) url += `&qual_session=${qualSession}`;
  const res = await fetch(url);
  if (!res.ok) throw new Error(await res.text());
  return res.json();
}
