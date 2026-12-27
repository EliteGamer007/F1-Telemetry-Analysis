import { readFileSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import test from 'node:test';
import assert from 'node:assert/strict';
import * as timing from '../src/lib/replay-timing.ts';
import * as strategy from '../src/lib/strategySandbox.ts';
import * as weekends from '../src/lib/weekendTiming.ts';

const lap = (seconds, metres) => ({ Distance: [0, metres/2, metres], Speed: [250, 170, 251], Trel: [0, seconds/2, seconds] });
const session = {
  leaderboard: [{ driver: 'ANT', lapTime: 91.968 }, { driver: 'NOR', lapTime: 91.869 }],
  telemetry: { ANT: lap(5599, 303638), NOR: lap(5601, 303638) },
  fastestLapTelemetry: { ANT: lap(91.912, 5314), NOR: lap(91.85, 5320) }
};

test('fastest laps use a single circuit, finish at the classified gap and swap sign', () => {
  assert.ok(timing.compareFastestLaps);
  const a = timing.compareFastestLaps(session, 'ANT', 'NOR');
  const b = timing.compareFastestLaps(session, 'NOR', 'ANT');
  assert.equal(a.maxDist, 5314);
  assert.equal(a.delta[0], 0);
  assert.equal(a.delta.at(-1).toFixed(3), '0.099');
  assert.equal(b.delta.at(-1).toFixed(3), '-0.099');
  assert.equal(timing.deltaLeader(a.delta.at(-1), 'ANT', 'NOR'), 'NOR');
  assert.equal(timing.deltaLeader(b.delta.at(-1), 'NOR', 'ANT'), 'NOR');
  assert.equal(timing.deltaLeader(0.0001, 'ANT', 'NOR'), null);
});

test('missing or corrupted fastest laps never silently fall back to race traces', () => {
  assert.ok(timing.compareFastestLaps);
  for (const ANT of [undefined, lap(1,0), {...lap(92,5314),Speed:[]}, lap(5600,303638)]) {
    assert.equal(timing.compareFastestLaps({...session, fastestLapTelemetry:{...session.fastestLapTelemetry, ANT}}, 'ANT','NOR'), null);
  }
  assert.equal(timing.compareFastestLaps({...session,fastestLapTelemetry:undefined}, 'ANT','NOR'), null);
});

test('saved report defaults take priority over alternative circuit estimates', () => {
  assert.ok(strategy.planAssumptions);
  assert.deepEqual(strategy.planAssumptions(28,28.2,false), {pitLoss:28,practice:false});
  assert.deepEqual(strategy.planAssumptions(28,28.2,true), {pitLoss:28.2,practice:true});
});

test('navigation keeps a selected pair, swaps a promoted driver and respects no comparison', () => {
  assert.ok(weekends.selectFocus);
  assert.deepEqual(weekends.selectFocus({primary:'NOR',comparison:'SAI'},'NOR'),{primary:'NOR',comparison:'SAI'});
  assert.deepEqual(weekends.selectFocus({primary:'NOR',comparison:'SAI'},'SAI'),{primary:'SAI',comparison:'NOR'});
  assert.deepEqual(weekends.selectFocus({primary:'NOR',comparison:''},'VER'),{primary:'VER',comparison:''});
});

test('a missing Imola replay cannot resolve to Miami just because it is the first option',()=>{
  const list=[{year:2026,round:4,event:'Miami'}];
  assert.ok(weekends.findReplay);
  assert.equal(weekends.findReplay(list,'2025-7'), undefined);
  assert.equal(weekends.findReplay(list,'2026-4').event,'Miami');
});

test('Miami replay contains a usable one-lap trace for every classified driver', () => {
  const base = new URL('../../artifacts/replays/', import.meta.url);
  const {session, chunks} = JSON.parse(readFileSync(new URL('2026-4-manifest.json', base)));
  session.fastestLapTelemetry = {};
  for (const chunk of chunks) {
    const content = JSON.parse(gunzipSync(readFileSync(new URL(chunk.file, base))));
    Object.assign(session.fastestLapTelemetry, content.fastestLapTelemetry);
  }
  for (const {driver} of session.leaderboard) {
    const result = timing.compareFastestLaps(session, driver, driver === 'NOR' ? 'ANT' : 'NOR');
    assert.ok(result && result.maxDist > 5000 && result.maxDist < 5500, driver);
    if (driver === 'ANT') assert.equal(result.delta.at(-1).toFixed(3), '0.099');
  }
});
