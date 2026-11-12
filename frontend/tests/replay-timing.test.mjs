import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { getRaceLapAt, getRaceTimingAt } from '../src/lib/replay-timing.ts';

const { session } = JSON.parse(readFileSync(
  new URL('../../artifacts/replays/2026-4-manifest.json', import.meta.url),
  'utf8',
));
const rowAt = (time, driver) => getRaceTimingAt(session, time).rows.find(row => row.driver === driver);
const lapAt = time => getRaceLapAt(session.lapHistory, time, session.totalLaps);

test('Miami timing stays blank until each driver records a lap', () => {
  const start = getRaceTimingAt(session, 0);
  const drivers = session.leaderboard.map(row => row.driver).sort();
  assert.equal(start.isClassified, false);
  assert.deepEqual(start.rows.map(row => row.driver), drivers);
  for (const row of start.rows) {
    assert.equal(row.position, 0);
    assert.equal(row.compound, 'UNKNOWN');
    assert.equal(row.tyreLife, 0);
    assert.equal(row.bestLapStr, '—');
    assert.deepEqual([row.S1, row.S2, row.S3, row.gap], ['—', '—', '—', '']);
    assert.deepEqual([row.S1_best, row.S2_best, row.S3_best], [false, false, false]);
    assert.equal(row.retired, false);
  }

  assert.deepEqual(getRaceTimingAt(session, 96.093), start);
  assert.equal(lapAt(96.093), 1);
  assert.equal(lapAt(96.094), 2);
  assert.equal(rowAt(96.094, 'LEC').position, 1);
  assert.equal(rowAt(96.094, 'LEC').S2_best, true);
  assert.equal(rowAt(96.094, 'ANT').position, 0);
  assert.equal(rowAt(96.094, 'ANT').bestLapStr, '—');
  assert.equal(lapAt(189.130), 3);
  assert.equal(lapAt(session.maxDuration), session.totalLaps);
});

test('a gap uses the same observed lap crossing and labels its reference', () => {
  const antonelli = rowAt(97.243, 'ANT');
  assert.equal(antonelli.position, 2);
  assert.equal(antonelli.bestLapStr, '1:37.243');
  assert.equal(antonelli.compound, 'MEDIUM');
  assert.equal(antonelli.S1, '—');
  assert.equal(antonelli.gap, '+1.149');
  assert.match(antonelli.gapDetail, /Lap 1.*LEC/);
  assert.equal(rowAt(97.243, 'NOR').gap, '');

  const history = { ANT: session.lapHistory.ANT };
  const { rows } = getRaceTimingAt({ ...session, lapHistory: history }, 97.243);
  assert.equal(rows.find(row => row.driver === 'ANT').gap, '');
});

test('pits, tyres and classification follow the cursor forward and back', () => {
  const beforePit = getRaceTimingAt(session, 2716.643);
  assert.equal(rowAt(2716.643, 'ANT').inPit, false);
  assert.equal(rowAt(2716.644, 'ANT').inPit, true);
  assert.equal(rowAt(2738.693, 'ANT').inPit, true);
  assert.equal(rowAt(2738.694, 'ANT').inPit, false);
  assert.equal(rowAt(2738.694, 'ANT').compound, 'MEDIUM');
  assert.equal(rowAt(2827.559, 'ANT').compound, 'HARD');
  assert.equal(rowAt(2000, 'GAS').retired, false);

  assert.equal(getRaceTimingAt(session, session.maxDuration - 0.001).isClassified, false);
  const finish = getRaceTimingAt(session, session.maxDuration);
  assert.equal(finish.isClassified, true);
  assert.deepEqual(finish.rows.map(row => row.driver), session.leaderboard.map(row => row.driver));
  assert.ok(finish.rows.every(row => row.gap === ''));
  assert.equal(finish.rows.find(row => row.driver === 'GAS').retired, true);
  assert.equal(finish.rows.find(row => row.driver === 'BEA').classification, 'Lapped');
  assert.deepEqual(getRaceTimingAt(session, 2716.643), beforePit);
  assert.equal(lapAt(0), 1);
  assert.equal(rowAt(0, 'GAS').retired, false);
});

test('missing lap history never falls back to final timing values', () => {
  const { rows } = getRaceTimingAt({ ...session, lapHistory: undefined }, 150);
  assert.ok(rows.every(row => row.position === 0 && row.bestLapStr === '—' && row.gap === ''));
  assert.equal(getRaceLapAt(undefined, 150, 57), 1);
});
