import assert from 'node:assert/strict';
import test from 'node:test';
import * as timing from '../src/lib/weekendTiming.ts';

const { bestRecordedLap, matchedPace, timingLaps } = timing;

function lap(age, seconds, changes = {}) {
  return {
    lap: age, stint: 1, compound: 'MEDIUM', age, seconds,
    accurate: true, deleted: false, pitIn: false, pitOut: false,
    status: '1', fresh: true, eligible: true, ...changes,
  };
}

test('practice medians use exact common ages and count missing deletion status', () => {
  const first = [lap(2, 88), lap(3, 99), lap(5, 91), lap(6, 92), lap(7, 93), lap(9, 94)];
  const second = [lap(2, 90), lap(4, 35), lap(5, 92, { deleted: null }), lap(6, 93), lap(7, 94), lap(9, 95)];
  const comparison = matchedPace(first, second, 'MEDIUM');

  assert.deepEqual(comparison.ages, [2, 5, 6, 7, 9]);
  assert.deepEqual(comparison.medians, [92, 93]);
  assert.deepEqual(comparison.counts, [5, 5]);
  assert.deepEqual(comparison.unknownDeletion, [0, 1]);
  assert.equal(matchedPace(first, second.slice(0, -1), 'MEDIUM').medians, null);
});

test('incomplete running status remains visible and suppresses the comparison observation', () => {
  const known = [2, 3, 4, 5, 6].map(age => lap(age, 91));
  const incomplete = lap(2, 50, { pitOut: null, eligible: false });
  const comparison = matchedPace(known, [...known, incomplete], 'MEDIUM');

  assert.equal(comparison.incomplete, true);
  assert.deepEqual(comparison.medians, [91, 91]);
  assert.equal(timingLaps([...known, incomplete], 'MEDIUM', 'all', comparison).length, 6);
  assert.equal(timingLaps([...known, incomplete], 'MEDIUM', 'matched', comparison).length, 5);
});

test('best qualifying time excludes invalid, pit, and known deleted laps', () => {
  const valid = lap(2, 90, { deleted: null });
  assert.equal(bestRecordedLap([lap(1, 89, { deleted: true }), lap(2, 85, { pitIn: true }), lap(3, 86, { accurate: false }), valid]), valid);
});

test('practice pace range uses the driver’s eligible compound benchmark and hides laps exactly ten seconds slower', () => {
  const laps = [
    lap(2, 89.063, { deleted: true, eligible: false }),
    lap(3, 92.063),
    lap(4, 102.062),
    lap(5, 102.063),
    lap(6, 128, { stint: 2 }),
    lap(7, 105, { stint: 3, compound: 'WET' }),
  ];
  assert.deepEqual(timing.representativePracticeLaps(laps).map(item => item.lap), [2, 3, 4, 7]);
});

test('practice traces break at omitted laps and stint changes', () => {
  const shown = [lap(2, 92), lap(3, 92.5), lap(5, 92.4), lap(6, 93, { stint: 2 }), lap(7, 93.2, { stint: 2 })];
  assert.deepEqual(timing.practiceTraces(shown, 'age').map(trace => trace.map(point => point.lap.lap)), [[2, 3], [5], [6, 7]]);
});

test('close times use subsecond ticks and stay inside the padded domain', () => {
  const { min, max, ticks, step } = timing.timeScale(91.03, 91.28);
  assert.ok(min < 91.03 && max > 91.28);
  assert.equal(step, 0.05);
  assert.ok(ticks.includes(91.1));
});

test('published phase labels are read while missing and unrecognized phases remain unclassified', () => {
  const record = [2, 1, 'SOFT', 2, 90, true, false, false, false, '1', true, true];
  const snapshot = { schema_version: 1, drivers: {}, sessions: { Q: { VER: [record, [...record, 'Q2'], [...record, 'SQ1']] } } };
  const { VER } = timing.unpackTimingLaps(snapshot, 'Q');
  assert.deepEqual(VER.map(item => item.phase), [null, 'Q2', null]);
});

test('qualifying bars compare each driver’s best valid phase lap against one session reference', () => {
  const driver = { code: 'VER', laps: [
    lap(1, 90, { phase: 'Q1' }), lap(2, 91, { phase: 'Q1' }),
    lap(3, 88, { phase: 'Q2' }), lap(4, 84, { phase: 'Q2', deleted: true }),
    lap(5, 86, { phase: null }),
  ] };
  const field = [...driver.laps, lap(6, 85, { phase: 'Q3' })];
  const { reference, groups } = timing.qualifyingBars(field, [driver], ['Q1', 'Q2', 'Q3', 'unknown']);
  assert.equal(reference, 85);
  assert.deepEqual(groups.map(group => [group.phase, group.best, group.bars.map(bar => [bar.code, bar.lap.lap, bar.gap])]), [
    ['Q1', 90, [['VER', 1, 5]]], ['Q2', 88, [['VER', 3, 3]]],
    ['Q3', 85, []], ['unknown', null, [['VER', 5, 1]]],
  ]);
});

test('archive qualifying uses official times even when a best attempt has no matching lap row', () => {
  const recorded = lap(2, 90, { phase: 'Q1', accurate: null, pitIn: null });
  const drivers = [{ code: 'VER', laps: [recorded] }];
  const official = { VER: [90, 88, null], NOR: [89, 87, 86] };
  const { reference, groups } = timing.qualifyingBars([recorded], drivers, ['Q1', 'Q2', 'Q3'], official);
  assert.equal(reference, 86);
  assert.deepEqual(groups.map(group => [group.best, group.bars.map(bar => [bar.seconds, bar.lap?.lap ?? null, bar.gap])]), [
    [89, [[90, 2, 4]]], [87, [[88, null, 2]]], [86, []],
  ]);
});
