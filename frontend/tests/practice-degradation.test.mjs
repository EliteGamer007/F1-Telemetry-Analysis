import assert from 'node:assert/strict';
import test from 'node:test';
import { practiceDegradation } from '../src/lib/practiceDegradation.ts';
import { archiveStrategy } from '../src/lib/archiveStrategy.ts';
import { comparePlans, pitLapBounds, movePitLap } from '../src/lib/strategySandbox.ts';

const lap = (age, time, stint = 1, eligible = true) => [age, stint, 'MEDIUM', age, time, true, false, false, false, '1', true, eligible];
const run = (start, count, slope) => Array.from({ length: count }, (_, index) => lap(index + 1, start + index * slope));

test('practice fit pools within-stint slopes across sessions, ignoring qualifying, outliers and ineligible laps', () => {
  const result = practiceDegradation({ schema_version: 1, drivers: {}, sessions: {
    FP1: { NOR: [...run(90, 5, 0.1), lap(6, 100), lap(7, 90, 1, false)] },
    FP2: { NOR: run(95, 5, 0.1) },
    Q: { NOR: run(80, 8, 0.3) },
  } }, 'NOR').MEDIUM;
  assert.equal(result.samples, 10);
  assert.equal(result.slope, 0.1);
  assert.deepEqual(result.sessions, ['FP1', 'FP2']);
});

test('sparse estimates shrink toward the prior and single laps do not count as paired evidence', () => {
  const result = practiceDegradation({ schema_version: 1, drivers: {}, sessions: {
    FP1: { NOR: [...run(90, 5, 0.2), lap(11, 91, 2)] }, FP3: { NOR: [lap(1, 93)] },
  } }, 'NOR').MEDIUM;
  assert.equal(result.samples, 5);
  assert.equal(result.slope, 0.135);
  assert.deepEqual(result.sessions, ['FP1']);
});

test('pit movement keeps both adjacent stints at least the minimum length', () => {
  assert.deepEqual(pitLapBounds([20, 40], 0, 57, 5), { min: 5, max: 35 });
  assert.deepEqual(movePitLap([20, 40], 0, 38.6, 57, 5), [35, 40]);
  assert.deepEqual(movePitLap([20, 40], 1, 21, 57, 5), [20, 25]);
  assert.deepEqual(movePitLap([20], 0, 18.6, 57, 5), [19]);
});

test('an unbundled weekend builds a strategy model from archive practice and circuit defaults', () => {
  const weekend = { year: 2025, round: -1261, event: 'Monaco Grand Prix' };
  const snapshot = {
    schema_version: 1, drivers: { NOR: { name: 'Lando Norris' }, HAD: { name: 'Isack Hadjar' } },
    sessions: { FP1: { NOR: run(75, 6, 0.12) }, FP2: { NOR: run(76, 5, 0.12) } },
    qualifying_results: { NOR: [71, 70, 69] },
  };
  const report = archiveStrategy(weekend, snapshot);
  assert.equal(report.policy.laps, 78);
  assert.equal(report.policy.pit_loss, 19.92);
  assert.equal(report.model.drivers.NOR.compounds.MEDIUM.slope, 0.12);
  assert.deepEqual(Object.keys(report.drivers), ['NOR']);
  const a = { compounds: ['MEDIUM', 'HARD'], pits: [31] };
  const b = { compounds: ['MEDIUM', 'HARD'], pits: [35] };
  const result = comparePlans(report, 'NOR', a, b, { degradation: 1, pitLoss: report.policy.pit_loss });
  assert.equal(result.comparison.trace.at(-1).lap, 78);
  assert.notEqual(result.comparison.deltaSeconds, 0);
});
