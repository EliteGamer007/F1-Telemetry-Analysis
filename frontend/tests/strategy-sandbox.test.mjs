import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import { comparePlans, validateManualPlan } from '../src/lib/strategySandbox.ts';

const loadSample = file => JSON.parse(readFileSync(new URL(`../public/samples/reports/${file}`, import.meta.url), 'utf8'));
const imola = loadSample('2025-7-f20a69c93388.json');
const miami = loadSample('2026-4-1084197e0681.json');
const [reference, reversed, twoStops] = imola.drivers.ALB.scenarios['base:base'];
const base = { degradation: 1, pitLoss: imola.policy.pit_loss };

function closeTo(actual, expected, tolerance = 1e-8) {
  assert.ok(Math.abs(actual - expected) <= tolerance, `Expected ${actual} within ${tolerance} of ${expected}`);
}

test('reproduces the published Imola central costs and delta for the exact plans', () => {
  const result = comparePlans(imola, 'ALB', reference, twoStops, base);
  assert.equal(result.errorA, null);
  assert.equal(result.errorB, null);
  assert.equal(result.errorAssumptions, null);
  assert.equal(result.unavailable, null);
  const { secondsA, secondsB, deltaSeconds, p10Delta, p90Delta } = result.comparison;
  closeTo(secondsA, reference.mean, 0.005);
  closeTo(secondsB, twoStops.mean, 0.005);
  closeTo(deltaSeconds, twoStops.delta, 0.005);
  // The browser and NumPy use independent seeded samples from the same distributions.
  closeTo(p10Delta, twoStops.p10_delta, 3);
  closeTo(p90Delta, twoStops.p90_delta, 3);
});

test('reproduces the published sparse Miami central costs', () => {
  const [a, , b] = miami.drivers.NOR.scenarios['high:low'];
  const { comparison } = comparePlans(miami, 'NOR', a, b, { degradation: 1.35, pitLoss: 19 });
  closeTo(comparison.secondsA, a.mean, 0.005);
  closeTo(comparison.secondsB, b.mean, 0.005);
  closeTo(comparison.deltaSeconds, b.delta, 0.005);
});

test('keeps exact stop laps when assumptions change and posts pit loss on the selected lap', () => {
  const planB = { compounds: ['MEDIUM', 'HARD'], pits: [34] };
  const { comparison } = comparePlans(imola, 'ALB', reference, planB, { degradation: 1.35, pitLoss: 25 });
  // Independent per-lap calculation from the published driver coefficients.
  closeTo(comparison.secondsA, 5701.513645016172);
  closeTo(comparison.secondsB, 5702.83864079446);
  closeTo(comparison.deltaSeconds, 1.324995778288212);
  assert.equal(comparison.trace.length, 63);
  for (const [lap, deltaSeconds] of [[30, 0], [31, -25], [32, -22.38999891872936], [34, 7.890059912551351], [63, comparison.deltaSeconds]]) {
    assert.equal(comparison.trace[lap - 1].lap, lap);
    closeTo(comparison.trace[lap - 1].deltaSeconds, deltaSeconds);
  }
});

test('an identical plan has a zero gap and range on the same draws', () => {
  const { comparison } = comparePlans(imola, 'ALB', reference, structuredClone(reference), base);
  assert.equal(comparison.deltaSeconds, 0);
  assert.equal(comparison.p10Delta, 0);
  assert.equal(comparison.p90Delta, 0);
  assert.ok(comparison.trace.every(point => point.deltaSeconds === 0));
});

test('reordering stints with the same lengths preserves a tied finish and range', () => {
  const { comparison } = comparePlans(imola, 'ALB', reference, reversed, base);
  assert.equal(comparison.deltaSeconds, 0);
  assert.equal(comparison.p10Delta, 0);
  assert.equal(comparison.p90Delta, 0);
  assert.notEqual(comparison.trace[0].deltaSeconds, 0);
  assert.equal(comparison.trace.at(-1).deltaSeconds, 0);
});

test('uncertainty is repeatable and reverses with the reference', () => {
  const result = comparePlans(imola, 'ALB', reference, twoStops, base);
  assert.deepEqual(comparePlans(imola, 'ALB', reference, twoStops, base), result);
  const a = result.comparison;
  const b = comparePlans(imola, 'ALB', twoStops, reference, base).comparison;
  closeTo(a.p10Delta, -b.p90Delta);
  closeTo(a.p90Delta, -b.p10Delta);
});

test('pit-loss uncertainty cancels between plans with the same stop count', () => {
  const noPitNoise = { ...imola, policy: { ...imola.policy, pit_sigma: 0 } };
  const highPitNoise = { ...imola, policy: { ...imola.policy, pit_sigma: 20 } };
  const planB = { compounds: ['MEDIUM', 'HARD'], pits: [34] };
  const noNoise = comparePlans(noPitNoise, 'ALB', reference, planB, base).comparison;
  const highNoise = comparePlans(highPitNoise, 'ALB', reference, planB, base).comparison;
  assert.equal(highNoise.p10Delta, noNoise.p10Delta);
  assert.equal(highNoise.p90Delta, noNoise.p90Delta);
  assert.ok(highNoise.p90Delta > highNoise.p10Delta);
});

test('rejects each invalid plan independently', () => {
  const invalid = [
    [{ compounds: ['HARD'], pits: [] }, /pit stop/i],
    [{ compounds: ['MEDIUM', 'HARD', 'MEDIUM', 'HARD'], pits: [15, 30, 45] }, /pit stop/i],
    [{ compounds: ['MEDIUM'], pits: [30] }, /one compound per stint/i],
    [{ compounds: ['MEDIUM', 'MEDIUM'], pits: [30] }, /two different dry compounds/i],
    [{ compounds: ['SOFT', 'HARD', 'SOFT'], pits: [15, 40] }, /fresh SOFT set/i],
    [{ compounds: ['MEDIUM', 'WET'], pits: [30] }, /dry compound/i],
    [{ compounds: ['MEDIUM', 'HARD'], pits: [30.5] }, /whole lap/i],
    [{ compounds: ['MEDIUM', 'MEDIUM', 'HARD'], pits: [25, 20] }, /increasing/i],
    [{ compounds: ['MEDIUM', 'HARD'], pits: [0] }, /race distance/i],
    [{ compounds: ['MEDIUM', 'HARD'], pits: [63] }, /race distance/i],
    [{ compounds: ['MEDIUM', 'HARD'], pits: [4] }, /at least 5 laps/i],
    [{ compounds: ['MEDIUM', 'HARD'], pits: [59] }, /at least 5 laps/i],
    [{ compounds: ['MEDIUM', 'MEDIUM', 'HARD'], pits: [25, 29] }, /at least 5 laps/i],
  ];
  for (const [plan, message] of invalid) {
    assert.match(validateManualPlan(imola, 'ALB', plan), message, JSON.stringify(plan));
    const result = comparePlans(imola, 'ALB', reference, plan, base);
    assert.equal(result.errorA, null);
    assert.match(result.errorB, message);
    assert.equal(result.comparison, null);
  }
  assert.equal(validateManualPlan(imola, 'ALB', { compounds: ['MEDIUM', 'HARD'], pits: [5] }), null);
});

test('uses the published stop limit and inventory', () => {
  const oneStop = { ...imola, policy: { ...imola.policy, max_stops: 1 } };
  assert.match(validateManualPlan(oneStop, 'ALB', twoStops), /pit stop/i);
  const missingMedium = { ...imola, policy: { ...imola.policy, inventory: { HARD: 2, SOFT: 1 } } };
  assert.match(validateManualPlan(missingMedium, 'ALB', reference), /fresh MEDIUM set/i);
});

test('rejects invalid settings without scoring either plan', () => {
  for (const invalid of [
    { ...base, degradation: 0 },
    { ...base, degradation: NaN },
    { ...base, degradation: Number.MAX_VALUE },
    { ...base, pitLoss: Infinity },
    { ...base, pitLoss: 4 },
    { ...base, pitLoss: 121 },
  ]) {
    const result = comparePlans(imola, 'ALB', reference, twoStops, invalid);
    assert.equal(result.errorA, null);
    assert.equal(result.errorB, null);
    assert.ok(result.errorAssumptions);
    assert.equal(result.comparison, null);
  }
});

test('reports missing policy and unsupported driver coefficients as unavailable', () => {
  const { model, ...legacy } = imola;
  const noInventory = { ...imola, policy: { ...imola.policy, inventory: undefined } };
  const noBase = { ...imola, model: { ...model, drivers: { ALB: { ...model.drivers.ALB, base_seconds: null } } } };
  for (const report of [legacy, noInventory, noBase]) {
    const result = comparePlans(report, 'ALB', reference, twoStops, base);
    assert.equal(result.comparison, null);
    assert.ok(result.unavailable);
  }
});
