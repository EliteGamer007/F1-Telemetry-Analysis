import assert from 'node:assert/strict';
import test from 'node:test';
import { getCircuitPitLoss } from '../src/lib/circuitPitLoss.ts';

test('uses a sourced pit loss for every circuit on the current 2026 calendar', () => {
  const events = [
    'Australian Grand Prix', 'Chinese Grand Prix', 'Japanese Grand Prix',
    'Miami Grand Prix', 'Canadian Grand Prix', 'Monaco Grand Prix', 'Barcelona Grand Prix',
    'Austrian Grand Prix', 'British Grand Prix', 'Belgian Grand Prix', 'Hungarian Grand Prix',
    'Dutch Grand Prix', 'Italian Grand Prix', 'Spanish Grand Prix', 'Azerbaijan Grand Prix',
    'Bahrain Grand Prix in Malaysia', 'Singapore Grand Prix', 'United States Grand Prix',
    'Mexico City Grand Prix', 'São Paulo Grand Prix', 'Las Vegas Grand Prix',
    'Qatar Grand Prix', 'Abu Dhabi Grand Prix',
  ];
  const scheduledLaps = [58, 56, 53, 57, 70, 78, 66, 71, 52, 44, 70, 72, 53, 57, 51, 56, 62, 56, 71, 71, 50, 57, 58];
  const circuits = new Set();
  for (const [index, event] of events.entries()) {
    const loss = getCircuitPitLoss(2026, index + 1, event);
    assert.ok(loss, event);
    assert.ok(loss.seconds >= 18 && loss.seconds <= 30, event);
    assert.equal(loss.laps, scheduledLaps[index], event);
    assert.match(loss.sourceUrl, /^https:\/\/(www\.formula1\.com|press\.pirelli\.com)\//);
    assert.match(loss.basis, /estimate/i);
    circuits.add(loss.circuit);
  }
  assert.equal(circuits.size, events.length);
});

test('distinguishes changed venues, handles event aliases and leaves unknown events unresolved', () => {
  assert.equal(getCircuitPitLoss(2026, 4, 'Miami Grand Prix').seconds, 18.76);
  assert.equal(getCircuitPitLoss(2025, 7, 'Emilia Romagna Grand Prix').seconds, 28.2);
  assert.equal(getCircuitPitLoss(2025, 9, 'Spanish Grand Prix').circuit, 'Circuit de Barcelona-Catalunya');
  assert.equal(getCircuitPitLoss(2026, 7, 'Barcelona-Catalunya Grand Prix').seconds, 22.96);
  assert.equal(getCircuitPitLoss(2026, 14, 'Spanish Grand Prix').circuit, 'Madring');
  assert.equal(getCircuitPitLoss(2026, 14, 'Spanish Grand Prix').seconds, 25);
  assert.equal(getCircuitPitLoss(2026, 14, 'Spanish Grand Prix').source, 'Pirelli');
  assert.equal(getCircuitPitLoss(2026, 16, 'Bahrain Grand Prix').seconds, 23.7);
  assert.equal(getCircuitPitLoss(2025, 4, 'Bahrain Grand Prix').circuit, 'Bahrain International Circuit');
  assert.equal(getCircuitPitLoss(2026, 20, 'SÃO PAULO GP').seconds, 21.83);
  assert.equal(getCircuitPitLoss(2026, 4, 'Unknown Grand Prix'), undefined);
});
