import assert from 'node:assert/strict';
import test from 'node:test';
import { readFileSync, readdirSync } from 'node:fs';
import { gunzipSync } from 'node:zlib';
import { circuitFor, eventsAt, frameAt, positionAt, validRecording, validIndex, validSeasons } from '../src/lib/pitWall.ts';

const root = new URL('../public/pit-wall/v1/', import.meta.url);
const read = file => readFileSync(new URL(file, root));
const load = file => JSON.parse(gunzipSync(read('runs/' + file)));

test('maps locations across seasons without assuming that round numbers match', () => {
  assert.equal(circuitFor('Miami Gardens'), 'miami');
  assert.equal(circuitFor('Yas Island'), 'yas');
  assert.equal(circuitFor('Montréal'), 'montreal');
  assert.equal(circuitFor('Imola'), 'imola');
  assert.equal(circuitFor('Madrid'), 'madrid');
  assert.equal(circuitFor('Somewhere'), undefined);
});

test('seeking before a call hides the decision, and reset clears later radio', () => {
  const race = load('miami-42-mixed.json.gz');
  const call = race.events.find(e => e.type === 'decision' && e.driver === 'VER' && e.cause === 'weather');
  assert.ok(call);
  assert.ok(!eventsAt(race, call.tick - 1).includes(call));
  assert.ok(eventsAt(race, call.tick).includes(call));
  assert.ok(eventsAt(race, 0).every(e => e.tick === 0));
  assert.equal(frameAt(race, call.tick)[0], call.tick);
  assert.equal(frameAt(race, -1)[0], 0);
  assert.equal(frameAt(race, Infinity)[0], race.frames.at(-1)[0]);
  assert.ok(!validRecording({...race, frames: []}, 'miami', 42, 'mixed'));
  assert.ok(!validRecording(race, 'miami', 7, 'mixed'));
  assert.ok(!validRecording({...race, events: [{tick:0}]}, 'miami', 42, 'mixed'));
});

test('each scenario belongs to its own circuit and matches the recorded stops and finish', () => {
  const index = JSON.parse(read('index.json'));
  assert.ok(validIndex(index));
  assert.ok(!validIndex({ ...index, runs: {} }));
  const files = readdirSync(new URL('runs/', root));
  assert.equal(files.length, 360);
  for (const file of files) {
    const race = load(file);
    const {circuit, seed, case: kind} = race;
    assert.equal(file, circuit + '-' + seed + '-' + kind + '.json.gz');
    assert.ok(validRecording(race, circuit, seed, kind), file);
    for (const [code, entry] of Object.entries(race.results)) {
      assert.deepEqual(index.runs[circuit][seed][kind][code], [entry.position, entry.fitted.map(([n,t]) => [n,t[0]])]);
    }
    for(const tick of [0, 1.25, race.frames.at(-1)[0]]) {
      const xy = positionAt(race, tick, 0);
      assert.ok(xy.every(Number.isFinite));
    }
  }
});

test('real seasons remain distinct from the 20-lap simulations', () => {
  const rows = JSON.parse(read('seasons.json'));
  assert.ok(validSeasons(rows));
  assert.ok(!validSeasons({miami:{2025:{}}}));
  for (const y of [2025,2026]) {
    assert.equal(rows.miami[y].date.slice(0,4),String(y));
    assert.ok(rows.miami[y].drivers.VER.timed > 20);
  }
  const partial = rows.miami['2025'].drivers.VER;
  assert.ok(partial.timed < partial.through);
  assert.ok(!rows.imola['2026']);
  assert.ok(!rows.sakhir['2026'] && !rows.jeddah['2026']);
  assert.equal(Object.values(rows).filter(entry => entry[2026]).length, 23);
  assert.equal(Object.values(rows).filter(entry => entry[2025]).length, 24);
});
