import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {lapSeconds, initialTrial, compare, decodeTrial, encodeTrial} from '../src/lib/experiment.ts';

const read = p => JSON.parse(readFileSync(new URL(p, import.meta.url)));
const index = read('../public/pit-wall/v1/index.json');
const model = read('../src/lib/browserModel.json');
const ctx = {track:'miami',driver:'VER',seed:42,scenario:'mixed'};

test('matches the Python lap model across all compounds and circuits',()=>{
  const fixtures = read('pace-samples.json');
  assert.equal(fixtures.length,120);
  for(const [track,t,age,lap,temp,wet,wear,seconds] of fixtures) {
    assert.ok(Math.abs(lapSeconds(model,track,t,age,lap,temp,wet,wear)-seconds)<1e-8,track+t);
  }
});

test('all scenarios support matched replays and a legal pit window',()=>{
  for(const [track,trials] of Object.entries(index.runs)) {
    for(const [seed,cases] of Object.entries(trials)) for(const [scenario,drivers] of Object.entries(cases)) {
      const input={...ctx,track,scenario,seed:Number(seed)};
      const original=initialTrial(index,input);
      assert.deepEqual(original.stops,drivers.VER[1]);
      const result=compare(model,index,input,original);
      assert.equal(result.gain,0);
      assert.ok(result.best.gain>=0);
      assert.equal(result.plan.length,20);
      assert.equal(result.plan[19].order.length,8);
      for(const [i,code] of result.plan[19].order.entries()) assert.equal(drivers[code][0],i+1,track+scenario+code);
      assert.ok(result.plan.every(lap=>Number.isFinite(lap.time)));
    }
  }
});

test('edits affect the result, hold the other variables constant and round trip safely',()=>{
  const trial=initialTrial(index,ctx);
  trial.stops[0][0]=4;
  trial.caution=4;
  trial.flag='SC';
  trial.temp=43;
  const result=compare(model,index,ctx,trial);
  assert.notEqual(result.gain,0);
  assert.equal(result.plan[3].pit,index.circuits.miami.sc ?? model.tracks.miami.sc);
  assert.equal(index.runs.miami[42].mixed.VER[1][0][0],5);
  assert.deepEqual(decodeTrial(encodeTrial(trial)),trial);
  for(const bad of [{temp:Infinity},{stops:[[4,'W'],[4,'M']]},{flag:'unknown'},{stops:[[23,'S']]},{stops:[[3,'X']]},{stops:[]},{caution:0}]) {
    assert.equal(decodeTrial(JSON.stringify({...trial,...bad})),null);
  }
  assert.equal(decodeTrial('garbage'),null);
});
