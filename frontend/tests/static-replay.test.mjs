import test from 'node:test';
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {fetchPreparedReplay} from '../src/lib/api.ts';

const read = name => readFileSync(new URL('../public/replays/'+name,import.meta.url));
const manifest=JSON.parse(read('2026-4-manifest.json'));

test('all bundled replay parts match the published backend artifacts',()=>{
  for(const name of ['2026-4-manifest.json',...manifest.chunks.map(c=>c.file)]) {
    const server=readFileSync(new URL('../../artifacts/replays/'+name,import.meta.url));
    if(name.endsWith('.gz')) assert.deepEqual(read(name),server);
    else assert.deepEqual(JSON.parse(read(name)),JSON.parse(server));
  }
});

for(const fallback of [false,true]) {
  test(fallback?'can recover from an unavailable static file':'reconstructs Miami without any backend requests',async t=>{
    const calls=[];
    let concurrent=0, max=0;
    t.mock.method(globalThis,'fetch',async url=>{
      concurrent++;
      max=Math.max(max,concurrent);
      calls.push(url);
      await new Promise(resolve=>setImmediate(resolve));
      concurrent--;
      const part=manifest.chunks[0];
      if(url.startsWith('/replays/')){
        const name=url.slice(9);
        if(fallback && name===part.file) return new Response(null,{status:404});
        const raw=read(name);
        return new Response(name===manifest.chunks[1].file ? gunzipSync(raw) : raw);
      }
      assert.ok(fallback && url.endsWith('/chunks/'+part.id));
      return new Response(gunzipSync(read(part.file)));
    });
    const replay=await fetchPreparedReplay(2026,4);
    assert.equal(Object.keys(replay.session.telemetry).length,22);
    assert.ok(replay.session.fastestLapTelemetry.VER.Speed.length);
    assert.equal(calls.length,9+Number(fallback));
    assert.ok(max<=3);
  });
}
