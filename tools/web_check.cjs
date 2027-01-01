// Node 18+. No browser, server, model downloads or write access needed.
// node tools/web_check.cjs [path/to/aoi.wasm] [--full]
'use strict';
const fs = require('node:fs');
const path = require('node:path');
const assert = require('node:assert/strict');

const args = process.argv.slice(2);
const full = args.includes('--full');
const wasm = args.find(arg => !arg.startsWith('--')) ||
  path.resolve(__dirname, '../games/aoi/game/ui/aoi.wasm');
const moduleAOI = new WebAssembly.Module(fs.readFileSync(wasm));
assert.deepEqual(WebAssembly.Module.imports(moduleAOI), []);
const {memory, alloc, request, response_len} = new WebAssembly.Instance(moduleAOI, {}).exports;

function call(action, params = {}) {
  const bytes = Buffer.from('/api/' + action + '?' + new URLSearchParams(params));
  const address = alloc(bytes.length);
  new Uint8Array(memory.buffer, address, bytes.length).set(bytes);
  const result = request(address, bytes.length);
  return JSON.parse(Buffer.from(memory.buffer, result, response_len()).toString('utf-8'));
}

const version = call('version');
assert(version.has_net && version.model && version.backend === 'WASM');
assert(call('think').error);
console.log(version);

// The Mac quick start is a saved game with a draft and placements already played.
const opening = [1669,1679,1682,1673,1684,1671,1677,1655,1686,1663,1652,1642,1665,1662,1646,1675,1616,3,97,41,21,16,95,63,28,166,1631,1618];
const quick = call('restore', {players:4,draft:3,expansion:0,seed:202,moves:opening});
assert.equal(quick.who, 0, quick.error);
assert.equal(quick.ask, 'main');
assert.deepEqual(quick.ids, opening);
assert(quick.legal.length > 1);
const deep = call('ai', {sims:64});
assert(quick.legal.some(a => a.id === deep.ids.at(-1)));

// Validate every draft mode, expansion configuration and player count.
for (let players = 2; players <= 5; ++players) {
  for (let draft = 0; draft < 5; ++draft) {
    for (let expansion = 0; expansion < 3; ++expansion) {
      const v = call('new', {players,draft,expansion,seed:302});
      assert(v.has_net && v.legal?.length, v.error);
      const id = v.legal[0].id;
      assert.deepEqual(call('act', {id}).ids, [id]);
      assert.deepEqual(call('undo'), v);
    }
  }
  const config = {players, draft:players-1, seed:1001, expansion:players%2};
  const start = call('new', config);
  assert(!('analysis' in start));
  assert(call('act', {id:99999}).error);
  let v = call('act', {id:start.legal[0].id});
  const max = full ? 1500 : 6;
  const begin = Date.now();
  for (let i = 0; i < max && v.who >= 0; ++i) {
    const prev = v;
    v = call('ai', {sims:4});
    assert(!v.error, v.error);
    assert.equal(v.ids.length, prev.ids.length + 1);
    assert(prev.legal.some(a => a.id === v.ids.at(-1)));
  }
  if (full) {
    assert.equal(v.who, -1);
    assert.equal(v.ask, 'over');
    assert(call('ai').error);
  }
  assert(call('restore', {...config,moves:65535}).error);
  assert.deepEqual(call('state'), v);
  assert.equal(call('undo', {n:2}).ids.length, v.ids.length - 2);
  assert.deepEqual(call('restore', {...config,moves:v.ids}), v);
  assert.deepEqual(call('undo', {n:4096}), start);
  console.log(players, 'players /', v.ids.length, 'actions /', Date.now() - begin, 'ms');
}
