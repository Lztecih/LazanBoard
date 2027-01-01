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

// Render legal choices from the same engine state with each language pack.
// This checks text and action IDs. Browser controls are tested in tests/play.py.
const vm = require('node:vm');
function formatter(lang) {
  const context = vm.createContext({
    document:{documentElement:{}}, location:{search:'?lang='+lang}, URLSearchParams,
    localStorage:{setItem(){},getItem(){return null}}
  });
  for (const file of ['platform/language.js','games/aoi/game/ui/game.js','games/aoi/game/ui/effects.js','games/aoi/game/ui/mats.js']) {
    vm.runInContext(fs.readFileSync(path.resolve(__dirname,'..',file),'utf8'),context,{filename:file});
  }
  assert.equal(context.document.documentElement.lang, lang);
  return vm.runInContext(`state => {
    V = state;
    for(const k of Object.keys(V.setup.innovations)){
      if(!MORE[k]||!briefTile(k)||!innovationPrice(k)) throw Error('Incomplete Innovation '+k);
    }
    for(const p of V.state.players){
      if(p.faction&&!MORE[p.faction]) throw Error('Missing faction '+p.faction);
    }
    return {
      prompt: asked(V.ask,V.amount),
      actions: V.legal.map(a=>({id:a.id,label:say(a)})),
      tiles: [...V.setup.round_tiles,V.setup.final_tile,...V.setup.book_actions,...(V.setup.bonus ?? [...V.setup.spare_bonus,...V.setup.sets.map(s=>s.bonus)])].map(about)
    };
  }`,context);
}
const english = formatter('en'), thai = formatter('th');
let checked = 0;
function checkLabels(view) {
  if(view.who < 0)return;
  const ids = view.legal.map(a=>a.id);
  for(const format of [english, thai]){
    const {prompt,actions,tiles} = format(view);
    assert.deepEqual(Array.from(actions,a=>a.id),ids);
    for(const label of [prompt,...actions.map(a=>a.label),...tiles]){
      assert(label && !/undefined|\bNaN\b/.test(label),`${view.ask} · invalid label ${label}`);
      if(format===english)assert.doesNotMatch(label,/[\u0E00-\u0E7F]/u);
    }
  }
  checked += ids.length;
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
checkLabels(quick);
assert(quick.legal.length > 1);
const deep = call('ai', {sims:64});
assert(quick.legal.some(a => a.id === deep.ids.at(-1)));

// Validate every draft mode, expansion configuration and player count.
for (let players = 2; players <= 5; ++players) {
  for (let draft = 0; draft < 5; ++draft) {
    for (let expansion = 0; expansion < 3; ++expansion) {
      const v = call('new', {players,draft,expansion,seed:302});
      assert(v.has_net && v.legal?.length, v.error);
      checkLabels(v);
      const id = v.legal[0].id;
      assert.deepEqual(call('act', {id}).ids, [id]);
      assert.deepEqual(call('undo'), v);
    }
  }
}
const tables = [2,3,4,5].map(players=>({players,draft:players-1,seed:1001,expansion:players%2}));
if(full)tables.push({players:4,draft:0,seed:302,expansion:2},{players:3,draft:4,side:1,seed:105,expansion:2});
for(const config of tables){
  const {players}=config;
  const start = call('new', config);
  checkLabels(start);
  assert(!('analysis' in start));
  assert(call('act', {id:99999}).error);
  let v = call('act', {id:start.legal[0].id});
  const max = full ? 1500 : 6;
  const begin = Date.now();
  for (let i = 0; i < max && v.who >= 0; ++i) {
    checkLabels(v);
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
console.log(checked, 'legal choices checked in both languages');
