import assert from 'node:assert/strict';
import test from 'node:test';
import {mark, power, reasons, verdict, winners} from '../src/lib.js';

const stock = {id: 'stock', file: 'whole', ms: 100};
const native = {id: 'native', file: 'whole', ms: 85, exact: {against: 'stock', equal: true}};
const overlap = {id: 'overlap', file: 'whole', ms: 86, exact: {against: 'stock', equal: true}};
const tiles = {id: 'tiles512-4', file: 't512', ms: 70, exact: {against: 'tiles512-1', equal: true}};
const race = (...rungs) => ({photo: {dataset: 'clic'}, rungs});
const lines = (...rungs) => winners(race(...rungs)).map(parts => parts.join(''));

test('winners, verdict and mark scope exactness to the file being decoded', () => {
  const [whole, tiled] = lines(stock, native, tiles);
  assert.match(whole, /^Same file, bit-exact with Stock HPCM: \+ native rANS decoder/);
  assert.match(tiled, /^Tiled file: .*bit-exact with the serial decode of that file/);
  assert.match(verdict(tiles, race(stock, tiles)).text, /same 512 px file/);
  assert.deepEqual(mark(native), ['check', 'bit-exact against Stock HPCM']);
});

test('FP16 remains outside the exact winners and retains its pixels label', () => {
  const fp16 = {id: 'fp16', file: 'whole', ms: 60, exact: {against: 'stock', equal: true}};
  const [whole, overall] = lines(stock, fp16);
  assert.match(whole, /^Same file, bit-exact with Stock HPCM: Stock HPCM/);
  assert.match(overall, /^Fastest overall: FP16 synthesis \(changes pixels\)/);
  assert.equal(verdict(fp16, race(stock, fp16)).icon, 'cross');
  assert.deepEqual(mark(fp16), ['cross', 'not bit-exact']);
});

test('a failed pixel comparison is disclosed in the winner and rung summaries', () => {
  const failed = {...tiles, exact: {...tiles.exact, equal: false}};
  assert.match(lines(stock, failed)[1], /^Fastest overall: .*\(not bit-exact\)/i);
  assert.match(verdict(failed, race(stock, failed)).text, /^Not bit-exact/);
  assert.match(mark(failed)[1], /^not bit-exact against/);
  assert.match(reasons(race(stock, failed)).find(r => r.id === failed.id).text, /not bit-exact/i);
});

test('one timed decode per rung describes the overlap difference without inferring a cause', () => {
  for (const [ms, comparison] of [[86, 'slower'], [84, 'faster']]) {
    const reason = reasons(race(stock, native, {...overlap, ms})).find(r => r.id === 'overlap');
    assert.match(reason.text, new RegExp(`${comparison} than the native rANS rung.*one timed decode each`));
  }
});

test('power marks a cap only below the default and handles missing readings', () => {
  const watts = gpu_power_limit_w => power({gpu_power_limit_w, gpu_power_default_w: 137.56});
  assert.match(watts(130.45).capped, /130\.5 W/);
  assert.equal(watts(130.45).line, 'GPU power limit 130.5 W.');
  assert.equal(watts(137.56).capped, '');
  assert.equal(watts(140).capped, '');
  assert.deepEqual(power(null), {capped: '', line: ''});
  assert.deepEqual(watts(null), {capped: '', line: ''});
});
