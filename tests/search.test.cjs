const test = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const {index, search} = require('../site/static/search.js');

const folder = path.join(__dirname, '../catalog/machines');
const machines = new Map();
for (const file of fs.readdirSync(folder).filter(name => name.endsWith('.json'))) {
  const record = JSON.parse(fs.readFileSync(path.join(folder, file), 'utf8'));
  if (record.example) continue;
  const slug = path.basename(file, '.json');
  machines.set(slug, index({
    slug, name: record.name, brand: record.manufacturer, movement: record.movement,
    kind: record.kind, mechanism: record.observation?.mechanism,
  }));
}

function hits(query) {
  return [...search(machines, query)].sort((a, b) => b[1] - a[1]).map(([slug]) => slug);
}

const preacher = 'hammer-strength-preacher-curl';

test('brand, exercise, movement and slug can match in any order', () => {
  for (const q of ['Hammer biceps', 'hammer preacher', 'PREACHER, Hammer', 'HS bicep',
                   'hammer elbow flexion', 'hammer belt cam biceps', '  bícéps   hammer  ']) {
    assert.deepEqual(hits(q), [preacher], q);
  }
  assert.equal(hits('hammer leg curl').includes(preacher), false);
  assert.deepEqual(hits('precor hamstring curl'), ['precor-discovery-leg-curl']);
});

test('allows one typo per word without discarding unmatched words', () => {
  for (const q of ['hammer biceps cuel machine', 'hamer precher', 'hammer preahcer', 'hammmer bicepps']) {
    assert.deepEqual(hits(q), [preacher], q);
  }
  assert.deepEqual(hits('hammer preacher xyzzy'), []);
  assert.equal(hits('  ').length, machines.size);
});

test('recognizes model codes and ranks exact terms ahead of prefixes', () => {
  assert.equal(hits('PL-BI')[0], preacher);
  assert.deepEqual(hits('PLBI'), [preacher]);
  assert.deepEqual(hits('mgpl37 matrix'), ['matrix-magnum-high-row']);
  assert.deepEqual(hits('DPL0529'), []);
});

test('notes are a fallback within the filtered results', () => {
  const catalog = new Map([
    ['one', index({name: 'Bench Press', brand: 'A', notes: 'sleeve curl'})],
    ['two', index({name: 'Preacher Curl', brand: 'B'})],
  ]);
  assert.deepEqual([...search(catalog, 'curl').keys()], ['two']);
  assert.deepEqual([...search(catalog, 'bench sleeve').keys()], ['one']);
});
