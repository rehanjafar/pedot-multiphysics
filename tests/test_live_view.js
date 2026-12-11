'use strict';
// Test the shipped browser calculations against analytic geometry/fields.
// The DOM shell only registers controls. No mocked numerical results are used.
const {test} = require('node:test');
const assert = require('node:assert/strict');
const fs = require('node:fs');
const path = require('node:path');
const vm = require('node:vm');

function viewer() {
  const elements = new Map();
  const context = vm.createContext({
    document: {
      getElementById(id) {
        if (!elements.has(id)) elements.set(id, {checked: true, addEventListener() {}});
        return elements.get(id);
      },
      querySelectorAll() { return []; },
    },
    // Leave asynchronous boot pending; these tests target the real math helpers.
    fetch: () => new Promise(() => {}),
  });
  vm.runInContext(fs.readFileSync(path.join(__dirname, '../src/pedot_sim/web/app.js'), 'utf8'), context);
  return context;
}

test('displayed field matches an affine analytic potential, including boundaries', () => {
  const context = viewer();
  for (const [a, b] of [[0, 0], [2, -3], [-.125, .25]]) {
    const potential = Array.from({length: 7}, (_, y) => Array.from({length: 9}, (_, x) => a*x+b*y+4));
    const owner = potential.map(row => row.map(() => 0));
    owner[3][4] = 1;
    const field = context.fieldMagnitude({potential_V: potential, potential_owner: owner});
    for (let y=0; y<7; y++) for (let x=0; x<9; x++) {
      if (owner[y][x]) assert.equal(field[y][x], null);
      else assert.ok(Math.abs(field[y][x]-Math.hypot(a, b)) < 1e-12);
    }
  }
});

function signedVolume(mesh) {
  let volume = 0;
  for (let n=0; n<mesh.i.length; n++) {
    const a=mesh.i[n], b=mesh.j[n], c=mesh.k[n];
    volume += mesh.x[a]*(mesh.y[b]*mesh.z[c]-mesh.z[b]*mesh.y[c])
      + mesh.y[a]*(mesh.z[b]*mesh.x[c]-mesh.x[b]*mesh.z[c])
      + mesh.z[a]*(mesh.x[b]*mesh.y[c]-mesh.y[b]*mesh.x[c]);
  }
  return volume/6;
}

test('network mesh has outward faces, known volume and correct mobile coordinates', () => {
  const context = viewer();
  const owner = [[1, 1, 0, 2], [0, 0, 0, 0]];
  const meshes = context.meshTraces({owner, initial_owner: [[1, 0, 0, 2], [0, 0, 0, 0]], mobile_positions: [[1, 2]]});
  const solids = meshes.filter(mesh => mesh.type === 'mesh3d');
  assert.ok(Math.abs(solids.reduce((sum, mesh) => sum+signedVolume(mesh), 0)-3) < 1e-12);
  assert.equal(solids.reduce((sum, mesh) => sum+mesh.i.length, 0), 32); // 36 minus shared face pair
  for (const mesh of solids) {
    for (const indices of [mesh.i, mesh.j, mesh.k]) for (const index of indices) {
      assert.ok(index >= 0 && index < mesh.x.length);
    }
  }
  const particles = meshes.find(mesh => mesh.type === 'scatter3d');
  assert.equal(particles.x[0], 2); assert.equal(particles.y[0], 1);
  assert.equal(particles.z[0], .15);
});

test('form step bases admit the actual default configuration', () => {
  const context = viewer();
  const config = JSON.parse(fs.readFileSync(path.join(__dirname, '../configs/example_dendrites.json'), 'utf8'));
  const groups = vm.runInContext('formGroups', context);
  for (const [, fields] of groups) for (const [key, , , min, max, step] of fields) {
    const value = config[key] ?? (key === 'integration_dt' ? 1 : undefined);
    assert.ok(Number.isFinite(value), key);
    assert.ok(value >= min && value <= max, key);
    if (step !== 'any') assert.ok(Math.abs((value-min)/step-Math.round((value-min)/step)) < 1e-9, key);
  }
});

test('submitting the live form preserves the requested transport scheme', () => {
  const context = viewer();
  const form = {
    querySelectorAll(selector) {
      assert.equal(selector, 'input');
      return [{name: 'seed', value: '42'}];
    },
    querySelector(selector) {
      assert.equal(selector, '#cfg-transport_scheme');
      return {value: 'upwind'};
    },
  };
  const config = context.readRunConfig(form, {seed: 1, transport_scheme: 'exponential'});
  assert.equal(config.seed, 42);
  assert.equal(config.transport_scheme, 'upwind');
});
