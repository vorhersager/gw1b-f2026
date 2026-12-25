// GW1B 3D model visualizer — the model as a tower (one floor per transformer block), every slab coloured by the
// weights of a checkpoint; the run's checkpoints as a timeline whose playback animates the updates; and an animated
// forward pass that shows autoregressive generation token by token.
// Data: the server API (python -m gw1b.viz.server), a static folder (export --site) or the page itself (export --html).
import * as THREE from 'three';
import { OrbitControls } from './vendor/OrbitControls.js';

// ---------------------------------------------------------------------------------------------------------------
// helpers
// ---------------------------------------------------------------------------------------------------------------
const $ = (id) => document.getElementById(id);
const clamp = (x, a, b) => Math.min(b, Math.max(a, x));
const lerp = (a, b, t) => a + (b - a) * t;
const smooth = (a, b, x) => { const t = clamp((x - a) / (b - a), 0, 1); return t * t * (3 - 2 * t); };
const pulse = (x, a, b, soft = 0.06) => smooth(a - soft, a, x) * (1 - smooth(b, b + soft, x));
const int = (n) => Math.round(n).toLocaleString('en-US');
const big = (n) => n >= 1e9 ? (n / 1e9).toFixed(2) + 'B' : n >= 1e6 ? (n / 1e6).toFixed(n >= 1e8 ? 0 : 1) + 'M' : n >= 1e4 ? (n / 1e3).toFixed(0) + 'k' : int(n);
const num = (x, d = 4) => (x == null || Number.isNaN(x)) ? '–' : (x !== 0 && (Math.abs(x) >= 1e4 || Math.abs(x) < 1e-3)) ? x.toExponential(2) : x.toFixed(d);
const pct = (x) => (x == null || Number.isNaN(x)) ? '–' : (100 * x).toFixed(100 * x < 1 ? 2 : 1) + '%';
const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const cssVar = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const reducedMotion = matchMedia('(prefers-reduced-motion: reduce)').matches;
const stage = $('stage');
const piece = (text, br) => text.replace(/<0x0A>|\n/g, br ? '⏎\n' : '⏎');   // how a token is written out: newlines (also as byte tokens) show

function status(msg, isErr = false) {
  const s = $('status'); s.textContent = msg || ''; s.style.display = msg ? 'block' : 'none'; s.classList.toggle('err', !!isErr);
}

// ---------------------------------------------------------------------------------------------------------------
// colour: one hue per job. Blue = weights, orange = updates (one-hue ramps, value 0 recedes into the surface),
// blue–grey–red for signed values, aqua for the signal of a forward pass (CSS --signal).
// ---------------------------------------------------------------------------------------------------------------
const RAMP = {   // steps 100 .. 700, light -> dark; equal lightness steps in both hues
  blue: ['#cce3fd', '#b6d5f8', '#9dc8f7', '#84b9f3', '#6aabf1', '#519ced', '#338ced', '#257de0', '#2370cd', '#1b64be', '#1757ac', '#0f4a96', '#0e3d7e'],
  orange: ['#fcd7c8', '#f6c5b1', '#f3b296', '#ee9e7c', '#e98a60', '#e37643', '#de5e13', '#cc5201', '#b94a00', '#a74302', '#953a01', '#803100', '#6b2801'],
};
const DIVERGING = {   // negative .. zero (neutral grey) .. positive
  dark: ['#9dc8f7', '#519ced', '#2370cd', '#0f4a96', '#383838', '#920b19', '#c92d33', '#ee6762', '#fcaca5'],
  light: ['#0f4a96', '#2370cd', '#519ced', '#9dc8f7', '#efefef', '#fcaca5', '#ee6762', '#c92d33', '#920b19'],
};
const hexRgb = (h) => [1, 3, 5].map((i) => parseInt(h.slice(i, i + 2), 16));
function lutFrom(stops) {   // 256 RGBA entries
  const out = new Uint8Array(1024), n = stops.length - 1, rgb = stops.map(hexRgb);
  for (let i = 0; i < 256; i++) {
    const x = (i / 255) * n, k = Math.min(n - 1, Math.floor(x)), f = x - k;
    for (let c = 0; c < 3; c++) out[i * 4 + c] = Math.round(lerp(rgb[k][c], rgb[k + 1][c], f));
    out[i * 4 + 3] = 255;
  }
  return out;
}
function makeLuts(theme) {
  const seq = (r) => (theme === 'dark' ? [...r].reverse() : r);
  return { w: lutFrom(seq(RAMP.blue)), u: lutFrom(seq(RAMP.orange)), d: lutFrom(DIVERGING[theme]) };
}
const lutKey = (mode) => (mode === 'w' ? 'w' : (mode === 'u' || mode === 'rel') ? 'u' : 'd');
const lutCss = (lut, t) => { const i = clamp(Math.round(t * 255), 0, 255) * 4; return `rgb(${lut[i]},${lut[i + 1]},${lut[i + 2]})`; };
const MODES = {
  w: { title: 'Size of the weights', what: 'root mean square of the weights in each cell' },
  ws: { title: 'Sign of the weights', what: 'mean of the weights in each cell' },
  u: { title: 'Size of the update', what: 'root mean square of the change in each cell since the previous checkpoint' },
  us: { title: 'Sign of the update', what: 'mean change in each cell since the previous checkpoint' },
  rel: { title: 'Update relative to the weights', what: 'size of the change divided by the size of the weights, per cell' },
};

// ---------------------------------------------------------------------------------------------------------------
// data: three sources with one interface, a PNG decoder for the atlases, a frame cache
// ---------------------------------------------------------------------------------------------------------------
function b64bytes(s) {
  const bin = atob(s.trim()), out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}
async function getJSON(url) {
  const r = await fetch(url, { cache: 'no-store' });
  let j = null;
  try { j = await r.json(); } catch (e) { /* not JSON */ }
  if (!r.ok || !j || j.error) throw new Error((j && j.error) || `${url}: ${r.status} ${r.statusText}`);
  return j;
}
async function getBytes(url) {
  const r = await fetch(url, { cache: 'no-store' });
  if (!r.ok) { let msg = `${r.status} ${r.statusText}`; try { msg = (await r.json()).error || msg; } catch (e) { /* binary */ } throw new Error(msg); }
  return new Uint8Array(await r.arrayBuffer());
}
const stepFile = (s) => 'step-' + String(s).padStart(9, '0');

function makeSource() {
  const embedded = $('gw1b-data');
  if (embedded) {   // one self-contained file: everything is in <script> elements of this page
    const d = JSON.parse(embedded.textContent);
    return { kind: 'embedded',
      runs: async () => [{ name: d.index.run }], timeline: async () => d.index, metrics: async () => d.metrics,
      frame: async (run, step) => ({ header: JSON.parse($('gw1b-hdr-' + step).textContent), png: b64bytes($('gw1b-png-' + step).textContent) }) };
  }
  if (window.GW1B_STATIC) {   // a folder written by export --site: index.json + step-*.png/json next to the page
    const base = window.GW1B_STATIC; let top = null;
    const load = async () => (top = top || await getJSON(base + 'index.json'));
    return { kind: 'static',
      runs: async () => [{ name: (await load()).index.run }], timeline: async () => (await load()).index, metrics: async () => (await load()).metrics,
      frame: async (run, step) => { const [header, png] = await Promise.all([getJSON(base + stepFile(step) + '.json'), getBytes(base + stepFile(step) + '.png')]); return { header, png }; } };
  }
  const want = new URLSearchParams(location.search).get('shrink');
  const shrink = ['2', '4', '8'].includes(want) ? '&shrink=' + want : '';
  const q = (run) => 'run=' + encodeURIComponent(run);
  return { kind: 'server',   // relative URLs: the page also works behind a proxy prefix
    runs: async () => (await getJSON('api/runs')).runs,
    timeline: (run) => getJSON(`api/timeline?${q(run)}${shrink}`),
    metrics: (run) => getJSON(`api/metrics?${q(run)}`),
    frame: async (run, step) => { const u = `api/frame?${q(run)}&step=${step}${shrink}`; const [header, png] = await Promise.all([getJSON(u + '&part=json'), getBytes(u + '&part=png')]); return { header, png }; },
    generate: (run, step, prompt, maxNew, temperature) => getJSON(`api/generate?${q(run)}&step=${step}&prompt=${encodeURIComponent(prompt)}&max_new=${maxNew}&temperature=${temperature}`) };
}

async function inflate(bytes) {
  const stream = new Blob([bytes]).stream().pipeThrough(new DecompressionStream('deflate'));
  return new Uint8Array(await new Response(stream).arrayBuffer());
}
async function decodePNG(buf) {   // 8-bit RGBA, non-interlaced -> the exact bytes (a canvas would premultiply alpha)
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  if (dv.getUint32(0) !== 0x89504e47) throw new Error('frame is not a PNG');
  let pos = 8, w = 0, h = 0; const idat = []; let total = 0;
  while (pos < buf.length) {
    const n = dv.getUint32(pos), type = String.fromCharCode(buf[pos + 4], buf[pos + 5], buf[pos + 6], buf[pos + 7]);
    if (type === 'IHDR') { w = dv.getUint32(pos + 8); h = dv.getUint32(pos + 12); if (buf[pos + 16] !== 8 || buf[pos + 17] !== 6 || buf[pos + 20] !== 0) throw new Error('frame PNG must be 8-bit RGBA without interlacing'); }
    else if (type === 'IDAT') { idat.push(buf.subarray(pos + 8, pos + 8 + n)); total += n; }
    else if (type === 'IEND') break;
    pos += 12 + n;
  }
  const z = new Uint8Array(total); let o = 0; for (const c of idat) { z.set(c, o); o += c.length; }
  const raw = await inflate(z), stride = w * 4, out = new Uint8Array(stride * h);
  for (let y = 0; y < h; y++) {
    const f = raw[y * (stride + 1)], src = y * (stride + 1) + 1, dst = y * stride;
    if (f === 0) { out.set(raw.subarray(src, src + stride), dst); continue; }
    for (let x = 0; x < stride; x++) {
      const a = x >= 4 ? out[dst + x - 4] : 0, b = y ? out[dst - stride + x] : 0, c = (x >= 4 && y) ? out[dst - stride + x - 4] : 0;
      let v = raw[src + x];
      if (f === 1) v += a; else if (f === 2) v += b; else if (f === 3) v += (a + b) >> 1;
      else { const p = a + b - c, pa = Math.abs(p - a), pb = Math.abs(p - b), pc = Math.abs(p - c); v += (pa <= pb && pa <= pc) ? a : (pb <= pc ? b : c); }
      out[dst + x] = v & 255;
    }
  }
  return { width: w, height: h, data: out };
}

const S = {
  src: null, run: null, runs: [], index: null, layout: null, T: [], frames: [], metrics: null, R: null,
  pos: 0, view: null, playing: false, perSec: 1, loop: false, follow: true, anim: null,
  mode: 'w', scale: 'frame', heights: true, flow: true, labels: true, spacing: 1, theme: 'dark', lut: null, css: {},
  slabs: [], pick: [], boxes: [], labels3d: [], floorY: [], ranges: [], hover: null, pinned: null, dirty: true,
  cache: new Map(), gen: null,
};

function loadFrame(k) {   // frame number k of the current run -> a promise of {header, atlas}; cached by step
  if (k < 0 || k >= S.frames.length) return null;
  const step = S.frames[k].step, run = S.run;
  let rec = S.cache.get(step);
  if (!rec) {
    rec = S.src.frame(run, step).then(async ({ header, png }) => {
      const img = await decodePNG(png);
      if (img.width !== S.layout.atlas[0] || img.height !== S.layout.atlas[1]) throw new Error(`the frame of step ${step} does not match this run's layout`);
      const done = { header, atlas: img.data, step };
      if (S.run === run) { S.cache.set(step, done); trimCache(); applyPos(); }
      return done;
    }).catch((e) => { if (S.run === run) { S.cache.delete(step); status(`Step ${int(step)}: ${e.message}`, true); } return null; });
    S.cache.set(step, rec);
  }
  return rec;
}
const ready = (k) => { if (k < 0 || k >= S.frames.length) return null; const r = S.cache.get(S.frames[k].step); return r && !(r instanceof Promise) ? r : null; };
function trimCache() {   // keep the frames nearest the playhead
  const max = 48; if (S.cache.size <= max) return;
  const here = S.frames[clamp(Math.round(S.pos), 0, S.frames.length - 1)].step;
  const steps = [...S.cache.keys()].sort((a, b) => Math.abs(b - here) - Math.abs(a - here));
  for (const s of steps) { if (S.cache.size <= max) break; if (!(S.cache.get(s) instanceof Promise) && !(S.view && (s === S.view.a.step || s === S.view.b.step))) S.cache.delete(s); }
}

function prepIndex(idx) {   // typed arrays, colour ranges over the run, update per block, the reference for slab heights
  const T = idx.layout.tensors, n = T.length, nL = idx.layout.model.n_layers;
  const isMat = T.map((t) => t.shape.length > 1);
  const R = { wlo: new Float32Array(n).fill(Infinity), whi: new Float32Array(n), wm: new Float32Array(n), dhi: new Float32Array(n), dm: new Float32Array(n), relhi: new Float32Array(n) };
  const rels = [], blocks = [];
  // A frame compared across a much longer stretch than usual (a watcher started late, the kept every-5,000th
  // checkpoints) shows a much larger update. It is drawn on the scale of the usual ones and saturates.
  const gaps = idx.frames.filter((f) => f.rel).map((f) => f.step - (f.compare_step || 0)).sort((a, b) => a - b);
  const usual = gaps.length ? gaps[(gaps.length - 1) >> 1] : 0;
  const frames = idx.frames.map((f) => {
    const disp = Float32Array.from(f.disp || new Array(n * 6).fill(0)), rms = Float32Array.from(f.rms), rel = f.rel ? Float32Array.from(f.rel) : null;
    const long = !!rel && usual > 0 && f.step - (f.compare_step || 0) > 2.5 * usual;
    const g = { wlo: Infinity, whi: 0, wm: 0, dhi: 0, dm: 0, relhi: 0 };
    const numr = new Float64Array(nL + 1), den = new Float64Array(nL + 1), relMat = [];
    for (let i = 0; i < n; i++) {
      const k = i * 6, rr = rel ? disp[k + 4] / (rms[i] || 1e-30) : 0;
      R.wlo[i] = Math.min(R.wlo[i], disp[k]); R.whi[i] = Math.max(R.whi[i], disp[k + 1]); R.wm[i] = Math.max(R.wm[i], disp[k + 2]);
      if (rel && !long) { R.dhi[i] = Math.max(R.dhi[i], disp[k + 4]); R.dm[i] = Math.max(R.dm[i], disp[k + 5]); R.relhi[i] = Math.max(R.relhi[i], rr); }
      if (!isMat[i]) continue;
      g.wlo = Math.min(g.wlo, disp[k]); g.whi = Math.max(g.whi, disp[k + 1]); g.wm = Math.max(g.wm, disp[k + 2]);
      g.dhi = Math.max(g.dhi, disp[k + 4]); g.dm = Math.max(g.dm, disp[k + 5]); g.relhi = Math.max(g.relhi, rr);
      if (rel) {
        if (!long) rels.push(rel[i]);
        relMat.push(rel[i]);
        const b = T[i].layer == null ? nL : T[i].layer, w2 = T[i].n * rms[i] * rms[i];
        if (b <= nL) { numr[b] += w2 * rel[i] * rel[i]; den[b] += w2; }
      }
    }
    if (!Number.isFinite(g.wlo)) g.wlo = 0;
    const block = new Float32Array(nL + 1);          // [nL] = everything outside the blocks (the embedding)
    if (rel) for (let b = 0; b <= nL; b++) { block[b] = den[b] ? Math.sqrt(numr[b] / den[b]) : 0; if (!long) blocks.push(block[b]); }
    relMat.sort((a, b) => a - b);
    return { ...f, disp, rms, rel, g, block, long, hasDelta: !!rel, median: relMat.length ? relMat[relMat.length >> 1] : null };
  });
  for (let i = 0; i < n; i++) if (!Number.isFinite(R.wlo[i])) R.wlo[i] = 0;
  const quant = (a, q) => { if (!a.length) return 1; a.sort((x, y) => x - y); return Math.max(1e-9, a[Math.floor(q * (a.length - 1))]); };
  return { frames, R, relRef: quant(rels, 0.98), blockMax: quant(blocks, 0.98), isMat };
}

// ---------------------------------------------------------------------------------------------------------------
// scene
// ---------------------------------------------------------------------------------------------------------------
const canvas = $('c');
let renderer;
try { renderer = new THREE.WebGLRenderer({ canvas, antialias: true, powerPreference: 'high-performance' }); }
catch (e) { status('This browser could not start WebGL, which the 3D view needs.', true); throw e; }
renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(14, 1, 0.5, 20000);   // a long lens: every floor is seen from nearly the same angle
const controls = new OrbitControls(camera, canvas);
controls.enableDamping = true; controls.dampingFactor = 0.1; controls.screenSpacePanning = true; controls.zoomToCursor = true;
controls.autoRotateSpeed = 0.7;
controls.addEventListener('change', () => { S.dirty = true; });
const world = new THREE.Group(); scene.add(world);
const raycaster = new THREE.Raycaster();
const pointer = { x: -2, y: -2, cx: 0, cy: 0, moved: false, inside: false };

const D = 8;                       // depth of every slab = the residual stream (d_model); widths are to the same scale
const GAP = 0.7, STRIP = 1.0, STRIP_GAP = 0.3, BASE_H = 0.14;

function dataTexture(data, w, h, nearest) {
  const t = new THREE.DataTexture(data, w, h, THREE.RGBAFormat, THREE.UnsignedByteType);
  t.magFilter = THREE.NearestFilter; t.minFilter = nearest ? THREE.NearestFilter : THREE.LinearFilter; t.generateMipmaps = false;
  t.needsUpdate = true; return t;
}
const blank = dataTexture(new Uint8Array([0, 127, 0, 127]), 1, 1, true);
const pool = [{ tex: blank, rec: null }, { tex: blank, rec: null }];   // the two atlases around the playhead
const G = {   // uniforms shared by every slab
  tA: { value: blank }, tB: { value: blank }, tLut: { value: blank }, uAtlas: { value: new THREE.Vector2(1, 1) },
  uMode: { value: 0 }, uMix: { value: 0 }, uMixD: { value: 0 }, uHas: { value: new THREE.Vector2(0, 0) },
  uSignal: { value: new THREE.Vector3(0, 0.66, 0.53) }, uNoData: { value: new THREE.Vector3(0.15, 0.17, 0.2) },
  uGridCol: { value: new THREE.Vector3(0.05, 0.07, 0.09) }, uScene: { value: new THREE.Vector3(0.05, 0.07, 0.09) },
};
const VERT = `varying vec2 vUv; void main() { vUv = uv; gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }`;
const FRAG = `
precision highp float;
uniform sampler2D tA; uniform sampler2D tB; uniform sampler2D tLut;
uniform vec2 uAtlas; uniform vec4 uRect;
uniform vec4 uMagA; uniform vec2 uSgnA; uniform vec4 uMagB; uniform vec2 uSgnB;
uniform vec2 uHas; uniform int uMode; uniform float uMix; uniform float uMixD; uniform vec2 uRange;
uniform float uGlow; uniform float uFade; uniform vec3 uSignal; uniform vec3 uNoData; uniform vec3 uGridCol; uniform vec3 uScene;
varying vec2 vUv;
// 8-bit atlas -> values: magnitudes on a square-root scale between lo and hi, signed channels linear around 127
vec4 dec(vec4 q, vec4 mag, vec2 sgn) {
  return vec4(mag.x + q.r * q.r * mag.y, (q.g * 255.0 - 127.0) / 127.0 * sgn.x, mag.z + q.b * q.b * mag.w, (q.a * 255.0 - 127.0) / 127.0 * sgn.y);
}
void main() {
  vec2 tc = vUv * uRect.zw;
  vec2 st = (uRect.xy + clamp(tc, vec2(0.5), uRect.zw - 0.5)) / uAtlas;
  vec4 a = dec(texture2D(tA, st), uMagA, uSgnA);
  vec4 b = dec(texture2D(tB, st), uMagB, uSgnB);
  float span = max(uRange.y - uRange.x, 1e-20);
  float t = 0.0; bool none = false;
  if (uMode == 0) t = (mix(a.x, b.x, uMix) - uRange.x) / span;
  else if (uMode == 1) t = 0.5 + 0.5 * mix(a.y, b.y, uMix) / max(uRange.y, 1e-20);
  else {
    none = uHas.x < 0.5 && uHas.y < 0.5;
    float m = uHas.x < 0.5 ? 1.0 : (uHas.y < 0.5 ? 0.0 : uMixD);
    if (uMode == 2) t = (mix(a.z, b.z, m) - uRange.x) / span;
    else if (uMode == 3) t = 0.5 + 0.5 * mix(a.w, b.w, m) / max(uRange.y, 1e-20);
    else t = mix(a.z / max(a.x, 1e-20), b.z / max(b.x, 1e-20), m) / max(uRange.y, 1e-20);
  }
  vec3 col = none ? uNoData : texture2D(tLut, vec2(clamp(t, 0.0, 1.0) * (255.0 / 256.0) + 0.5 / 256.0, 0.5)).rgb;
  vec2 fw = max(fwidth(tc), vec2(1e-6));                      // cells per pixel
  vec2 e = min(fract(tc), 1.0 - fract(tc)) / fw;              // distance to the nearest cell edge, in pixels
  float grid = (1.0 - clamp(min(e.x, e.y) * 1.4, 0.0, 1.0)) * smoothstep(7.0, 16.0, 1.0 / max(fw.x, fw.y));
  col = mix(col, uGridCol, grid * 0.55);
  col = mix(col, uScene, uFade);
  col = mix(col, uSignal, uGlow * 0.78);
  gl_FragColor = vec4(col, 1.0);
}`;

function makeUnitBox() {   // x, z in [-0.5, 0.5], y in [0, 1]; group 0 = sides and bottom, group 1 = top (u along x, v along z)
  const p = [], uv = [], col = [], idx = [];
  const quad = (pts, shade, uvs = [0, 0, 1, 0, 1, 1, 0, 1]) => {
    const i = p.length / 3;
    for (const q of pts) { p.push(...q); col.push(shade, shade, shade); }
    uv.push(...uvs); idx.push(i, i + 1, i + 2, i, i + 2, i + 3);
  };
  const a = -0.5, b = 0.5;
  quad([[a, 0, b], [b, 0, b], [b, 1, b], [a, 1, b]], 1.0);
  quad([[b, 0, a], [a, 0, a], [a, 1, a], [b, 1, a]], 0.74);
  quad([[b, 0, b], [b, 0, a], [b, 1, a], [b, 1, b]], 0.84);
  quad([[a, 0, a], [a, 0, b], [a, 1, b], [a, 1, a]], 0.9);
  quad([[a, 0, a], [b, 0, a], [b, 0, b], [a, 0, b]], 0.62);
  quad([[a, 1, b], [b, 1, b], [b, 1, a], [a, 1, a]], 1.0, [0, 1, 1, 1, 1, 0, 0, 0]);
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
  g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2));
  g.setAttribute('color', new THREE.Float32BufferAttribute(col, 3));
  g.setIndex(idx); g.addGroup(0, 30, 0); g.addGroup(30, 6, 1);
  g.computeBoundingBox(); g.computeBoundingSphere();
  return g;
}
const unitBox = makeUnitBox();
const sideMat = new THREE.MeshBasicMaterial({ vertexColors: true, side: THREE.DoubleSide });
const edgeMat = new THREE.LineBasicMaterial({ vertexColors: true });
const flowMat = new THREE.LineBasicMaterial({ vertexColors: true, transparent: true, opacity: 0.9 });
const signalMat = new THREE.MeshBasicMaterial({ color: 0x00a888 });
const mutedMat = new THREE.MeshBasicMaterial({ color: 0x66717f });
const sphere = new THREE.SphereGeometry(1, 20, 14);
const packet = new THREE.Mesh(sphere, signalMat); packet.visible = false; scene.add(packet);
const haloMat = new THREE.SpriteMaterial({ transparent: true, depthTest: false, depthWrite: false });
const halo = new THREE.Sprite(haloMat); halo.visible = false; halo.renderOrder = 20; scene.add(halo);
function haloTexture(css) {   // a soft disc in the signal colour
  const c = document.createElement('canvas'); c.width = c.height = 96; const g = c.getContext('2d'), gr = g.createRadialGradient(48, 48, 2, 48, 48, 46), [r, gg, b] = hexRgb(css);
  gr.addColorStop(0, `rgba(${r},${gg},${b},0.95)`); gr.addColorStop(0.28, `rgba(${r},${gg},${b},0.6)`); gr.addColorStop(1, `rgba(${r},${gg},${b},0)`);
  g.fillStyle = gr; g.fillRect(0, 0, 96, 96); const t = new THREE.CanvasTexture(c); t.colorSpace = THREE.SRGBColorSpace; return t;
}
const loopDot = new THREE.Mesh(sphere, signalMat); loopDot.visible = false; scene.add(loopDot);
const tokBar = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), signalMat); tokBar.visible = false; scene.add(tokBar);
const loopLine = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: 0x00a888, transparent: true, opacity: 0.5, depthWrite: false }));
loopLine.visible = false; loopLine.frustumCulled = false; scene.add(loopLine);
// world units per pixel at a point: markers of the forward pass keep a readable size at any zoom
const perPixel = (p) => (2 * camera.position.distanceTo(p) * Math.tan(THREE.MathUtils.degToRad(camera.fov / 2))) / Math.max(1, stage.clientHeight);
const bars = Array.from({ length: 8 }, () => { const m = new THREE.Mesh(new THREE.BoxGeometry(1, 1, 1), mutedMat); m.visible = false; scene.add(m); return m; });

function topMaterial(rect) {
  return new THREE.ShaderMaterial({
    vertexShader: VERT, fragmentShader: FRAG, extensions: { derivatives: true },
    uniforms: { ...G, uRect: { value: new THREE.Vector4(...rect) }, uMagA: { value: new THREE.Vector4() }, uSgnA: { value: new THREE.Vector2() },
      uMagB: { value: new THREE.Vector4() }, uSgnB: { value: new THREE.Vector2() }, uRange: { value: new THREE.Vector2(0, 1) },
      uGlow: { value: 0 }, uFade: { value: 0 } },
  });
}

function disposeScene() {
  for (const o of [...world.children]) {
    world.remove(o);
    o.traverse((x) => { if (x.geometry && x.geometry !== unitBox && x.geometry !== sphere) x.geometry.dispose(); const ms = Array.isArray(x.material) ? x.material : [x.material]; for (const m of ms) if (m && (m.isShaderMaterial || (m.isMeshBasicMaterial && m !== sideMat && m.vertexColors))) m.dispose(); });
  }
  if (S.stripTex) S.stripTex.dispose();
  $('labels').textContent = '';
  S.slabs = []; S.pick = []; S.boxes = []; S.labels3d = []; S.floorY = []; S.hover = null; S.genLabels = [];
}

// The tower. Every floor: Q K V O | norm gain, residual strip, norm gain | gate up down. The token embedding lies
// underneath, folded into rows no wider than the tower; with tied embeddings the same slab returns on top.
function buildScene() {
  disposeScene();
  const L = S.layout, M = L.model, T = S.T, sx = D / M.d_model;
  S.slabs = T.map((t, i) => ({ t, i, meshes: [] }));
  const widthOf = (t) => (t.shape.length === 1 ? STRIP : (t.t ? t.shape[0] : t.shape[1]) * sx);
  const blocks = new Map(), top = [];
  T.forEach((t, i) => { if (t.layer == null) top.push(i); else { if (!blocks.has(t.layer)) blocks.set(t.layer, {}); blocks.get(t.layer)[t.label] = i; } });
  const layers = [...blocks.keys()].sort((a, b) => a - b), nL = layers.length;
  const pitch = 3.4 * S.spacing;
  S.pitch = pitch; S.hMax = Math.min(2.1, 0.58 * pitch);

  const LEFT = ['O', 'V', 'K', 'Q'], RIGHT = ['gate', 'up', 'down'], LSTRIP = ['norm (attn)', 'norm bias (attn)'], RSTRIP = ['norm (mlp)', 'norm bias (mlp)'];
  const known = new Set([...LEFT, ...RIGHT, ...LSTRIP, ...RSTRIP]);
  function floorPlan(b) {   // label -> {x: centre, w: width}; .left / .right = extent of the floor
    const plan = {};
    let x = -(STRIP / 2 + STRIP_GAP);
    for (const lab of LSTRIP) if (b[lab] != null) { plan[lab] = { x: x - STRIP / 2, w: STRIP }; x -= STRIP + STRIP_GAP; }
    x -= GAP;
    for (const lab of LEFT) if (b[lab] != null) { const w = widthOf(T[b[lab]]); plan[lab] = { x: x - w / 2, w }; x -= w + GAP; }
    plan.left = x + GAP;
    x = STRIP / 2 + STRIP_GAP;
    for (const lab of RSTRIP) if (b[lab] != null) { plan[lab] = { x: x + STRIP / 2, w: STRIP }; x += STRIP + STRIP_GAP; }
    x += GAP;
    for (const lab of [...RIGHT, ...Object.keys(b).filter((k) => !known.has(k))]) if (b[lab] != null) { const w = widthOf(T[b[lab]]); plan[lab] = { x: x + w / 2, w }; x += w + GAP; }
    plan.right = x - GAP;
    return plan;
  }
  const first = floorPlan(blocks.get(layers[0]) || {});
  const xl = Math.min(first.left, -6), xr = Math.max(first.right, 6), xc = (xl + xr) / 2, span = xr - xl;
  const yRes0 = 0.95 * pitch, yFloor = (k) => 1.9 * pitch + k * pitch, yFinal = yFloor(Math.max(0, nL - 1)) + pitch, yHead = yFinal + pitch;

  function addSlab(ti, x, y, z, w, rect, extra = {}) {
    const mat = topMaterial(rect);
    if (extra.tied) mat.uniforms.uFade.value = 0.28;
    const side = S.slabs[ti].side || (S.slabs[ti].side = sideMat.clone());   // one wall colour per tensor: its update size
    const m = new THREE.Mesh(unitBox, [side, mat]);
    m.position.set(x, y, z); m.scale.set(w, BASE_H, D);
    m.userData = { ti, rect, top: mat, box: S.boxes.length, ...extra };
    world.add(m); S.slabs[ti].meshes.push(m); S.pick.push(m); S.boxes.push(m);
    return m;
  }
  function addFolded(ti, y, extra) {   // a vocabulary-sized matrix in n rows; row k holds the k-th n-th of the token ids
    const t = T[ti], w = widthOf(t), n = Math.max(1, Math.ceil(w / (span * 1.04))), fw = w / n;
    for (let k = 0; k < n; k++) addSlab(ti, xc, y, (k - (n - 1) / 2) * (D + GAP), fw, [t.x + (k * t.w) / n, t.y, t.w / n, t.h], { fold: k, folds: n, ...extra });
    return { ti, y, n, fw, x: xc, depth: n * D + (n - 1) * GAP };
  }
  const strip = (ti, x, y) => addSlab(ti, x, y, 0, STRIP, [T[ti].x, T[ti].y, T[ti].w, T[ti].h]);

  // floors
  const plans = [];
  layers.forEach((layer, k) => {
    const b = blocks.get(layer), plan = floorPlan(b), y = yFloor(k);
    for (const lab of Object.keys(b)) {
      const p = plan[lab]; if (!p) continue;
      if (T[b[lab]].shape.length === 1) strip(b[lab], p.x, y); else addSlab(b[lab], p.x, y, 0, p.w, [T[b[lab]].x, T[b[lab]].y, T[b[lab]].w, T[b[lab]].h]);
    }
    plans.push({ layer, y, plan, b }); S.floorY.push(y);
  });
  S.floors = plans;

  // below and above
  S.emb = null; S.head = null; let frontZ = D / 2;
  const finals = [];
  for (const i of top) {
    const t = T[i];
    if (t.label === 'token embedding') S.emb = addFolded(i, 0);
    else if (t.label === 'LM head') S.head = addFolded(i, yHead);
    else if (t.group === 'norm') finals.push(i);
  }
  if (S.emb) frontZ = Math.max(frontZ, S.emb.depth / 2);
  for (const i of top) {   // anything else outside the blocks (learned positions): a slab in front of the embedding
    const t = T[i];
    if (t.label === 'token embedding' || t.label === 'LM head' || t.group === 'norm') continue;
    const w = widthOf(t); addSlab(i, xc, 0, frontZ + GAP + D / 2, w, [t.x, t.y, t.w, t.h]); frontZ += GAP + D;
  }
  if (!S.head && M.tie_embeddings && S.emb) S.head = { ...addFolded(S.emb.ti, yHead, { tied: true }), tied: true };
  finals.forEach((i, k) => strip(i, -(k + 1) * (STRIP + STRIP_GAP), yFinal));
  S.finalIdx = finals;

  // the residual stream: one strip per level (after the embedding, after every block, after the final norm)
  const levels = [yRes0, ...S.floorY, yFinal];
  S.levels = levels; S.cells = 64;
  S.stripData = new Uint8Array(S.cells * levels.length * 4);
  S.stripTex = dataTexture(S.stripData, S.cells, levels.length, true); S.stripTex.colorSpace = THREE.SRGBColorSpace;
  { const p = [], uv = [], idx = [];
    levels.forEach((y, k) => {
      const i = p.length / 3, v = (k + 0.5) / levels.length, yy = y + BASE_H + 0.02;
      p.push(-STRIP / 2, yy, D / 2, STRIP / 2, yy, D / 2, STRIP / 2, yy, -D / 2, -STRIP / 2, yy, -D / 2);
      uv.push(1, v, 1, v, 0, v, 0, v); idx.push(i, i + 1, i + 2, i, i + 2, i + 3);
      S.boxes.push({ position: new THREE.Vector3(0, y, 0), scale: new THREE.Vector3(STRIP, BASE_H, D), socket: true });
    });
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3)); g.setAttribute('uv', new THREE.Float32BufferAttribute(uv, 2)); g.setIndex(idx);
    world.add(new THREE.Mesh(g, new THREE.MeshBasicMaterial({ map: S.stripTex, transparent: true, depthWrite: false, side: THREE.DoubleSide }))); }

  // outlines of all boxes in one geometry
  S.edgeGeo = new THREE.BufferGeometry();
  S.edgeGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(S.boxes.length * 72), 3));
  S.edgeGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(S.boxes.length * 72), 3));
  const edges = new THREE.LineSegments(S.edgeGeo, edgeMat); edges.frustumCulled = false; world.add(edges);

  // data flow: who reads the residual stream and who writes to it
  const seg = [], ranges = new Map();
  const line = (key, pts) => { const r = ranges.get(key) || [seg.length / 3, 0]; for (let i = 0; i + 1 < pts.length; i++) { seg.push(...pts[i], ...pts[i + 1]); r[1] += 2; } ranges.set(key, r); };
  const zF = D / 2 + 0.6, zB = -D / 2 - 0.6, zB2 = -D / 2 - 1.15;
  plans.forEach(({ y, plan }, k) => {
    const yy = y + 0.05, c = (lab) => plan[lab] && plan[lab].x;
    const reads = (key, labs, n) => {   // from the spine along the front edge into each matrix
      const xs = labs.map(c).filter((v) => v != null); if (!xs.length) return;
      const far = xs.reduce((a, b) => (Math.abs(b) > Math.abs(a) ? b : a));
      line(key, [[0, yy, D / 2], [0, yy, zF], [far, yy, zF]]);
      for (const x of [c(n), ...xs]) if (x != null) line(key, [[x, yy, zF], [x, yy, D / 2]]);
    };
    const mixes = (key, from, to) => {   // along the back edge from the inputs of the operation to its output matrix
      const xs = from.map(c).filter((v) => v != null), xt = c(to); if (!xs.length || xt == null) return;
      const far = xs.reduce((a, b) => (Math.abs(b - xt) > Math.abs(a - xt) ? b : a));
      line(key, [[far, yy, zB], [xt, yy, zB], [xt, yy, -D / 2]]);
      for (const x of xs) line(key, [[x, yy, -D / 2], [x, yy, zB]]);
    };
    const writes = (key, lab) => { const x = c(lab); if (x == null) return; const w = plan[lab].w, xe = x + (x < 0 ? 1 : -1) * Math.min(w / 2 - 0.2, 1.2); line(key, [[xe, yy, -D / 2], [xe, yy, zB2], [0, yy, zB2], [0, yy, -D / 2]]); };
    reads(k + ':ar', ['Q', 'K', 'V'], 'norm (attn)'); mixes(k + ':am', ['Q', 'K', 'V'], 'O'); writes(k + ':aw', 'O');
    reads(k + ':mr', plan.gate ? ['gate', 'up'] : ['up'], 'norm (mlp)'); mixes(k + ':mm', plan.gate ? ['gate', 'up'] : ['up'], 'down'); writes(k + ':mw', 'down');
  });
  line('spine', [[0, BASE_H, 0], [0, yHead, 0]]);
  S.flowGeo = new THREE.BufferGeometry();
  S.flowGeo.setAttribute('position', new THREE.Float32BufferAttribute(seg, 3));
  S.flowGeo.setAttribute('color', new THREE.BufferAttribute(new Float32Array(seg.length), 3));
  S.flowRanges = ranges; S.flowLit = new Set();
  S.flowLines = new THREE.LineSegments(S.flowGeo, flowMat); S.flowLines.frustumCulled = false; S.flowLines.visible = S.flow; world.add(S.flowLines);

  // labels, the most important first: placeLabels() drops a label that would cover an earlier one
  const label = (text, x, y, z, cls, align = 'c', more = {}) => { const e = el('span', cls, text); $('labels').appendChild(e); const o = { el: e, p: new THREE.Vector3(x, y, z), align, ...more }; S.labels3d.push(o); return o; };
  S.genLabels = Array.from({ length: 9 }, () => { const o = label('', 0, 0, 0, 'tok', 'c', { always: true, hidden: true }); return o; });
  const numbers = () => { const rank = (k) => (k === 0 ? 0 : k % 8 === 0 ? 1 : k % 4 === 0 ? 2 : k % 2 === 0 ? 3 : 4);
    plans.map((p, k) => [rank(k), k, p]).sort((a, b) => a[0] - b[0] || a[1] - b[1]).forEach(([, k, { layer, y }]) => label(k === 0 ? `block ${layer}` : String(layer), xl - 1.0, y + 0.3, D / 2, '', 'r')); };
  if (plans.length) {
    const { plan, y } = plans[0], lastY = plans[plans.length - 1].y;
    const lx = [...LEFT].map((l) => plan[l]).filter(Boolean), rx = [...RIGHT].map((l) => plan[l]).filter(Boolean);
    const mid = (a) => (Math.min(...a.map((p) => p.x - p.w / 2)) + Math.max(...a.map((p) => p.x + p.w / 2))) / 2;
    // column heads float above the tower, over the columns they name
    for (const lab of ['Q', 'O', 'gate', 'up', 'down', 'K', 'V']) if (plan[lab]) label(lab, plan[lab].x, yHead + 1.2 * pitch, 0, 'col');
    if (lx.length) label('attention', mid(lx), yHead + 2.5 * pitch, 0, 'cap');
    if (rx.length) label(M.activation === 'swiglu' ? 'MLP (SwiGLU)' : 'MLP', mid(rx), yHead + 2.5 * pitch, 0, 'cap');
    label('residual stream', 1.2 * STRIP, yRes0 + 0.3, D / 2, 'cap', 'l');
  }
  if (S.emb) label(`token embedding, ${int(M.vocab_size)} × ${int(M.d_model)}`, S.emb.x - S.emb.fw / 2 - 1.0, 0.3, 0, 'cap', 'r');
  if (S.head) label(S.head.tied ? 'output head, tied to the embedding' : 'output head', S.head.x - S.head.fw / 2 - 1.0, yHead + 0.3, 0, 'cap', 'r');
  numbers();

  const half = S.emb ? S.emb.fw / 2 : 0, depth = Math.max(D, S.emb ? S.emb.depth : D);
  S.bounds = { x0: Math.min(xl, xc - half) - 9, x1: Math.max(xr, xc + half) + 2, y0: -1, y1: yHead + 3.0 * pitch, depth };
  S.geo = { xl, xr, xc, yRes0, yFinal, yHead, yFloor, zFront: Math.max(depth / 2, frontZ) };
  applyTheme(true);
  S.view = null; pool[0].rec = pool[1].rec = null;
}

const CORNER = [[0, 0, 0], [1, 0, 0], [1, 0, 1], [0, 0, 1], [0, 1, 0], [1, 1, 0], [1, 1, 1], [0, 1, 1]];
const EDGES = [0, 1, 1, 2, 2, 3, 3, 0, 4, 5, 5, 6, 6, 7, 7, 4, 0, 4, 1, 5, 2, 6, 3, 7];
function updateEdges() {
  const pos = S.edgeGeo.attributes.position.array; let o = 0;
  for (const m of S.boxes) {
    const x0 = m.position.x - m.scale.x / 2, y0 = m.position.y, z0 = m.position.z - m.scale.z / 2, sx = m.scale.x, sy = m.scale.y, sz = m.scale.z;
    for (let e = 0; e < 24; e++) { const c = CORNER[EDGES[e]]; pos[o++] = x0 + c[0] * sx; pos[o++] = y0 + c[1] * sy; pos[o++] = z0 + c[2] * sz; }
  }
  S.edgeGeo.attributes.position.needsUpdate = true;
}
function paintEdges() {   // default outline, the hovered / pinned slab in ink, slabs lit by the forward pass in the signal colour
  const col = S.edgeGeo.attributes.color.array, c = S.css, hi = new Set();
  for (const s of [S.hover, S.pinned]) if (s != null) for (const m of S.slabs[s].meshes) hi.add(m.userData.box);
  S.boxes.forEach((m, k) => {
    const g = m.userData && m.userData.top ? m.userData.top.uniforms.uGlow.value : 0;
    const base = m.socket ? c.axis3 : c.edge3, v = hi.has(k) ? c.inkLin : base;
    for (let e = 0; e < 24; e++) { const o = (k * 24 + e) * 3; col[o] = lerp(v[0], c.signal3[0], g); col[o + 1] = lerp(v[1], c.signal3[1], g); col[o + 2] = lerp(v[2], c.signal3[2], g); }
  });
  S.edgeGeo.attributes.color.needsUpdate = true;
}
function paintFlow() {
  const col = S.flowGeo.attributes.color.array, a = S.css.axis3;
  for (let i = 0; i < col.length; i += 3) { col[i] = a[0]; col[i + 1] = a[1]; col[i + 2] = a[2]; }
  S.flowGeo.attributes.color.needsUpdate = true; S.flowLit.clear();
}
function lightFlow(key, amount) {
  const r = S.flowRanges.get(key); if (!r) return;
  const col = S.flowGeo.attributes.color.array, a = S.css.axis3, s = S.css.signal3;
  for (let i = r[0]; i < r[0] + r[1]; i++) { col[i * 3] = lerp(a[0], s[0], amount); col[i * 3 + 1] = lerp(a[1], s[1], amount); col[i * 3 + 2] = lerp(a[2], s[2], amount); }
  S.flowGeo.attributes.color.needsUpdate = true;
  if (amount > 0) S.flowLit.add(key); else S.flowLit.delete(key);
}

// ---- theme -------------------------------------------------------------------------------------------------
function currentTheme() {
  const t = document.documentElement.dataset.theme;
  return t === 'dark' || t === 'light' ? t : (matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');
}
function applyTheme(force) {
  const theme = currentTheme();
  if (!force && theme === S.theme && S.lut) return;
  S.theme = theme; S.lut = makeLuts(theme);
  const lin = (name) => { const c = new THREE.Color(cssVar(name)); return [c.r, c.g, c.b]; };            // for vertex colours (linear)
  const raw = (name) => new THREE.Vector3(...hexRgb(cssVar(name)).map((v) => v / 255));                  // for the slab shader (sRGB as is)
  S.css = { ink: cssVar('--ink'), ink2: cssVar('--ink-2'), ink3: cssVar('--ink-3'), hair: cssVar('--hair'), axis: cssVar('--axis'), panel: cssVar('--panel'),
    weights: cssVar('--weights'), updates: cssVar('--updates'), signal: cssVar('--signal'),
    edge3: lin('--edge'), inkLin: lin('--ink'), axis3: lin('--axis'), signal3: lin('--signal') };
  scene.background = new THREE.Color(cssVar('--scene'));
  sideMat.color.set(cssVar('--slab-side')); signalMat.color.set(cssVar('--signal')); mutedMat.color.set(cssVar('--ink-3')); loopLine.material.color.set(cssVar('--signal'));
  if (haloMat.map) haloMat.map.dispose(); haloMat.map = haloTexture(cssVar('--signal')); haloMat.needsUpdate = true;
  G.uSignal.value.copy(raw('--signal')); G.uNoData.value.copy(raw('--no-data')); G.uGridCol.value.copy(raw('--scene')); G.uScene.value.copy(raw('--scene'));
  for (const k of ['w', 'u', 'd']) { if (S.lutTex && S.lutTex[k]) S.lutTex[k].dispose(); }
  S.lutTex = { w: dataTexture(S.lut.w, 256, 1), u: dataTexture(S.lut.u, 256, 1), d: dataTexture(S.lut.d, 256, 1) };
  for (const k of ['w', 'u', 'd']) { S.lutTex[k].magFilter = THREE.LinearFilter; S.lutTex[k].needsUpdate = true; }
  G.tLut.value = S.lutTex[lutKey(S.mode)];
  $('theme').textContent = theme === 'dark' ? 'Switch to light' : 'Switch to dark';
  if (S.edgeGeo) { paintEdges(); paintFlow(); }
  if (S.gen) repaintStrips();
  chartDirty = true; refreshView(); chartOverlay(); S.dirty = true;
}

// ---- camera ------------------------------------------------------------------------------------------------
let camFly = null;
function flyTo(target, position, ms = 520) {
  if (reducedMotion || ms <= 0) { controls.target.copy(target); camera.position.copy(position); controls.update(); S.dirty = true; return; }
  const from = { t: controls.target.clone(), c: camera.position.clone() }, t0 = performance.now();
  camFly = (now) => {
    const k = Math.min(1, (now - t0) / ms), e = 1 - Math.pow(1 - k, 3);
    controls.target.lerpVectors(from.t, target, e); camera.position.lerpVectors(from.c, position, e);
    if (k >= 1) camFly = null; S.dirty = true;
  };
}
function fitCamera(animate) {
  const b = S.bounds; if (!b) return;
  const W = b.x1 - b.x0, H = b.y1 - b.y0, az = THREE.MathUtils.degToRad(27), elv = THREE.MathUtils.degToRad(24), f = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2));
  const effW = W * Math.cos(az) + b.depth * Math.sin(az), effH = H * Math.cos(elv) + (W * Math.sin(az) + b.depth) * Math.sin(elv);
  const dist = Math.max(effH / (2 * f), effW / (2 * f * camera.aspect)) * 1.04;
  const target = new THREE.Vector3((b.x0 + b.x1) / 2, (b.y0 + b.y1) / 2, 0);
  const spare = stage.clientWidth - (effW / (2 * dist * f)) * stage.clientHeight;          // pixels left over beside the model
  const shift = Math.min(150, Math.max(0, spare / 2 - 12)) * (2 * dist * f) / stage.clientHeight;   // keep clear of the legend on the left
  target.x -= shift * Math.cos(az); target.z += shift * Math.sin(az);
  const position = target.clone().add(new THREE.Vector3(dist * Math.cos(elv) * Math.sin(az), dist * Math.sin(elv), dist * Math.cos(elv) * Math.cos(az)));
  camera.near = Math.max(0.5, dist / 400); camera.far = dist * 12; camera.updateProjectionMatrix();
  controls.minDistance = 4; controls.maxDistance = dist * 4;
  flyTo(target, position, animate ? 520 : 0);
}
function focusSlab(i) {
  const ms = S.slabs[i].meshes, box = new THREE.Box3();
  for (const m of ms.filter((x) => !x.userData.tied).concat(ms.length && ms.every((x) => x.userData.tied) ? ms : [])) box.expandByObject(m);
  const c = box.getCenter(new THREE.Vector3()), size = box.getSize(new THREE.Vector3()), r = Math.max(size.x, size.z * 1.6, 6);
  const f = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)), dist = (r / (2 * f * Math.min(1.5, camera.aspect))) * 1.5;
  flyTo(c, c.clone().add(new THREE.Vector3(dist * 0.18, dist * 0.52, dist * 0.84)));
}
function resize() {
  const w = Math.max(1, stage.clientWidth), h = Math.max(1, stage.clientHeight);
  renderer.setSize(w, h, false); camera.aspect = w / h; camera.updateProjectionMatrix(); S.dirty = true;
}
new ResizeObserver(resize).observe(stage);

function placeLabels() {   // project the anchors; where labels would collide the more important one stays
  const w = stage.clientWidth, h = stage.clientHeight, v = new THREE.Vector3(), placed = [];
  for (const L of S.labels3d) {
    let show = (S.labels || L.always) && !L.hidden;
    if (show) { v.copy(L.p).project(camera); show = v.z > -1 && v.z < 1 && Math.abs(v.x) < 1.2 && Math.abs(v.y) < 1.2; }
    if (show) {
      if (L.text !== L.el.textContent || !L.w) { L.text = L.el.textContent; L.el.style.display = ''; L.w = L.el.offsetWidth; L.h = L.el.offsetHeight; L.shown = true; }
      const x = (v.x * 0.5 + 0.5) * w, y = (-v.y * 0.5 + 0.5) * h;
      let x0 = L.align === 'r' ? x - L.w : L.align === 'l' ? x : x - L.w / 2;
      if (L.always) x0 = clamp(x0, 2, Math.max(2, w - L.w - 2)); else show = x0 >= 2 && x0 + L.w <= w - 2;   // never cut by the edge
      const r = [x0 - 3, y - L.h / 2 - 1, x0 + L.w + 3, y + L.h / 2 + 1];
      show = show && !placed.some((q) => r[0] < q[2] && r[2] > q[0] && r[1] < q[3] && r[3] > q[1]);
      if (show) { placed.push(r); L.el.style.transform = `translate(${x0.toFixed(1)}px,${(y - L.h / 2).toFixed(1)}px)`; }
    }
    if (show !== L.shown) { L.el.style.display = show ? '' : 'none'; L.shown = show; }
  }
}

// ---------------------------------------------------------------------------------------------------------------
// showing a position of the timeline: two atlases, a blend, colour ranges, slab heights
// ---------------------------------------------------------------------------------------------------------------
function bindTextures(a, b) {
  const [W, H] = S.layout.atlas;
  const put = (slot, rec) => {
    if (slot.tex === blank || slot.tex.image.width !== W || slot.tex.image.height !== H) { if (slot.tex !== blank) slot.tex.dispose(); slot.tex = dataTexture(rec.atlas, W, H); }
    else { slot.tex.image = { data: rec.atlas, width: W, height: H }; slot.tex.needsUpdate = true; }
    slot.rec = rec;
  };
  let ta = pool.find((s) => s.rec === a), tb = pool.find((s) => s.rec === b);
  if (a === b) { if (!ta) { ta = pool[0]; put(ta, a); } tb = ta; }
  else { if (!ta) { ta = pool.find((s) => s !== tb); put(ta, a); } if (!tb) { tb = pool.find((s) => s !== ta); put(tb, b); } }
  G.tA.value = ta.tex; G.tB.value = tb.tex; G.uAtlas.value.set(W, H);
  for (const s of S.slabs) {
    const qa = a.header.tensors[s.i].q, qb = b.header.tensors[s.i].q;
    for (const m of s.meshes) {
      const u = m.userData.top.uniforms;
      u.uMagA.value.set(qa[0], qa[1] - qa[0], qa[3], qa[4] - qa[3]); u.uSgnA.value.set(qa[2], qa[5]);
      u.uMagB.value.set(qb[0], qb[1] - qb[0], qb[3], qb[4] - qb[3]); u.uSgnB.value.set(qb[2], qb[5]);
    }
  }
}

function applyPos() {
  const n = S.frames.length; if (!n || !S.slabs.length) return;
  S.pos = clamp(S.pos, 0, n - 1);
  const iA = Math.min(n - 1, Math.floor(S.pos)), iB = Math.min(n - 1, iA + 1);
  for (const k of [iA, iB, iB + 1, iB + 2, iA - 1]) loadFrame(k);
  const a = ready(iA), b = ready(iB);
  if (a && b) {
    if (!S.view || S.view.a !== a || S.view.b !== b) bindTextures(a, b);
    S.view = { a, b, iA, iB, m: iB === iA ? 0 : S.pos - iA };
    if (!$('status').classList.contains('err')) status('');
    refreshView(); onFrameChange();
  } else if (!S.view) status(`Loading step ${int(S.frames[iA].step)} …`);
  updateReadouts(); chartOverlay();
}

function rangeOf(i, v) {   // colour range [lo, hi] of tensor i for the current colour and scale
  const A = S.frames[v.iA], B = S.frames[v.iB], k = i * 6, R = S.R, mat = S.isMat[i], sc = S.scale === 'global' && !mat ? 'frame' : S.scale;
  const fa = A.hasDelta ? A : B, fb = B.hasDelta ? B : A, md = !A.hasDelta ? 1 : !B.hasDelta ? 0 : v.md;
  switch (S.mode) {
    case 'w': return sc === 'run' ? [R.wlo[i], R.whi[i]] : sc === 'global' ? [lerp(A.g.wlo, B.g.wlo, v.m), lerp(A.g.whi, B.g.whi, v.m)] : [lerp(A.disp[k], B.disp[k], v.m), lerp(A.disp[k + 1], B.disp[k + 1], v.m)];
    case 'ws': { const h = sc === 'run' ? R.wm[i] : sc === 'global' ? lerp(A.g.wm, B.g.wm, v.m) : lerp(A.disp[k + 2], B.disp[k + 2], v.m); return [-h, h]; }
    case 'u': return sc === 'run' ? [0, R.dhi[i]] : sc === 'global' ? [0, lerp(fa.g.dhi, fb.g.dhi, md)] : [lerp(fa.disp[k + 3], fb.disp[k + 3], md), lerp(fa.disp[k + 4], fb.disp[k + 4], md)];
    case 'us': { const h = sc === 'run' ? R.dm[i] : sc === 'global' ? lerp(fa.g.dm, fb.g.dm, md) : lerp(fa.disp[k + 5], fb.disp[k + 5], md); return [-h, h]; }
    default: return [0, sc === 'run' ? R.relhi[i] : sc === 'global' ? lerp(fa.g.relhi, fb.g.relhi, md) : lerp(fa.disp[k + 4] / (fa.rms[i] || 1e-30), fb.disp[k + 4] / (fb.rms[i] || 1e-30), md)];
  }
}
const relAt = (i, v) => { const A = S.frames[v.iA], B = S.frames[v.iB]; return lerp(A.rel ? A.rel[i] : 0, B.rel ? B.rel[i] : 0, A.rel ? (B.rel ? v.md : 0) : v.md); };

function refreshView() {
  const v = S.view; if (!v || !S.slabs.length) return;
  v.md = smooth(0, 0.35, v.m);
  const A = S.frames[v.iA], B = S.frames[v.iB];
  G.uMode.value = ['w', 'ws', 'u', 'us', 'rel'].indexOf(S.mode); G.uMix.value = v.m; G.uMixD.value = v.md;
  G.uHas.value.set(A.hasDelta ? 1 : 0, B.hasDelta ? 1 : 0); G.tLut.value = S.lutTex[lutKey(S.mode)];
  const wall = new THREE.Color(), lutU = S.lut.u;
  for (const s of S.slabs) {
    const r = rangeOf(s.i, v); S.ranges[s.i] = r;
    const t = S.heights ? Math.sqrt(clamp(relAt(s.i, v) / S.relRef, 0, 1)) : 0, h = BASE_H + S.hMax * t;   // height and wall colour: the update size
    if (S.heights && t > 0) { const k = Math.round(t * 255) * 4; wall.setRGB(lutU[k] / 255, lutU[k + 1] / 255, lutU[k + 2] / 255, THREE.SRGBColorSpace); } else wall.copy(sideMat.color);
    (s.wall || (s.wall = new THREE.Color())).copy(wall); s.side.color.copy(wall).lerp(signalMat.color, 0.85 * s.meshes[0].userData.top.uniforms.uGlow.value);
    for (const m of s.meshes) { m.userData.top.uniforms.uRange.value.set(r[0], r[1]); m.scale.y = h; }
  }
  updateEdges(); updateLegend(); S.dirty = true;
  if (S.pinned != null || S.hover != null) infoDirty = true;
}

// ---------------------------------------------------------------------------------------------------------------
// timeline: playing, seeking, following a run that is still training
// ---------------------------------------------------------------------------------------------------------------
const stepAt = (pos) => { const n = S.frames.length; if (!n) return 0; const i = clamp(Math.floor(pos), 0, n - 1), j = Math.min(n - 1, i + 1); return lerp(S.frames[i].step, S.frames[j].step, pos - i); };
function posOfStep(step) {
  const f = S.frames, n = f.length; if (!n || step <= f[0].step) return 0; if (step >= f[n - 1].step) return n - 1;
  let lo = 0, hi = n - 1; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (f[mid].step <= step) lo = mid; else hi = mid; }
  return lo + (step - f[lo].step) / (f[hi].step - f[lo].step);
}
function setPlaying(on) {
  if (on && S.frames.length < 2) on = false;
  if (on && S.pos >= S.frames.length - 1) S.pos = 0;
  S.playing = on; S.anim = null;
  $('play').textContent = on ? '❚❚' : '▶'; $('play').setAttribute('aria-label', on ? 'Pause the run' : 'Play the run');
  if (on) pauseGen();
}
function seek(pos, seconds = 0) {
  pos = clamp(pos, 0, Math.max(0, S.frames.length - 1));
  if (seconds > 0 && !reducedMotion) S.anim = { from: S.pos, to: pos, t: 0, dur: seconds }; else { S.anim = null; S.pos = pos; applyPos(); }
}
function tickTimeline(dt) {
  const n = S.frames.length; if (!n) return;
  if (S.anim) {
    const a = S.anim; a.t += dt / a.dur;
    S.pos = lerp(a.from, a.to, smooth(0, 1, a.t)); if (a.t >= 1) { S.pos = a.to; S.anim = null; }
    applyPos(); return;
  }
  if (!S.playing) return;
  let p = S.pos + dt * S.perSec;
  if (p >= n - 1) { if (S.loop) p = 0; else { p = n - 1; setPlaying(false); } }
  const i = Math.floor(p), j = Math.min(n - 1, i + 1);
  if (!ready(i) || !ready(j)) { loadFrame(i); loadFrame(j); return; }   // wait for the next frame instead of skipping it
  S.pos = p; applyPos();
}

function nearest(arr, x) {   // index of the value in a sorted array closest to x
  if (!arr || !arr.length) return -1;
  let lo = 0, hi = arr.length - 1; while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (arr[mid] <= x) lo = mid; else hi = mid; }
  return Math.abs(arr[hi] - x) < Math.abs(arr[lo] - x) ? hi : lo;
}
function metricsAt(step) {
  const m = S.metrics || {}, i = nearest(m.step, step), j = nearest(m.val_step, step);
  return { loss: i >= 0 ? m.loss[i] : null, lr: i >= 0 ? m.lr[i] : null, gnorm: i >= 0 ? m.gnorm[i] : null, lossStep: i >= 0 ? m.step[i] : null,
    val: j >= 0 ? m.val_loss[j] : null, valStep: j >= 0 ? m.val_step[j] : null };
}
function updateReadouts() {
  const n = S.frames.length; if (!n) return;
  const step = stepAt(S.pos), total = S.index.total_steps, mt = metricsAt(step), tps = S.index.tokens_per_step;
  const head = `Step ${int(step)}`, line = $('stepline');
  if (line._t !== head) { line._t = head; line.textContent = head; if (total) line.appendChild(el('small', '', `of ${int(total)}`)); }
  const facts = [['Tokens seen', tps ? big(step * tps) : '–'], ['Validation loss', mt.val != null ? mt.val.toFixed(3) : '–'], ['Train loss', mt.loss != null ? mt.loss.toFixed(3) : '–'],
    ['Learning rate', mt.lr != null ? mt.lr.toExponential(1) : '–'], ['Gradient norm', mt.gnorm != null ? mt.gnorm.toFixed(2) : '–'],
    ['Update, median', (() => { const f = S.frames[Math.round(S.pos)]; return f && f.median != null ? pct(f.median) : '–'; })()]];
  const dl = $('facts'), key = facts.map((f) => f[1]).join('|');
  if (dl._k === key) return; dl._k = key; dl.textContent = '';
  for (const [k, v] of facts) { const d = el('div'); d.appendChild(el('dt', '', k)); d.appendChild(el('dd', '', v)); dl.appendChild(d); }
}

async function refreshIndex(first) {   // (re)read the run's frames; with Follow, play forward to a new checkpoint
  const run = S.run, idx = await S.src.timeline(run);
  if (S.run !== run) return;
  const before = S.frames.length ? S.frames[S.frames.length - 1].step : null, atEnd = S.pos >= S.frames.length - 1 - 1e-6, here = stepAt(S.pos);
  const changedLayout = !S.layout || JSON.stringify(S.layout.atlas) !== JSON.stringify(idx.layout.atlas) || S.layout.tensors.length !== idx.layout.tensors.length;
  const same = !first && !changedLayout && idx.frames.length === S.frames.length && (S.index.pending || []).join() === (idx.pending || []).join();
  S.index = idx;
  if (same) return;
  const prep = prepIndex(idx);
  S.layout = idx.layout; S.T = idx.layout.tensors; S.frames = prep.frames; S.R = prep.R; S.relRef = prep.relRef; S.blockMax = prep.blockMax; S.isMat = prep.isMat;
  if (first || changedLayout) { S.cache.clear(); buildScene(); fitCamera(false); S.pos = S.frames.length - 1; S.pinned = null; showInfo(); setupPrompt(); }
  else S.pos = posOfStep(here);
  try { S.metrics = await S.src.metrics(run); } catch (e) { S.metrics = S.metrics || {}; }
  chartDirty = true; buildTable();
  const last = S.frames.length ? S.frames[S.frames.length - 1].step : null;
  if (!first && S.follow && atEnd && last !== before && !S.playing && !(S.gen && S.gen.playing)) {   // the new update arrives
    applyPos(); await loadFrame(S.frames.length - 1);
    if (S.run === run) seek(S.frames.length - 1, 2.4);
  } else applyPos();
}

// ---------------------------------------------------------------------------------------------------------------
// the dock: loss, learning rate and update size per block over the steps (one x axis, one chart per measure)
// ---------------------------------------------------------------------------------------------------------------
let chartDirty = true, chartStatic = null, chartG = null, chartHover = null;
function niceTicks(lo, hi, want = 3) {
  const span = hi - lo || 1, raw = span / want, mag = Math.pow(10, Math.floor(Math.log10(raw))), f = raw / mag, stepv = (f < 1.5 ? 1 : f < 3.5 ? 2 : f < 7.5 ? 5 : 10) * mag;
  const out = []; for (let v = Math.ceil(lo / stepv) * stepv; v <= hi + 1e-9; v += stepv) out.push(+v.toFixed(10)); return out;
}
const compact = (v) => (v >= 1e9 ? (v / 1e9).toFixed(v % 1e9 ? 1 : 0) + 'B' : v >= 1e6 ? (v / 1e6).toFixed(v % 1e6 ? 1 : 0) + 'M' : v >= 1e4 ? (v / 1e3).toFixed(v % 1e3 ? 1 : 0) + 'K' : int(v));
function chartGeom() {
  const wrap = $('chartwrap'), w = wrap.clientWidth, h = wrap.clientHeight, slim = document.body.classList.contains('slim');
  const m = S.metrics || {}, nL = S.layout ? S.layout.model.n_layers : 0, last = S.frames.length ? S.frames[S.frames.length - 1].step : 0;
  const xMax = Math.max(1, S.index && S.index.total_steps || 0, last, m.step && m.step.length ? m.step[m.step.length - 1] : 0);
  const gl = slim ? 12 : 136, gr = 14, pw = Math.max(40, w - gl - gr), axisH = 17;
  const rh = slim ? 0 : clamp(Math.floor((48 / Math.max(1, nL)) * 2) / 2, 1, 5), heatH = Math.round(rh * nL), embH = slim ? 0 : 4, lrH = slim ? 0 : 15;
  const lossTop = 5, lossH = Math.max(14, h - axisH - lossTop - (slim ? 0 : heatH + embH + 3 + lrH + 16));
  const lrTop = lossTop + lossH + 8, heatTop = lrTop + lrH + 8, embTop = heatTop + heatH + 3, base = slim ? lossTop + lossH : embTop + embH;
  return { w, h, slim, gl, gr, pw, xMax, lossTop, lossH, lrTop, lrH, heatTop, heatH, rh, embTop, embH, base, nL, X: (s) => gl + (s / xMax) * pw };
}
function drawChartStatic() {
  const g0 = chartGeom(); chartG = g0;
  const dpr = Math.min(2, window.devicePixelRatio || 1), c = chartStatic || (chartStatic = document.createElement('canvas'));
  c.width = Math.max(1, Math.round(g0.w * dpr)); c.height = Math.max(1, Math.round(g0.h * dpr));
  const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, g0.w, g0.h);
  const css = S.css, m = S.metrics || {}, { X, gl, pw } = g0;
  g.font = `11.5px ${cssVar('--font')}`; g.textBaseline = 'middle'; g.lineJoin = 'round'; g.lineCap = 'round';
  const text = (s, x, y, align = 'left', color = css.ink2) => { g.fillStyle = color; g.textAlign = align; g.fillText(s, x, y); };
  const hline = (y, color = css.hair) => { g.strokeStyle = color; g.lineWidth = 1; g.beginPath(); g.moveTo(gl, Math.round(y) + 0.5); g.lineTo(gl + pw, Math.round(y) + 0.5); g.stroke(); };

  // loss: validation is the line to read, train is its context
  const all = [...(m.loss || []), ...(m.val_loss || [])];
  if (all.length) {
    const sorted = [...(m.loss && m.loss.length ? m.loss : all)].sort((a, b) => a - b), lo0 = Math.min(...all);
    const hi0 = sorted.length > 20 ? sorted[Math.floor(0.97 * (sorted.length - 1))] : sorted[sorted.length - 1];
    const pad = Math.max(1e-6, (hi0 - lo0) * 0.08), lo = lo0 - pad, hi = hi0 + pad, Y = (v) => g0.lossTop + (1 - (v - lo) / (hi - lo)) * g0.lossH;
    g0.lossY = Y; g0.lossRange = [lo, hi];
    if (!g0.slim) for (const t of niceTicks(lo0, hi0, g0.lossH > 60 ? 3 : 2)) { hline(Y(t)); text(String(+t.toFixed(3)), gl - 7, Y(t), 'right'); }
    g.save(); g.beginPath(); g.rect(gl, g0.lossTop - 2, pw, g0.lossH + 4); g.clip();
    const path = (xs, ys) => { g.beginPath(); for (let i = 0; i < xs.length; i++) { const x = X(xs[i]), y = Y(ys[i]); if (i) g.lineTo(x, y); else g.moveTo(x, y); } g.stroke(); };
    if (m.step && m.step.length) { g.strokeStyle = css.ink3; g.lineWidth = 1.25; path(m.step, m.loss); }
    if (m.val_step && m.val_step.length) { g.strokeStyle = css.ink; g.lineWidth = 2; path(m.val_step, m.val_loss); }
    g.restore();
    if (!g0.slim) {
      text('Loss', 0, g0.lossTop + 7, 'left', css.ink);
      let x = gl + pw - 4; const key = (label, color, lw) => { g.fillStyle = css.ink2; g.textAlign = 'right'; g.fillText(label, x, g0.lossTop + 7); x -= g.measureText(label).width + 6; g.strokeStyle = color; g.lineWidth = lw; g.beginPath(); g.moveTo(x - 14, g0.lossTop + 7.5); g.lineTo(x, g0.lossTop + 7.5); g.stroke(); x -= 26; };
      if (m.step && m.step.length) key('train', css.ink3, 1.25);
      if (m.val_step && m.val_step.length) key('validation', css.ink, 2);
    }
  } else if (!g0.slim) text('No metrics.jsonl for this run', gl + 6, g0.lossTop + g0.lossH / 2);

  if (!g0.slim) {
    // learning rate: its own small chart on the same steps
    if (m.lr && m.lr.length) {
      const mx = Math.max(...m.lr) || 1, Y = (v) => g0.lrTop + (1 - v / mx) * g0.lrH;
      g.beginPath(); g.moveTo(X(m.step[0]), g0.lrTop + g0.lrH); for (let i = 0; i < m.lr.length; i++) g.lineTo(X(m.step[i]), Y(m.lr[i])); g.lineTo(X(m.step[m.step.length - 1]), g0.lrTop + g0.lrH); g.closePath();
      g.globalAlpha = 0.12; g.fillStyle = css.ink2; g.fill(); g.globalAlpha = 1;
      g.strokeStyle = css.ink2; g.lineWidth = 1.5; g.beginPath(); for (let i = 0; i < m.lr.length; i++) { const x = X(m.step[i]), y = Y(m.lr[i]); if (i) g.lineTo(x, y); else g.moveTo(x, y); } g.stroke();
      text('Learning rate', 0, g0.lrTop + g0.lrH / 2, 'left', css.ink); text(mx.toExponential(1), gl - 7, g0.lrTop + 4, 'right');
    }
    hline(g0.lrTop + g0.lrH, css.hair);
    // update size per block and checkpoint: a column from the step it is compared with to its own step
    const lut = S.lut.u, nL = g0.nL, vmax = S.blockMax || 1;
    let any = false;
    for (const f of S.frames) {
      if (!f.hasDelta) continue; any = true;
      const x0 = X(f.compare_step || 0), x1 = X(f.step), wCell = Math.max(1, x1 - x0 - (x1 - x0 > 5 ? 1 : 0));
      for (let b = 0; b < nL; b++) { const y0 = Math.round(g0.heatTop + (nL - 1 - b) * g0.rh), y1 = Math.round(g0.heatTop + (nL - b) * g0.rh); g.fillStyle = lutCss(lut, f.block[b] / vmax); g.fillRect(x0, y0, wCell, y1 - y0); }
      g.fillStyle = lutCss(lut, f.block[nL] / vmax); g.fillRect(x0, g0.embTop, wCell, g0.embH);
    }
    text('Update by block', 0, g0.heatTop + 7, 'left', css.ink);
    if (any) {
      for (let i = 0; i < 54; i++) { g.fillStyle = lutCss(lut, i / 53); g.fillRect(i, g0.heatTop + 17, 1, 6); }
      const over = S.frames.some((f) => f.long);   // wide columns span more steps than usual and exceed the scale
      text('0', 0, g0.heatTop + 31); text((over ? '≥ ' : '') + pct(vmax), over ? 66 : 54, g0.heatTop + 31, 'right');
      if (nL > 1) { text(String(nL - 1), gl - 7, g0.heatTop + 5, 'right'); text('0', gl - 7, g0.heatTop + g0.heatH - 5, 'right'); }
      text('emb', gl - 7, g0.embTop + g0.embH + 6, 'right');
    } else text('needs two checkpoints', gl + 6, g0.heatTop + g0.heatH / 2);
  }
  // the step axis: checkpoints that have a frame (ticks), checkpoints on disk that are still being read (hollow)
  hline(g0.base, css.axis);
  g.fillStyle = css.ink2; for (const f of S.frames) g.fillRect(Math.round(X(f.step)) - 0.5, g0.base + 1, 1, 4);
  g.strokeStyle = css.ink3; g.lineWidth = 1; for (const s of (S.index.pending || [])) g.strokeRect(Math.round(X(s)) - 1.5, g0.base + 1.5, 3, 3);
  const tps = S.index.tokens_per_step, endLabel = `${compact(g0.xMax)} steps${tps ? ', ' + big(g0.xMax * tps) + ' tokens' : ''}`, endW = g.measureText(endLabel).width;
  for (const t of niceTicks(0, g0.xMax, Math.max(2, Math.min(8, Math.floor(pw / 110))))) if (X(t) < gl + pw - endW - 26) text(compact(t), X(t), g0.base + 11, t === 0 ? 'left' : 'center');
  text(endLabel, gl + pw, g0.base + 11, 'right');
  chartDirty = false;
}
function chartOverlay() {   // static layer + playhead + hover line
  if (!S.index) return;
  const c = $('chart'), wrap = $('chartwrap');
  if (chartDirty || !chartStatic || !chartG || chartG.w !== wrap.clientWidth || chartG.h !== wrap.clientHeight) drawChartStatic();
  const g0 = chartG, dpr = Math.min(2, window.devicePixelRatio || 1);
  if (c.width !== chartStatic.width || c.height !== chartStatic.height) { c.width = chartStatic.width; c.height = chartStatic.height; }
  const g = c.getContext('2d'); g.setTransform(1, 0, 0, 1, 0, 0); g.clearRect(0, 0, c.width, c.height); g.drawImage(chartStatic, 0, 0); g.setTransform(dpr, 0, 0, dpr, 0, 0);
  if (chartHover != null) { const x = Math.round(g0.X(chartHover)) + 0.5; g.strokeStyle = S.css.axis; g.lineWidth = 1; g.beginPath(); g.moveTo(x, g0.lossTop); g.lineTo(x, g0.base); g.stroke(); }
  const x = g0.X(stepAt(S.pos)); g.strokeStyle = S.css.ink; g.fillStyle = S.css.ink; g.lineWidth = 1.5;
  g.beginPath(); g.moveTo(x, g0.lossTop - 1); g.lineTo(x, g0.base + 5); g.stroke();
  g.beginPath(); g.moveTo(x - 4.5, g0.lossTop - 5); g.lineTo(x + 4.5, g0.lossTop - 5); g.lineTo(x, g0.lossTop + 2); g.closePath(); g.fill();
  if (g0.lossY && S.metrics && S.metrics.val_step && S.metrics.val_step.length) {   // the validation loss at the playhead
    const mt = metricsAt(stepAt(S.pos)), y = clamp(g0.lossY(mt.val), g0.lossTop, g0.lossTop + g0.lossH);
    g.beginPath(); g.arc(g0.X(mt.valStep), y, 5.5, 0, 7); g.fillStyle = S.css.panel; g.fill(); g.beginPath(); g.arc(g0.X(mt.valStep), y, 3.5, 0, 7); g.fillStyle = S.css.ink; g.fill();
  }
}
function chartTip(ev) {
  const g0 = chartG, tip = $('charttip'); if (!g0 || !S.frames.length) return;
  const r = $('chart').getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
  const step = clamp(((px - g0.gl) / g0.pw) * g0.xMax, 0, g0.xMax), mt = metricsAt(step);
  chartHover = mt.lossStep != null ? mt.lossStep : step;
  tip.textContent = '';
  const row = (strong, rest, key) => { const d = el('div'); if (key) { const k = el('span', 'k'); k.style.borderColor = key; d.appendChild(k); } d.appendChild(el('b', '', strong)); if (rest) d.appendChild(el('i', '', ' ' + rest)); tip.appendChild(d); };
  const tps = S.index.tokens_per_step;
  row(`Step ${int(chartHover)}`, tps ? `${big(chartHover * tps)} tokens` : '');
  if (mt.val != null) row(mt.val.toFixed(3), `validation loss at step ${int(mt.valStep)}`, S.css.ink);
  if (mt.loss != null) row(mt.loss.toFixed(3), 'train loss', S.css.ink3);
  if (mt.lr != null) row(mt.lr.toExponential(2), 'learning rate');
  if (!g0.slim && py >= g0.heatTop && py <= g0.embTop + g0.embH + 2) {   // a cell of the update chart
    const f = S.frames.find((q) => q.hasDelta && step > (q.compare_step || 0) && step <= q.step);
    if (f) { const emb = py > g0.heatTop + g0.heatH, b = emb ? g0.nL : clamp(g0.nL - 1 - Math.floor((py - g0.heatTop) / g0.rh), 0, g0.nL - 1);
      row(pct(f.block[b]), `${emb ? 'embedding' : 'block ' + b}: update relative to its weights, steps ${int(f.compare_step || 0)} to ${int(f.step)}`); }
  }
  tip.style.display = 'block';
  const tw = tip.offsetWidth, th = tip.offsetHeight;
  tip.style.transform = `translate(${clamp(px + 14, 0, g0.w - tw)}px, ${-th - 8}px)`;
  chartOverlay();
}
function wireChart() {
  const c = $('chart'); let drag = false;
  const seekTo = (ev) => { const r = c.getBoundingClientRect(), g0 = chartG; if (!g0) return; setPlaying(false); seek(posOfStep(clamp(((ev.clientX - r.left - g0.gl) / g0.pw) * g0.xMax, 0, g0.xMax))); };
  c.addEventListener('pointerdown', (ev) => { drag = true; c.setPointerCapture(ev.pointerId); seekTo(ev); });
  c.addEventListener('pointermove', (ev) => { if (drag) seekTo(ev); chartTip(ev); });
  const end = () => { if (drag) { drag = false; seek(Math.round(S.pos), 0.18); } };
  c.addEventListener('pointerup', end); c.addEventListener('pointercancel', end);
  c.addEventListener('pointerleave', () => { chartHover = null; $('charttip').style.display = 'none'; chartOverlay(); });
  new ResizeObserver(() => { chartDirty = true; chartOverlay(); }).observe($('chartwrap'));
}
function buildTable() {
  const t = $('frametable'); t.textContent = '';
  const head = el('tr'); for (const [h, cls] of [['Step'], ['Tokens'], ['Train loss'], ['Validation loss'], ['Learning rate'], ['Update, median'], ['Compared with step'], ['Recorded completion', 'txt']]) head.appendChild(el('th', cls || '', h));
  t.appendChild(head);
  const tps = S.index.tokens_per_step;
  S.frames.forEach((f, i) => {
    const mt = f.metrics || {}, tr = el('tr'); tr.dataset.i = i;
    const cells = [int(f.step), tps ? big(f.step * tps) : '–', mt['train/loss'] != null ? mt['train/loss'].toFixed(3) : '–', mt['val/loss'] != null ? mt['val/loss'].toFixed(3) : '–',
      mt['train/lr'] != null ? mt['train/lr'].toExponential(2) : '–', f.median != null ? pct(f.median) : '–', f.compare_step != null ? int(f.compare_step) : '–'];
    for (const v of cells) tr.appendChild(el('td', '', v));
    tr.appendChild(el('td', 'txt', f.probes && f.probes.length ? piece(f.probes[0].prompt + f.probes[0].completion) : ''));
    tr.addEventListener('click', () => { setPlaying(false); seek(i, 0.3); $('tabledlg').close(); });
    t.appendChild(tr);
  });
}

// ---------------------------------------------------------------------------------------------------------------
// legend and the tensor panel
// ---------------------------------------------------------------------------------------------------------------
const setText = (id, text) => { const e = $(id); if (e.textContent !== text) e.textContent = text; };
function updateLegend() {
  const mi = MODES[S.mode], lut = S.lut[lutKey(S.mode)], c = $('lgbar');
  if (c._lut !== lut) { const g = c.getContext('2d'), img = g.createImageData(256, 1); img.data.set(lut); g.putImageData(img, 0, 0); c._lut = lut; }
  setText('lgtitle', mi.title);
  const signed = S.mode === 'ws' || S.mode === 'us', v = S.view, noDelta = v && S.mode !== 'w' && S.mode !== 'ws' && !S.frames[v.iA].hasDelta && !S.frames[v.iB].hasDelta;
  let lo = signed ? 'negative' : 'low', hi = signed ? 'positive' : 'high', mid = signed ? '0' : '';
  if (S.scale === 'global' && v && S.ranges.length) {
    const i = S.isMat.indexOf(true), r = i >= 0 ? S.ranges[i] : null;
    if (r) { const f = S.mode === 'rel' ? pct : (x) => num(x, 4); lo = signed ? f(-r[1]) : f(r[0]); hi = f(r[1]); }
  }
  setText('lgmin', lo); setText('lgmid', mid); setText('lgmax', hi);
  const b = S.layout ? S.layout.block : 0, scale = { frame: 'Each tensor has its own scale at this checkpoint.', run: 'Each tensor keeps one scale for the whole run.', global: 'One scale for all matrices; norm gains keep their own.' }[S.scale];
  const parts = [`Colour: ${mi.what}. One cell is ${b} × ${b} weights. ${scale}`];
  if (noDelta) parts.push('This checkpoint has no earlier one to compare with.');
  else if (S.heights) parts.push('Height and wall colour: how far the tensor moved since the previous checkpoint, relative to its size.');
  setText('lgnote', parts.join(' '));
}

let infoDirty = false, infoAt = 0;
function tensorTitle(t) { return t.layer != null ? `Block ${t.layer}, ${t.label}` : t.label.charAt(0).toUpperCase() + t.label.slice(1); }
function axesOf(t) {   // what the two sides of the tile are
  const M = S.layout.model, other = t.shape.length === 1 ? null : (t.t ? t.shape[0] : t.shape[1]);
  const name = { 'token embedding': 'token ids', 'LM head': 'token ids', 'position embedding': 'positions', Q: `${M.n_heads} heads × ${M.head_dim}`, O: `${M.n_heads} heads × ${M.head_dim}`,
    K: `${M.n_kv_heads} key/value heads × ${M.head_dim}`, V: `${M.n_kv_heads} key/value heads × ${M.head_dim}`, gate: 'MLP units', up: 'MLP units', down: 'MLP units' }[t.label];
  return { other, name: name || 'outputs' };
}
function cellValue(rec, o, q, ch) {
  const d = rec.atlas;
  return ch === 0 ? q[0] + (d[o] / 255) ** 2 * (q[1] - q[0]) : ch === 1 ? ((d[o + 1] - 127) / 127) * q[2] : ch === 2 ? q[3] + (d[o + 2] / 255) ** 2 * (q[4] - q[3]) : ((d[o + 3] - 127) / 127) * q[5];
}
function valueAt(i, cx, cy) {   // what the shader shows for cell (cx, cy) of tensor i
  const v = S.view, t = S.T[i], W = S.layout.atlas[0], o = ((t.y + cy) * W + t.x + cx) * 4;
  const qa = v.a.header.tensors[i].q, qb = v.b.header.tensors[i].q, A = S.frames[v.iA], B = S.frames[v.iB];
  const md = !A.hasDelta ? 1 : !B.hasDelta ? 0 : v.md, both = (ch, m) => lerp(cellValue(v.a, o, qa, ch), cellValue(v.b, o, qb, ch), m);
  if (S.mode === 'w') return both(0, v.m); if (S.mode === 'ws') return both(1, v.m);
  if (!A.hasDelta && !B.hasDelta) return null;
  if (S.mode === 'u') return both(2, md); if (S.mode === 'us') return both(3, md);
  return lerp(cellValue(v.a, o, qa, 2) / Math.max(cellValue(v.a, o, qa, 0), 1e-20), cellValue(v.b, o, qb, 2) / Math.max(cellValue(v.b, o, qb, 0), 1e-20), md);
}
function tileCanvas(i) {   // one pixel per cell, in the colours of the 3D view
  const t = S.T[i], c = document.createElement('canvas'); c.width = t.w; c.height = t.h;
  const g = c.getContext('2d'), img = g.createImageData(t.w, t.h), lut = S.lut[lutKey(S.mode)], [lo, hi] = S.ranges[i] || [0, 1];
  const signed = S.mode === 'ws' || S.mode === 'us', nd = hexRgb(cssVar('--no-data'));
  for (let y = 0; y < t.h; y++) for (let x = 0; x < t.w; x++) {
    const val = valueAt(i, x, y), o = (y * t.w + x) * 4;
    if (val == null) { img.data[o] = nd[0]; img.data[o + 1] = nd[1]; img.data[o + 2] = nd[2]; }
    else { const tt = signed ? 0.5 + 0.5 * val / (hi || 1e-20) : (val - lo) / ((hi - lo) || 1e-20), k = clamp(Math.round(tt * 255), 0, 255) * 4; img.data[o] = lut[k]; img.data[o + 1] = lut[k + 1]; img.data[o + 2] = lut[k + 2]; }
    img.data[o + 3] = 255;
  }
  g.putImageData(img, 0, 0); return c;
}
function sizedCanvas(cssH) { const c = document.createElement('canvas'), dpr = Math.min(2, window.devicePixelRatio || 1), w = 318; c.width = w * dpr; c.height = cssH * dpr; c.style.height = cssH + 'px'; const g = c.getContext('2d'); g.scale(dpr, dpr); return [c, g, w]; }
function figure(canvasEl, caption) { const f = el('figure'); f.appendChild(canvasEl); f.appendChild(el('figcaption', '', caption)); return f; }
function sparkline(values, steps, cur, color, fmt) {   // one series over the checkpoints; the playhead's value is marked and named
  const [c, g, w] = sizedCanvas(46), h = 46, pts = values.map((v, k) => [steps[k], v]).filter((p) => p[1] != null);
  if (pts.length < 2) return null;
  const x0 = pts[0][0], x1 = pts[pts.length - 1][0], mx = Math.max(...pts.map((p) => p[1])) || 1, X = (s) => 5 + ((s - x0) / ((x1 - x0) || 1)) * (w - 64), Y = (v) => h - 6 - (v / mx) * (h - 14);
  g.strokeStyle = S.css.hair; g.lineWidth = 1; g.beginPath(); g.moveTo(5, h - 5.5); g.lineTo(w - 59, h - 5.5); g.stroke();
  g.beginPath(); g.moveTo(X(x0), h - 6); for (const p of pts) g.lineTo(X(p[0]), Y(p[1])); g.lineTo(X(x1), h - 6); g.closePath(); g.globalAlpha = 0.1; g.fillStyle = color; g.fill(); g.globalAlpha = 1;
  g.strokeStyle = color; g.lineWidth = 2; g.lineJoin = 'round'; g.beginPath(); pts.forEach((p, k) => (k ? g.lineTo(X(p[0]), Y(p[1])) : g.moveTo(X(p[0]), Y(p[1])))); g.stroke();
  if (cur && cur[1] != null) {
    const x = X(clamp(cur[0], x0, x1)), y = Y(cur[1]);
    g.beginPath(); g.arc(x, y, 6, 0, 7); g.fillStyle = S.css.panel; g.fill(); g.beginPath(); g.arc(x, y, 4, 0, 7); g.fillStyle = color; g.fill();
    g.fillStyle = S.css.ink; g.font = `600 12px ${cssVar('--font')}`; g.textBaseline = 'middle'; g.textAlign = 'right'; g.fillText(fmt(cur[1]), w - 2, h / 2);
  }
  return c;
}
function showInfo() {
  infoDirty = false; infoAt = performance.now();
  const body = $('ibody'); body.textContent = '';
  const i = S.pinned != null ? S.pinned : S.hover;
  const table = (rows) => { const tb = el('table'); for (const [k, v] of rows) { const tr = el('tr'); tr.appendChild(el('td', '', k)); tr.appendChild(el('td', '', v)); tb.appendChild(tr); } body.appendChild(tb); };
  if (i == null || !S.layout) {   // nothing selected: where the parameters are
    if (!S.layout) return;
    const M = S.layout.model, groups = new Map();
    for (const t of S.T) { const k = t.group === 'attn' ? 'Attention' : t.group === 'mlp' ? 'MLP' : t.group === 'embed' || t.group === 'head' ? 'Embedding' : t.group === 'norm' ? 'Norm gains' : 'Other'; groups.set(k, (groups.get(k) || 0) + t.n); }
    $('iname').textContent = `${big(S.layout.n_params)} parameters`; $('iid').textContent = `${S.T.length} tensors in run ${S.run}`; $('iid').className = '';
    if (S.index.note) body.appendChild(el('p', 'about', S.index.note));   // an exported page says what it shows
    const sh = el('div', 'share'), ranked = [...groups.entries()].sort((a, b) => b[1] - a[1]), mx = ranked[0][1];
    for (const [k, v] of ranked) { sh.appendChild(el('span', '', k)); const b = el('span', 'b'); b.style.width = (100 * v / mx).toFixed(1) + '%'; sh.appendChild(b); sh.appendChild(el('span', 'v', `${big(v)}  ${pct(v / S.layout.n_params)}`)); }
    body.appendChild(sh);
    table([['Blocks', String(M.n_layers)], ['Residual stream (d_model)', int(M.d_model)], ['Attention heads', `${M.n_heads}, sharing ${M.n_kv_heads} key/value heads × ${M.head_dim}`],
      ['MLP width', `${int(M.d_ff)} (${M.activation})`], ['Vocabulary', `${int(M.vocab_size)}${M.tie_embeddings ? ', tied to the output head' : ''}`], ['Context', `${int(M.max_seq_len)} tokens`]]);
    body.appendChild(el('p', 'note', 'Hover a slab for its numbers. Click it to pin it and fly there.'));
    return;
  }
  const t = S.T[i], v = S.view, ax = axesOf(t);
  $('iname').textContent = tensorTitle(t) + (S.pinned === i ? ' (pinned)' : '');
  $('iid').textContent = t.id; $('iid').className = 'id';
  const rows = [['Shape', t.shape.map(int).join(' × ')], ['Weights', big(t.n)], ['One cell', t.shape.length === 1 ? `${t.by} values` : `${t.by} × ${t.bx} weights`]];
  if (!v) { table(rows); return; }
  const k = Math.round(S.pos), F = S.frames[k], rec = ready(k), e = rec ? rec.header.tensors[i] : null;
  if (e) {
    rows.push(['RMS', num(e.s[2])], ['Mean', num(e.s[0])], ['Largest |w|', num(e.s[3])]);
    if (e.ds) rows.push([`Update since step ${int(F.compare_step || 0)}, RMS`, num(e.ds[0])], ['Update relative to the weights', pct(e.ds[3])]);
    else rows.push(['Update', 'no earlier checkpoint']);
  }
  table(rows);
  // the tile, as wide as the panel (a folded embedding is drawn in its rows)
  const folds = S.slabs[i].meshes.length && S.slabs[i].meshes[0].userData.folds || 1, src = tileCanvas(i);
  const wide = t.shape.length === 1 || t.w / folds > t.h * 6, cw = 318;
  const [tc, tg] = (() => { const per = t.shape.length === 1 ? 14 : Math.max(18, Math.min(cw, Math.round(cw * t.h / (t.w / folds)))), c = document.createElement('canvas'), dpr = Math.min(2, window.devicePixelRatio || 1); const hh = t.shape.length === 1 ? 14 : per * folds + (folds - 1) * 3; c.width = cw * dpr; c.height = hh * dpr; c.style.height = hh + 'px'; const g = c.getContext('2d'); g.scale(dpr, dpr); g.imageSmoothingEnabled = wide; return [c, g, per]; })();
  if (t.shape.length === 1) { tg.save(); tg.translate(0, 14); tg.rotate(-Math.PI / 2); tg.drawImage(src, 0, 0, t.w, t.h, 0, 0, 14, cw); tg.restore(); }
  else { const per = Math.max(18, Math.min(cw, Math.round(cw * t.h / (t.w / folds)))); for (let f = 0; f < folds; f++) tg.drawImage(src, (f * t.w) / folds, 0, t.w / folds, t.h, 0, f * (per + 3), cw, per); }
  const lutNote = MODES[S.mode].title;
  body.appendChild(figure(tc, t.shape.length === 1 ? `${lutNote}: one gain per residual dimension, ${t.h} cells`
    : `${lutNote}. Down: the residual stream, ${t.h} cells. Across: ${ax.name}, ${t.w} cells${folds > 1 ? ` in ${folds} rows` : ''}.`));
  if (e && e.hist) {   // distribution of the weights
    const [hc, g, w] = sizedCanvas(64), counts = e.hist.counts, mx = Math.max(1, ...counts), bw = (w - 8) / counts.length, base = 50;
    g.fillStyle = S.css.weights; counts.forEach((cnt, b) => { const hgt = (cnt / mx) * 44, x = 4 + b * bw + 1, ww = Math.max(1, bw - 2), r = Math.min(3, ww / 2, hgt); g.beginPath(); g.roundRect(x, base - hgt, ww, hgt, [r, r, 0, 0]); g.fill(); });
    g.strokeStyle = S.css.axis; g.lineWidth = 1; g.beginPath(); g.moveTo(4, base + 0.5); g.lineTo(w - 4, base + 0.5); g.stroke();
    g.fillStyle = S.css.ink2; g.font = `11.5px ${cssVar('--font')}`; g.textBaseline = 'middle'; g.textAlign = 'left'; g.fillText(num(-e.hist.lim, 3), 4, 58); g.textAlign = 'center'; g.fillText('0', w / 2, 58); g.textAlign = 'right'; g.fillText(num(e.hist.lim, 3), w - 4, 58);
    body.appendChild(figure(hc, `Distribution of the weights; the axis spans 99.9% of them.`));
  }
  const steps = S.frames.map((f) => f.step), rel = S.frames.map((f) => (f.rel ? f.rel[i] : null)), rms = S.frames.map((f) => f.rms[i]), here = stepAt(S.pos);
  const s1 = sparkline(rel, steps, [here, relAt(i, v)], S.css.updates, pct), s2 = sparkline(rms, steps, [here, lerp(S.frames[v.iA].rms[i], S.frames[v.iB].rms[i], v.m)], S.css.weights, (x) => num(x, 4));
  if (s1) body.appendChild(figure(s1, 'Update relative to the weights, per checkpoint'));
  if (s2) body.appendChild(figure(s2, 'RMS of the weights over the run'));
}

function updateHover() {
  pointer.moved = false;
  let hit = null;
  if (pointer.inside && S.pick.length) { raycaster.setFromCamera(pointer, camera); hit = raycaster.intersectObjects(S.pick, false)[0] || null; }
  const i = hit ? hit.object.userData.ti : null, tag = $('nametag');
  if (i !== S.hover) { S.hover = i; paintEdges(); S.dirty = true; if (S.pinned == null) infoDirty = true; }
  canvas.style.cursor = i != null ? 'pointer' : '';
  if (i == null || !S.view) { tag.style.display = 'none'; return; }
  const t = S.T[i]; let extra = '';
  if (hit.uv && hit.face && hit.face.materialIndex === 1) {   // the cell under the pointer
    const r = hit.object.userData.rect, cx = clamp(Math.floor(r[0] - t.x + hit.uv.x * r[2]), 0, t.w - 1), cy = clamp(Math.floor(hit.uv.y * t.h), 0, t.h - 1), val = valueAt(i, cx, cy);
    const y0 = cy * t.by, x0 = cx * t.bx, ax = axesOf(t);
    extra = t.shape.length === 1 ? `gains ${y0}–${Math.min(t.shape[0], y0 + t.by) - 1}` : `residual ${y0}–${Math.min(t.t ? t.shape[1] : t.shape[0], y0 + t.by) - 1}, ${ax.name.replace(/^\d+ /, '').replace(/ × \d+$/, '')} ${x0}–${Math.min(ax.other, x0 + t.bx) - 1}`;
    extra += val == null ? '' : `:  ${S.mode === 'rel' ? pct(val) : num(val, 4)}`;
  }
  tag.textContent = ''; tag.appendChild(el('b', '', tensorTitle(t))); if (extra) tag.appendChild(el('i', '', extra)); tag.style.display = 'block';
  tag.style.transform = `translate(${clamp(pointer.cx + 14, 0, stage.clientWidth - tag.offsetWidth - 4)}px, ${clamp(pointer.cy + 16, 0, stage.clientHeight - tag.offsetHeight - 4)}px)`;
}

// ---------------------------------------------------------------------------------------------------------------
// the forward pass: one token climbs the tower, the output is drawn over the vocabulary, the chosen token drops back
// to the embedding and becomes the next input
// ---------------------------------------------------------------------------------------------------------------
function decodeStep(s) {   // a recorded (base64) or live (plain arrays) trace step -> arrays scaled to -1..1 / 0..1
  if (s._d) return s._d;
  let resid, final, attn;
  if (s.resid_q) {
    const [n, c] = s.resid_shape, q = new Int8Array(b64bytes(s.resid_q).buffer), fq = new Int8Array(b64bytes(s.final_q).buffer), aq = b64bytes(s.attn_q), [L, len] = s.attn_shape;
    resid = Array.from({ length: n }, (_, k) => Float32Array.from(q.subarray(k * c, (k + 1) * c), (x) => x / 127));
    final = Float32Array.from(fq, (x) => x / 127);
    attn = Array.from({ length: L }, (_, k) => Float32Array.from(aq.subarray(k * len, (k + 1) * len), (x) => x / 255));
  } else {
    const hi = Math.max(1e-9, ...s.resid.flat().map(Math.abs)), fh = Math.max(1e-9, ...s.final.map(Math.abs));
    resid = s.resid.map((r) => Float32Array.from(r, (x) => x / hi)); final = Float32Array.from(s.final, (x) => x / fh);
    attn = s.attn.map((a) => { const mx = Math.max(1e-9, ...a); return Float32Array.from(a, (x) => x / mx); });
  }
  return (s._d = { resid, final, attn });
}
function paintStrip(k, values) {
  const n = S.cells, lut = S.lut.d, d = S.stripData;
  for (let c = 0; c < n; c++) {
    const o = (k * n + c) * 4;
    if (!values) { d[o + 3] = 0; continue; }
    const v = values[Math.min(values.length - 1, Math.floor((c * values.length) / n))], j = clamp(Math.round((0.5 + 0.5 * v) * 255), 0, 255) * 4;
    d[o] = lut[j]; d[o + 1] = lut[j + 1]; d[o + 2] = lut[j + 2]; d[o + 3] = 255;
  }
  S.stripTex.needsUpdate = true;
}
function repaintStrips() {
  const g = S.gen; if (!g || !S.stripData) return;
  const s = g.trace.steps[g.token], d = s ? decodeStep(s) : null;
  for (let k = 0; k < S.levels.length; k++) paintStrip(k, d && k < g.painted ? (k < S.levels.length - 1 ? d.resid[k] : d.final) : null);
}
function tokenPos(id, where) {   // where a token id sits on a folded vocabulary slab
  const V = S.layout.model.vocab_size, f = clamp(id / V, 0, 0.999999) * where.n, k = Math.floor(f), top = S.slabs[where.ti].meshes[0];
  return new THREE.Vector3(where.x + (f - k - 0.5) * where.fw, where.y + (top ? top.scale.y : BASE_H), (k - (where.n - 1) / 2) * (D + GAP));
}
function clearGenScene() {
  packet.visible = halo.visible = loopDot.visible = tokBar.visible = loopLine.visible = false; for (const b of bars) b.visible = false;
  for (const s of S.slabs) { for (const m of s.meshes) m.userData.top.uniforms.uGlow.value = 0; if (s.wall) s.side.color.copy(s.wall); }
  S.lit = new Set();
  if (S.flowGeo) paintFlow(); if (S.edgeGeo) paintEdges();
  for (const l of S.genLabels || []) l.hidden = true;
  if (S.stripData) { for (let k = 0; k < S.levels.length; k++) paintStrip(k, null); }
  S.dirty = true;
}
function setTrace(trace, where) {   // a completion to show: its text now, its forward passes on Play
  pauseGen(); clearGenScene();
  if (!trace) { S.gen = null; $('tokens').textContent = ''; $('topk').textContent = ''; $('attnlbl').textContent = ''; $('genplay').disabled = $('genstep').disabled = true; return; }
  S.gen = { trace, token: 0, u: 0, playing: false, painted: 0, shown: -1, layer: -2, one: false, where };
  $('genplay').disabled = $('genstep').disabled = !trace.steps.length;
  $('genplay').textContent = 'Play forward pass';
  renderTokens(trace.steps.length, -1); $('topk').textContent = ''; $('attnlbl').textContent = '';
}
function renderTokens(nNew, current) {   // the prompt plus the first nNew generated tokens; `current` = index of the input token
  const g = S.gen, box = $('tokens'); box.textContent = '';
  const toks = [...g.trace.prompt_tokens, ...g.trace.steps.slice(0, nNew).map((s) => s.token)], np = g.trace.prompt_tokens.length;
  toks.forEach((t, k) => { const sp = el('span', 'tok' + (k >= np ? ' new' : '') + (k === current ? ' cur' : ''), piece(t.text, true)); box.appendChild(sp); });
  box.scrollTop = box.scrollHeight;
}
function showAttention(layer) {
  const g = S.gen, s = g.trace.steps[g.token], a = layer >= 0 && s ? decodeStep(s).attn[layer] : null, spans = $('tokens').children;   // no step after the last token
  for (let k = 0; k < spans.length; k++) spans[k].style.setProperty('--a', a && k < a.length ? a[k].toFixed(3) : '0');
  $('attnlbl').textContent = a ? `Shading: how much block ${S.floors[layer] ? S.floors[layer].layer : layer} attends to each earlier token (mean over heads).` : '';
}
function showTopK(step) {
  const box = $('topk'); box.textContent = ''; const mx = Math.max(1e-9, ...step.top.map((t) => t.p));
  for (const t of step.top) { const chosen = t.id === step.token.id; box.appendChild(el('span', 't', piece(t.text))); const b = el('span', 'b' + (chosen ? ' chosen' : '')); b.style.width = (100 * t.p / mx).toFixed(1) + '%'; box.appendChild(b); box.appendChild(el('span', 'p', pct(t.p))); }
}
function pauseGen() { const g = S.gen; if (g && g.playing) { g.playing = false; $('genplay').textContent = 'Play forward pass'; } }
function playGen(one = false) {
  const g = S.gen; if (!g || !g.trace.steps.length) return;
  setPlaying(false);
  if (g.token >= g.trace.steps.length) { g.token = 0; g.u = 0; g.shown = -1; }
  g.one = one; g.playing = true; g.last = performance.now(); $('genplay').textContent = 'Pause';
}
function tickGen(now) {
  const g = S.gen; if (!g || !g.playing || !S.floors) return;
  const per = parseFloat($('genspeed').value) || 200, nL = S.floors.length, total = nL + 5;
  g.u += Math.min(100, now - g.last) / per; g.last = now;
  const steps = g.trace.steps, s = steps[g.token], d = decodeStep(s), np = g.trace.prompt_tokens.length, geo = S.geo, u = g.u;
  const inputId = g.token === 0 ? g.trace.prompt_tokens[np - 1].id : steps[g.token - 1].token.id, inputText = g.token === 0 ? g.trace.prompt_tokens[np - 1].text : steps[g.token - 1].token.text;
  const lab = (k) => S.genLabels[k];
  if (g.shown !== g.token) {   // a new token starts: the context so far, a clean spine
    g.shown = g.token; g.painted = 0; g.layer = -2; repaintStrips(); renderTokens(g.token, np + g.token - 1); showAttention(-1); $('topk').textContent = '';
    for (const b of bars) b.visible = false; for (const l of S.genLabels) l.hidden = true; loopDot.visible = loopLine.visible = false;
    $('genstatus').textContent = `Token ${g.token + 1} of ${steps.length}: the model reads “${piece(inputText).trim() || piece(inputText)}” at position ${s.position - 1} and predicts position ${s.position}.`;
  }
  // the input token on the embedding, the packet from there to the spine and up
  const from = S.emb ? tokenPos(inputId, S.emb) : new THREE.Vector3(0, 0, 0), px = perPixel(controls.target), sc = Math.max(0.35, 4.5 * px);
  if (S.emb) { const bw = Math.max(0.3, 2.5 * px), bh = Math.max(0.4, 3 * px); tokBar.visible = true; tokBar.position.set(from.x, from.y + bh / 2, from.z); tokBar.scale.set(bw, bh, D);
    const l0 = lab(0); l0.el.className = 'tok'; l0.el.textContent = piece(inputText); l0.p.set(from.x, from.y + bh + 14 * px, from.z + D / 2); l0.hidden = false; }
  const level = clamp(u - 1, 0, nL + 1), k0 = Math.floor(level), fr = smooth(0, 0.3, level - k0);
  const yAt = (k) => S.levels[clamp(k, 0, S.levels.length - 1)] + BASE_H + 0.3;
  packet.visible = halo.visible = u < nL + 3.6; packet.scale.setScalar(sc); halo.scale.setScalar(Math.max(sc * 7, 34 * px));
  if (u < 1) { const e = smooth(0, 1, u); packet.position.set(lerp(from.x, 0, e), lerp(from.y + 0.5, yAt(0), e), lerp(from.z, 0, e)); }
  else if (u < nL + 2) packet.position.set(0, lerp(yAt(k0), yAt(k0 + 1), fr), 0);
  else { const e = smooth(nL + 2, nL + 2.6, u); packet.position.set(0, lerp(yAt(nL + 1), geo.yHead + 0.6, e), 0); }
  halo.position.copy(packet.position);
  const painted = u < 0.8 ? 0 : Math.min(S.levels.length, 1 + Math.floor(Math.max(0, u - 1) + 0.08));
  if (painted !== g.painted) { g.painted = painted; repaintStrips(); }
  // the blocks: read the stream, mix, write back — attention first, then the MLP
  for (const key of [...S.flowLit]) lightFlow(key, 0);
  for (const i of S.lit || []) { const sl = S.slabs[i]; for (const m of sl.meshes) m.userData.top.uniforms.uGlow.value = 0; if (sl.wall) sl.side.color.copy(sl.wall); }
  S.lit = new Set();
  const glow = (ti, a) => {   // light a tensor: its top, its walls, its outline
    if (ti == null || a <= 0.01) return; const sl = S.slabs[ti], cur = sl.meshes[0].userData.top.uniforms.uGlow.value, v = Math.max(cur, a);
    for (const m of sl.meshes) m.userData.top.uniforms.uGlow.value = v; if (sl.wall) sl.side.color.copy(sl.wall).lerp(signalMat.color, 0.85 * v); S.lit.add(ti);
  };
  for (let k = Math.max(0, Math.floor(u - 1) - 1); k <= Math.min(nL - 1, Math.floor(u - 1) + 1); k++) {
    const v = u - 1 - k, b = S.floors[k].b;
    const f = { ar: pulse(v, 0.04, 0.3), am: pulse(v, 0.3, 0.5), aw: pulse(v, 0.46, 0.62), mr: pulse(v, 0.54, 0.76), mm: pulse(v, 0.74, 0.9), mw: pulse(v, 0.88, 1.0) };
    for (const ph of Object.keys(f)) if (f[ph] > 0.01) lightFlow(`${k}:${ph}`, f[ph]);
    glow(b['norm (attn)'], f.ar); for (const q of ['Q', 'K', 'V']) glow(b[q], pulse(v, 0.12, 0.42)); glow(b.O, pulse(v, 0.36, 0.58));
    glow(b['norm (mlp)'], f.mr); for (const q of ['gate', 'up']) glow(b[q], pulse(v, 0.6, 0.84)); glow(b.down, pulse(v, 0.78, 0.97));
  }
  const layer = u >= 1 && u < nL + 1 ? Math.floor(u - 1) : -1;
  if (layer !== g.layer && (layer < 0 || u - 1 - layer > 0.25)) { g.layer = layer; showAttention(layer); }
  for (const i of S.finalIdx) glow(i, pulse(u, nL + 1.1, nL + 1.9));
  // the output head: the distribution over the vocabulary as bars where the tokens sit, the chosen one in the signal colour
  const hu = u - (nL + 2);
  if (S.head) glow(S.head.ti, pulse(hu, 0.1, 1.1) * 0.7);
  if (hu > 0.2 && S.head) {
    const rise = smooth(0.2, 0.9, hu), mx = Math.max(1e-9, ...s.top.map((t) => t.p));
    if (!bars[0].visible) showTopK(s);
    const bw = Math.max(0.34, 5 * px), bhMax = Math.max(3.4, 44 * px); let others = 0;
    s.top.forEach((t, k) => {   // labels: the chosen token first (it wins a collision), then the two most likely others
      if (k >= bars.length) return; const p = tokenPos(t.id, S.head), h = 0.15 + bhMax * rise * (t.p / mx), chosen = t.id === s.token.id, bar = bars[k];
      bar.visible = true; bar.material = chosen && hu > 0.9 ? signalMat : mutedMat; bar.scale.set(bw, h, bw); bar.position.set(p.x, p.y + h / 2, p.z);
      const slot = chosen ? 1 : (others < 2 ? 2 + others++ : -1); if (slot < 0) return;
      const l = lab(slot); l.el.className = 'tok' + (chosen && hu > 0.9 ? ' chosen' : ''); l.el.textContent = `${piece(t.text)}  ${pct(t.p)}`; l.p.set(p.x, p.y + h + 12 * px, p.z); l.hidden = hu < 0.5;
    });
  }
  // autoregression: the chosen token returns to the embedding
  const lu = u - (nL + 3.6);
  if (lu > 0 && S.head && S.emb) {
    const p0 = tokenPos(s.token.id, S.head), p2 = tokenPos(s.token.id, S.emb), p1 = new THREE.Vector3((p0.x + p2.x) / 2, (p0.y + p2.y) / 2, geo.zFront + Math.max(14, (p0.y - p2.y) * 0.22));
    const curve = new THREE.QuadraticBezierCurve3(p0, p1, p2);
    if (!loopLine.visible) { loopLine.geometry.dispose(); loopLine.geometry = new THREE.TubeGeometry(curve, 48, Math.max(0.1, 1.1 * px), 6); loopLine.visible = true; }
    loopDot.visible = halo.visible = true; loopDot.scale.setScalar(sc * 1.15); loopDot.position.copy(curve.getPoint(smooth(0, 1.25, lu))); halo.position.copy(loopDot.position);
  }
  paintEdges(); S.dirty = true;
  if (u >= total) {   // the token is part of the context now
    g.token += 1; g.u = 0; renderTokens(g.token, -1); showAttention(-1);
    if (g.token >= steps.length) { pauseGen(); clearGenScene(); $('genstatus').textContent = g.trace.reached_eos ? 'The model ended the text.' : `Stopped after ${steps.length} tokens.`; $('genplay').textContent = 'Play again'; }
    else if (g.one) { pauseGen(); $('genstatus').textContent = `Token ${g.token} of ${steps.length} added to the context.`; }
  }
}

// which completion the Prompt panel shows: the recorded one of the checkpoint at the playhead, or a live one
function probeOf(k) { const rec = ready(k); return rec && rec.header.probes && rec.header.probes.length ? rec.header.probes : null; }
function setupPrompt() {
  const server = S.src.kind === 'server', live = server && S.index.can_generate;
  const prompts = []; for (const f of S.frames) for (const p of f.probes || []) if (!prompts.includes(p.prompt)) prompts.push(p.prompt);
  S.prompts = prompts; S.liveTrace = null;
  const sel = $('probe'); sel.textContent = ''; prompts.forEach((p, k) => { const o = el('option', '', p.length > 60 ? p.slice(0, 57) + '…' : p); o.value = String(k); sel.appendChild(o); });
  $('probefield').style.display = prompts.length > 1 ? '' : 'none';
  $('prompt').readOnly = !live; $('genopts').style.display = live ? '' : 'none'; $('generate').style.display = live ? '' : 'none';
  if (prompts.length) $('prompt').value = prompts[0]; else if (!live) $('prompt').value = '';
  if (!prompts.length && !live) $('genstatus').textContent = server ? 'This run has no tokenizer at its config data.tokenizer, so prompts cannot be encoded.'
    : 'No completion was recorded in this export. Record one with: python -m gw1b.viz.timeline --run <run dir> --prompt "…"';
  else if (!prompts.length) $('genstatus').textContent = 'Type a prompt and run it on the checkpoint at the playhead.';
}
function onFrameChange() {   // the playhead reached another checkpoint: show what the model wrote there
  const k = Math.round(S.pos), F = S.frames[k]; if (!F) return;
  $('genwhere').textContent = `at step ${int(F.step)}`;
  if (S.gen && S.gen.playing) return;
  if (S.liveTrace && S.liveTrace.step === F.step) { if (!S.gen || S.gen.trace !== S.liveTrace) setTrace(S.liveTrace, F.step); return; }
  const probes = probeOf(k), want = S.prompts && S.prompts[parseInt($('probe').value || '0', 10)];
  const tr = probes ? (probes.find((p) => p.prompt === want) || probes[0]) : null;
  if (tr) { if (!S.gen || S.gen.trace !== tr) { setTrace(tr, F.step); $('prompt').value = tr.prompt; $('genstatus').textContent = `Recorded at step ${int(F.step)}. Play the forward pass to watch each token being made.`; } }
  else if (S.gen && S.gen.where !== F.step) { setTrace(null); if (F.probes && F.probes.length) $('genstatus').textContent = 'Loading the recorded completion …'; }
}
async function runPrompt() {
  const k = Math.round(S.pos), F = S.frames[k], btn = $('generate');
  if (!(S.index.on_disk || []).includes(F.step)) { $('genstatus').textContent = `The checkpoint of step ${int(F.step)} is no longer on disk, so a new prompt cannot run on it. Still on disk: ${(S.index.on_disk || []).map(int).join(', ') || 'none'}.`; return; }
  btn.disabled = true; $('genstatus').textContent = 'Running the model on the server CPU …';
  try {
    const tr = await S.src.generate(S.run, F.step, $('prompt').value, parseInt($('maxnew').value, 10) || 16, parseFloat($('temp').value) || 0);
    S.liveTrace = tr; setTrace(tr, F.step); $('genstatus').textContent = `${tr.steps.length} tokens in ${tr.seconds} s.`; if (!reducedMotion) playGen();
  } catch (e) { $('genstatus').textContent = e.message; }
  btn.disabled = false;
}

// ---------------------------------------------------------------------------------------------------------------
// wiring
// ---------------------------------------------------------------------------------------------------------------
function frame(now) {
  requestAnimationFrame(frame);
  const dt = Math.min(0.1, (now - frame.last) / 1000 || 0); frame.last = now;
  if (camFly) camFly(now);
  controls.update();
  tickTimeline(dt); tickGen(now);
  if (pointer.moved) updateHover();
  if (infoDirty && (now - infoAt > 160 || !(S.playing || S.anim))) showInfo();
  if (S.dirty) { S.dirty = false; renderer.render(scene, camera); placeLabels(); }
}

async function openRun(name) {
  S.run = name; S.cache.clear(); S.view = null; S.frames = []; S.layout = null; S.index = null; S.gen = null; setPlaying(false);
  status(`Opening ${name} … the first look at a checkpoint can take a minute.`);
  try {
    await refreshIndex(true);
    if (S.src.kind === 'server') document.title = `${name} — GW1B model visualizer`;
    const note = $('runnote'); note.textContent = ''; note.title = S.index.note || '';     // an exported page says what it shows
    if ($('runfield').style.display === 'none') note.appendChild(el('b', '', name));
    if (S.index.note) note.appendChild(document.createTextNode(S.index.note));
  } catch (e) { status(e.message, true); }
}
async function loadRuns() {
  S.runs = await S.src.runs();
  const sel = $('run'), cur = S.run; sel.textContent = '';
  for (const r of S.runs) { const o = el('option', '', r.frames ? `${r.name}  (step ${int(r.latest)}, ${r.frames.length} frames)` : r.name); o.value = r.name; sel.appendChild(o); }
  if (cur && S.runs.some((r) => r.name === cur)) sel.value = cur;
  $('runfield').style.display = S.runs.length > 1 || S.src.kind === 'server' ? '' : 'none';
  return S.runs;
}
function wire() {
  $('mode').onchange = (e) => { S.mode = e.target.value; refreshView(); };
  $('scale').onchange = (e) => { S.scale = e.target.value; refreshView(); };
  $('heights').onchange = (e) => { S.heights = e.target.checked; refreshView(); };
  $('flow').onchange = (e) => { S.flow = e.target.checked; if (S.flowLines) S.flowLines.visible = S.flow; S.dirty = true; };
  $('showlabels').onchange = (e) => { S.labels = e.target.checked; S.dirty = true; };
  $('spacing').oninput = (e) => { S.spacing = parseFloat(e.target.value); if (!S.layout) return; const g = S.gen; pauseGen(); buildScene(); S.gen = g; if (g) { g.shown = -1; } applyPos(); fitCamera(false); };
  $('reset').onclick = () => fitCamera(true);
  $('rotate').onchange = (e) => { controls.autoRotate = e.target.checked; };
  document.addEventListener('pointerdown', (e) => { const m = $('viewmenu'); if (m.open && !m.contains(e.target)) m.open = false; });
  $('theme').onclick = () => { document.documentElement.dataset.theme = currentTheme() === 'dark' ? 'light' : 'dark'; };
  new MutationObserver(() => applyTheme()).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });
  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => applyTheme());
  $('run').onchange = (e) => openRun(e.target.value);
  $('play').onclick = () => setPlaying(!S.playing);
  $('prev').onclick = () => { setPlaying(false); seek(Math.ceil(S.pos - 1e-6) - 1, 0.25); };
  $('next').onclick = () => { setPlaying(false); seek(Math.floor(S.pos + 1e-6) + 1, 0.6); };
  $('speed').oninput = (e) => { S.perSec = parseFloat(e.target.value); };
  $('loop').onchange = (e) => { S.loop = e.target.checked; };
  $('follow').onchange = (e) => { S.follow = e.target.checked; };
  $('slimbtn').onclick = (e) => { const on = document.body.classList.toggle('slim'); e.currentTarget.setAttribute('aria-pressed', String(on)); e.currentTarget.textContent = on ? 'Show charts' : 'Smaller'; sizeDock(); };
  $('tablebtn').onclick = () => { for (const tr of $('frametable').querySelectorAll('tr[data-i]')) tr.classList.toggle('cur', +tr.dataset.i === Math.round(S.pos)); $('tabledlg').showModal(); };
  $('helpbtn').onclick = () => $('helpdlg').showModal();
  for (const b of document.querySelectorAll('dialog [data-close]')) b.onclick = () => b.closest('dialog').close();
  $('sidebtn').onclick = () => document.body.classList.add('side-open'); $('sideclose').onclick = () => document.body.classList.remove('side-open');
  $('generate').onclick = runPrompt;
  $('genplay').onclick = () => { const g = S.gen; if (!g) return; if (g.playing) pauseGen(); else playGen(false); };
  $('genstep').onclick = () => playGen(true);
  $('genspeed').oninput = (e) => { $('genspeedlbl').textContent = `${e.target.value} ms`; };
  $('probe').onchange = () => { S.liveTrace = null; setTrace(null); onFrameChange(); };

  const track = (e) => { const r = canvas.getBoundingClientRect(); pointer.cx = e.clientX - r.left; pointer.cy = e.clientY - r.top; pointer.x = (pointer.cx / r.width) * 2 - 1; pointer.y = -(pointer.cy / r.height) * 2 + 1; pointer.inside = true; pointer.moved = true; };
  canvas.addEventListener('pointermove', track);
  canvas.addEventListener('pointerleave', () => { pointer.inside = false; pointer.moved = true; });
  let down = null;
  canvas.addEventListener('pointerdown', (e) => { down = [e.clientX, e.clientY]; });
  canvas.addEventListener('pointerup', (e) => {
    if (!down || Math.hypot(e.clientX - down[0], e.clientY - down[1]) > 4) { down = null; return; }
    down = null; track(e); updateHover();          // a tap has no hover before it
    if (S.hover != null) { S.pinned = S.hover; focusSlab(S.hover); } else S.pinned = null;
    paintEdges(); infoDirty = true; S.dirty = true;
  });
  window.addEventListener('keydown', (e) => {
    if (e.target.matches('input, select, textarea') || e.metaKey || e.ctrlKey || e.altKey || document.querySelector('dialog[open]')) return;
    const k = e.key;
    if (k === ' ') { e.preventDefault(); setPlaying(!S.playing); }
    else if (k === 'ArrowLeft') { e.preventDefault(); $('prev').click(); }
    else if (k === 'ArrowRight') { e.preventDefault(); $('next').click(); }
    else if (k === 'Home') { setPlaying(false); seek(0, 0.4); }
    else if (k === 'End') { setPlaying(false); seek(S.frames.length - 1, 0.4); }
    else if (k === 'r' || k === 'R') fitCamera(true);
    else if (k === 'g' || k === 'G') $('genplay').click();
    else if (k === 'Escape') { S.pinned = null; paintEdges(); infoDirty = true; S.dirty = true; }
  });
  wireChart();
}
function sizeDock() { chartDirty = true; requestAnimationFrame(() => { chartOverlay(); resize(); }); }

async function main() {
  S.src = makeSource();
  applyTheme(true); wire(); resize(); requestAnimationFrame(frame);
  if (window.innerHeight < 640 || window.innerWidth < 881) { document.body.classList.add('slim'); $('slimbtn').textContent = 'Show charts'; $('slimbtn').setAttribute('aria-pressed', 'true'); }
  if (S.src.kind !== 'server') { $('followfield').style.display = 'none'; }
  sizeDock();
  try {
    const runs = await loadRuns();
    if (!runs.length) { status('No runs with checkpoints or frames were found in the folders this server was started with.', true); return; }
    await openRun(runs[0].name);
    sizeDock();
  } catch (e) { status(e.message, true); return; }
  if (S.src.kind === 'server') setInterval(async () => {   // a run that is training: new checkpoints appear, old ones get their frames
    if (document.hidden || !S.run) return;
    try { await loadRuns(); await refreshIndex(false); } catch (e) { /* the server may be busy reading a checkpoint */ }
  }, 30000);
}
window.gw1b = { S, THREE, camera, controls, seek, setPlaying, playGen, pauseGen, fitCamera, focusSlab };   // for the console and the tests
main();
