"""gw1b/viz/static/viz.js -> app/web/src/scene/tower.js: the class's 3D scene, moved into the React app as it is.

    python app/web/tools/make_tower.py            # from the repository's top folder

Every change is one exact replacement below, so this file is the list of what differs, and
`diff gw1b/viz/static/viz.js app/web/src/scene/tower.js` shows the same. Run it again after viz.js changes; a
replacement that no longer matches stops the script and names the text it looked for.

Once the scene is edited by hand (its panels becoming React components), delete this script: from then on tower.js
is the source.
"""
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
SRC = os.path.join(REPO, "gw1b", "viz", "static", "viz.js")
DST = os.path.join(REPO, "app", "web", "src", "scene", "tower.js")
s = open(SRC, encoding="utf-8").read()


def sub(old: str, new: str, count: int = 1) -> None:
    global s
    if s.count(old) != count:
        sys.exit(f"expected {count} x, found {s.count(old)} x: {old[:90]!r}")
    s = s.replace(old, new)


def cut(start: str, end: str, new: str = "") -> None:
    """Replace everything from `start` up to (not including) `end`."""
    global s
    if s.count(start) != 1 or s.count(end) != 1:
        sys.exit(f"cut markers not unique: {start[:60]!r} ({s.count(start)}), {end[:60]!r} ({s.count(end)})")
    i, j = s.index(start), s.index(end)
    assert i < j
    s = s[:i] + new + s[j:]


# 1. header and imports; everything else becomes the body of createTower()
cut("// GW1B 3D model visualizer", "// ---------------------------------------------------------------------------------------------------------------\n// helpers", "")
HEADER = """// The 3D scene of the GW model visualizer: the model as a tower (one floor per transformer block), every slab coloured
// by the weights of a checkpoint; the checkpoints as a timeline whose playback animates the updates; and an animated
// forward pass that shows autoregressive generation token by token.
//
// GENERATED from gw1b/viz/static/viz.js by app/web/tools/make_tower.py: change it there (see that script for when to
// stop). It is viz.js moved into the React app as it is. What changed:
//   * it is a function, createTower({ source, onEvent }), called once the page's elements exist (src/App.tsx);
//   * the data comes from `source` (src/api/towerSource.ts, which speaks /api/v1) instead of makeSource();
//   * a "run" is a model version of the registry, chosen by the React model picker, so the Run menu, the list of
//     runs and the 30-second poll for new checkpoints are gone; a prompt runs on the version's published weights;
//   * it tells the React panels what it shows through onEvent(name, detail): trace, token, layer, step, theme;
//   * dispose() stops it.
// The drawing, the timeline, the chart, the tensor panel and the forward-pass animation are unchanged, so the tower
// looks and moves as it does in `gw1b viz`. Turning those panels into React components is the next step.
// The function's body is not indented, so that `diff viz.js tower.js` shows what changed and nothing else.
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';

export function createTower({ source, onEvent = () => {} }) {
const ac = new AbortController(), sig = { signal: ac.signal }, cleanup = [];   // dispose() ends the listeners and observers
let alive = true, raf = 0;
const emit = (name, detail) => { try { onEvent(name, detail || {}); } catch (e) { console.error(e); } };

"""
s = HEADER + s

# 2. the requests live in src/api/
sub("// data: three sources with one interface, a PNG decoder for the atlases, a frame cache",
    "// data: a PNG decoder for the atlases, a frame cache (the requests themselves are in src/api/)")
cut("async function getJSON(url) {", "async function inflate(bytes) {")

# 3. observers and listeners that outlive the elements end with dispose()
sub("new ResizeObserver(resize).observe(stage);",
    "{ const ro = new ResizeObserver(resize); ro.observe(stage); cleanup.push(() => ro.disconnect()); }")
sub("  new ResizeObserver(() => { chartDirty = true; chartOverlay(); }).observe($('chartwrap'));",
    "  { const ro = new ResizeObserver(() => { chartDirty = true; chartOverlay(); }); ro.observe($('chartwrap')); cleanup.push(() => ro.disconnect()); }")
sub("  document.addEventListener('pointerdown', (e) => { const m = $('viewmenu'); if (m.open && !m.contains(e.target)) m.open = false; });",
    "  document.addEventListener('pointerdown', (e) => { const m = $('viewmenu'); if (m.open && !m.contains(e.target)) m.open = false; }, sig);")
sub("  new MutationObserver(() => applyTheme()).observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });",
    "  { const mo = new MutationObserver(() => applyTheme()); mo.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] }); cleanup.push(() => mo.disconnect()); }")
sub("  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => applyTheme());",
    "  matchMedia('(prefers-color-scheme: dark)').addEventListener('change', () => applyTheme(), sig);")
sub("""    else if (k === 'Escape') { S.pinned = null; paintEdges(); infoDirty = true; S.dirty = true; }
  });""", """    else if (k === 'Escape') { S.pinned = null; paintEdges(); infoDirty = true; S.dirty = true; }
  }, sig);""")
sub("""function frame(now) {
  requestAnimationFrame(frame);""", """function frame(now) {
  if (!alive) return;
  raf = requestAnimationFrame(frame);""")

# 4. what the React panels are told
sub("  chartDirty = true; refreshView(); chartOverlay(); S.dirty = true;\n}\n\n// ---- camera",
    "  chartDirty = true; refreshView(); chartOverlay(); S.dirty = true;\n  emit('theme', { theme });\n}\n\n// ---- camera")
sub("""  if (!trace) { S.gen = null; $('tokens').textContent = ''; $('topk').textContent = ''; $('attnlbl').textContent = ''; $('genplay').disabled = $('genstep').disabled = true; return; }""",
    """  if (!trace) { S.gen = null; $('tokens').textContent = ''; $('topk').textContent = ''; $('attnlbl').textContent = ''; $('genplay').disabled = $('genstep').disabled = true; emit('trace', { trace: null }); return; }""")
sub("""  renderTokens(trace.steps.length, -1); $('topk').textContent = ''; $('attnlbl').textContent = '';
}""", """  renderTokens(trace.steps.length, -1); $('topk').textContent = ''; $('attnlbl').textContent = '';
  emit('trace', { trace, step: where });
}""")
sub("""    g.shown = g.token; g.painted = 0; g.layer = -2; repaintStrips();""",
    """    g.shown = g.token; g.painted = 0; g.layer = -2; emit('token', { token: g.token }); repaintStrips();""")
sub("""  if (layer !== g.layer && (layer < 0 || u - 1 - layer > 0.25)) { g.layer = layer; showAttention(layer); }""",
    """  if (layer !== g.layer && (layer < 0 || u - 1 - layer > 0.25)) { g.layer = layer; showAttention(layer); emit('layer', { layer }); }""")
sub("""  $('genwhere').textContent = `at step ${int(F.step)}`;
""", """  $('genwhere').textContent = `at step ${int(F.step)}`;
  if (S.shownStep !== F.step) { S.shownStep = F.step; emit('step', { step: F.step }); }
""")

sub("""  if (S.liveTrace && S.liveTrace.step === F.step) { if (!S.gen || S.gen.trace !== S.liveTrace) setTrace(S.liveTrace, F.step); return; }""",
    """  if (S.liveTrace && S.liveTrace.step === F.step) { if (!S.gen || S.gen.trace !== S.liveTrace) { setTrace(S.liveTrace, F.step); $('prompt').value = S.liveTrace.prompt; $('genstatus').textContent = `Your prompt, run on the published weights of step ${int(F.step)}.`; } return; }""")

# 5. the prompt panel: a model version has one set of weights, and limits of its own
cut("function setupPrompt() {", "function onFrameChange() {", """function setupPrompt() {
  const live = !!S.index.can_generate, lim = S.index.limits || {};
  const prompts = []; for (const f of S.frames) for (const p of f.probes || []) if (!prompts.includes(p.prompt)) prompts.push(p.prompt);
  S.prompts = prompts; S.liveTrace = null;
  const sel = $('probe'); sel.textContent = ''; prompts.forEach((p, k) => { const o = el('option', '', p.length > 60 ? p.slice(0, 57) + '…' : p); o.value = String(k); sel.appendChild(o); });
  $('probefield').style.display = prompts.length > 1 ? '' : 'none';
  $('prompt').readOnly = !live; $('genopts').style.display = live ? '' : 'none'; $('generate').style.display = live ? '' : 'none';
  if (lim.max_new_tokens) { const m = $('maxnew'); m.max = String(lim.max_new_tokens); if (+m.value > lim.max_new_tokens) m.value = String(lim.max_new_tokens); }
  if (prompts.length) $('prompt').value = prompts[0]; else if (!live) $('prompt').value = '';
  if (!prompts.length && !live) $('genstatus').textContent = 'This model version has no recorded completion, and prompts cannot run on it here.';
  else if (!prompts.length) $('genstatus').textContent = 'Type a prompt and run it.';
  else $('genstatus').textContent = '';
}
""")
cut("async function runPrompt() {", "// ---------------------------------------------------------------------------------------------------------------\n// wiring", """async function runPrompt() {   // a prompt runs on the published weights of this model version: the playhead goes to their step
  const run = S.run, btn = $('generate'), text = $('prompt').value, say = (msg) => { if (S.run === run) $('genstatus').textContent = msg; };
  let k = S.frames.findIndex((f) => f.step === S.index.weights_step); if (k < 0) k = S.frames.length - 1;
  const F = S.frames[k];
  S.liveTrace = null;
  if (Math.round(S.pos) !== k || S.playing) { setPlaying(false); seek(k, 0.4); }
  btn.disabled = true; say('Running the model on the server CPU …');
  try {
    const tr = await S.src.generate(run, F.step, text, parseInt($('maxnew').value, 10) || 16, parseFloat($('temp').value) || 0, say);
    if (S.run !== run) return;
    if (S.anim || Math.round(S.pos) !== k) seek(k);   // a fast answer: the playhead arrives before the pass plays
    tr.step = F.step;
    S.liveTrace = tr; setTrace(tr, F.step); $('prompt').value = text;   // the checkpoints passed on the way showed their recorded prompts
    say(`${tr.steps.length} tokens in ${tr.seconds} s.`); if (!reducedMotion) playGen();
  } catch (e) { say(e.message); }
  finally { btn.disabled = false; }
}

""")

# 6. opening a model version instead of a run
cut("async function openRun(name) {", "function wire() {", """function closeRun() { setPlaying(false); S.liveTrace = null; setTrace(null); }   // another model version was chosen: its completion goes at once
async function openRun(name, title) {   // name: the model version, id@version
  setTrace(null);
  S.run = name; S.cache.clear(); S.view = null; S.frames = []; S.layout = null; S.index = null; S.shownStep = null; setPlaying(false);
  status(`Opening ${title || name} …`);
  try {
    await refreshIndex(true);
  } catch (e) { if (S.run === name) status(e.message, true); }
}
""")
sub("  $('run').onchange = (e) => openRun(e.target.value);\n", "")
sub("  $('follow').onchange = (e) => { S.follow = e.target.checked; };\n", "")
cut("async function main() {", "window.gw1b = {", """function main() {
  S.src = source;
  applyTheme(true); wire(); resize(); raf = requestAnimationFrame(frame);
  if (window.innerHeight < 640 || window.innerWidth < 881) { document.body.classList.add('slim'); $('slimbtn').textContent = 'Show charts'; $('slimbtn').setAttribute('aria-pressed', 'true'); }
  sizeDock();
}
function dispose() {
  alive = false; cancelAnimationFrame(raf); ac.abort(); for (const f of cleanup) f();
  try { setPlaying(false); pauseGen(); disposeScene(); } catch (e) { /* the page's elements are already gone */ }
  controls.dispose(); for (const slot of pool) if (slot.tex !== blank) slot.tex.dispose();
  blank.dispose(); unitBox.dispose(); sphere.dispose(); renderer.dispose();
  if (window.gw1b === handle) delete window.gw1b;
}
""")
sub("`${S.T.length} tensors in run ${S.run}`", "`${S.T.length} tensors in ${S.run}`")

cut("window.gw1b = {", "main();\n", """const handle = { open: openRun, close: closeRun, status, dispose, S, THREE, camera, controls, seek, setPlaying, playGen, pauseGen, fitCamera, focusSlab };
window.gw1b = handle;   // for the console and the tests
""")
s = s.rstrip("\n")
assert s.endswith("main();"), s[-80:]
s += "\nreturn handle;\n}\n"

body = s[s.index("export function createTower"):]
for gone in ("makeSource", "getJSON", "GW1B_STATIC", "loadRuns", "$('run')", "$('follow')", "$('followfield')", "$('runfield')", "$('runnote')", "setInterval"):
    assert gone not in body, gone
open(DST, "w", encoding="utf-8").write(s)
print(f"wrote {os.path.relpath(DST, REPO)}: {len(s.splitlines())} lines")
