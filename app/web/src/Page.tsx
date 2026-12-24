// The page's elements. Most of them are filled and moved by the 3D scene (src/scene/tower.js), which finds them by
// id, as it did in the class's index.html; they are written here once and never drawn again by React. Three parts
// are React components with their own state: the model picker, the note about the weights, and the attention view.
import { memo } from 'react'
import { AttentionView } from './components/AttentionView'
import { ModelNote, ModelPicker } from './components/ModelPicker'

export const Page = memo(function Page() {
  return (
    <>
      <header id="bar">
        <h1>GW model visualizer</h1>
        <ModelPicker />
        <label className="field"><span>Colour</span>
          <select id="mode" defaultValue="w">
            <option value="w">Weights, size</option>
            <option value="ws">Weights, sign</option>
            <option value="u">Update, size</option>
            <option value="us">Update, sign</option>
            <option value="rel">Update ÷ weights</option>
          </select></label>
        <label className="field"><span>Scale</span>
          <select id="scale" defaultValue="frame">
            <option value="frame">Per tensor, this checkpoint</option>
            <option value="run">Per tensor, whole run</option>
            <option value="global">All matrices together</option>
          </select></label>
        <label className="check"><input type="checkbox" id="heights" defaultChecked /><span>Height shows update size</span></label>
        <span className="spacer" />
        <details className="menu" id="viewmenu">
          <summary className="btn">View</summary>
          <div className="card pop">
            <label className="check"><input type="checkbox" id="flow" defaultChecked /><span>Data flow lines</span></label>
            <label className="check"><input type="checkbox" id="showlabels" defaultChecked /><span>Labels</span></label>
            <label className="check"><input type="checkbox" id="rotate" /><span>Turn the model slowly</span></label>
            <label className="field"><span>Space between blocks</span>
              <input type="range" id="spacing" min={0.6} max={2.6} step={0.1} defaultValue={1} /></label>
            <button className="btn" id="theme">Switch to light</button>
          </div>
        </details>
        <button className="btn" id="reset" title="Fit the whole model (R)">Reset view</button>
        <button className="btn" id="helpbtn" aria-haspopup="dialog">Help</button>
        <button className="btn" id="sidebtn">Prompt and details</button>
      </header>

      <main id="stage">
        <canvas id="c" tabIndex={0} role="img"
          aria-label="3D view of the model: one floor per transformer block, the token embedding below, the output head above" />
        <div id="labels" aria-hidden="true" />
        <div id="status" className="card" role="status" />
        <div id="nametag" className="card" />
        <div id="legend" className="card">
          <div><b id="lgtitle" /></div>
          <canvas id="lgbar" width={256} height={1} />
          <div className="ends"><span id="lgmin" /><span id="lgmid" /><span id="lgmax" /></div>
          <p id="lgnote" />
        </div>
      </main>

      <aside id="side">
        <section id="gen">
          <h2>Prompt <small id="genwhere" /><span className="spacer" style={{ flex: 1 }} />
            <button className="btn" id="sideclose">Close</button></h2>
          <label className="field" id="probefield" style={{ display: 'none' }}><span>Recorded</span>
            <select id="probe" aria-label="Recorded prompt" /></label>
          <textarea id="prompt" rows={2} placeholder="Type a prompt, then run it on this model" aria-label="Prompt" />
          <div className="row" id="genopts">
            <label className="field"><span>Tokens</span>
              <input type="number" id="maxnew" defaultValue={16} min={1} max={256} /></label>
            <label className="field" title="0 picks the most likely token every time"><span>Temperature</span>
              <input type="number" id="temp" defaultValue={0} min={0} max={2} step={0.1} /></label>
          </div>
          <div className="row">
            <button className="btn" id="generate">Run prompt</button>
            <button className="btn" id="genplay" disabled>Play forward pass</button>
            <button className="btn" id="genstep" disabled title="Play one token, then wait">One token</button>
          </div>
          <label className="field"><span>Time per block</span>
            <input type="range" id="genspeed" min={40} max={700} step={10} defaultValue={200} aria-label="Milliseconds per block" />
            <span id="genspeedlbl">200 ms</span></label>
          <p className="note" id="genstatus" />
          <ModelNote />
          <div id="tokens" aria-live="off" />
          <p className="note" id="attnlbl" />
          <div id="topk" />
        </section>
        <AttentionView />
        <section id="info">
          <h2 id="iname">Model</h2>
          <p id="iid" />
          <div id="ibody" />
        </section>
      </aside>

      <footer id="dock">
        <div id="transport">
          <div className="keys">
            <button className="btn" id="play" aria-label="Play the run" title="Play or pause (Space)">▶</button>
            <button className="btn sq" id="prev" aria-label="Previous checkpoint" title="Previous checkpoint (←)">◀</button>
            <button className="btn sq" id="next" aria-label="Next checkpoint" title="Next checkpoint (→)">▶</button>
            <div id="stepline">Step –</div>
          </div>
          <dl id="facts" />
          <div className="row opts">
            <label className="field" title="Seconds of playback per checkpoint"><span>Speed</span>
              <input type="range" id="speed" min={0.3} max={4} step={0.1} defaultValue={1} aria-label="Playback speed" /></label>
            <label className="check"><input type="checkbox" id="loop" /><span>Loop</span></label>
          </div>
          <div className="row opts keep">
            <button className="btn" id="tablebtn" aria-haspopup="dialog">Checkpoint table</button>
            <button className="btn" id="slimbtn" aria-pressed="false">Smaller</button>
          </div>
        </div>
        <div id="chartwrap">
          <canvas id="chart" tabIndex={0} role="img"
            aria-label="Loss, learning rate and update size per block over the training steps. The checkpoint table lists the same numbers." />
          <div id="charttip" className="card" />
        </div>
      </footer>

      <dialog id="tabledlg" aria-labelledby="tabletitle">
        <header><h2 id="tabletitle">Checkpoints</h2><button className="btn" data-close="">Close</button></header>
        <div className="body"><table id="frametable" /></div>
      </dialog>
      <dialog id="helpdlg" aria-labelledby="helptitle">
        <header><h2 id="helptitle">Reading the tower</h2><button className="btn" data-close="">Close</button></header>
        <div className="body">
          <dl>
            <dt>Model</dt><dd>The menu at the top lists the published model versions. Each has its own tower, timeline and weights.</dd>
            <dt>Floors</dt><dd>One floor per transformer block, block 0 at the bottom. Left of the spine: the attention matrices Q, K, V, O. Right: the MLP matrices gate, up, down. Below everything lies the token embedding; with tied embeddings the same matrix returns on top as the output head.</dd>
            <dt>Slabs</dt><dd>Every slab is one weight matrix, drawn to scale: the depth is d_model (the residual stream), the width is the matrix&apos;s other dimension, so area is parameter count. Each cell summarises a block of weights.</dd>
            <dt>Spine</dt><dd>The residual stream. The thin strips beside it are the RMSNorm gains; during a forward pass the middle strip shows the current token&apos;s vector after each block.</dd>
            <dt>Timeline</dt><dd>One frame per checkpoint of the training run. Playing it blends the weights from checkpoint to checkpoint; the update colours and the slab heights show the change since the previous checkpoint.</dd>
            <dt>Prompt</dt><dd>Run prompt sends your text to the published weights of this model, at the last step of the timeline. At earlier steps the panel shows the completion that was recorded when that checkpoint was saved.</dd>
            <dt>Forward pass</dt><dd>The token enters at its row of the embedding, climbs the spine through every block, and leaves through the output head as a distribution over the vocabulary. The chosen token drops back to the embedding and becomes the next input.</dd>
            <dt>Attention</dt><dd>For a prompt you ran: one row per attention head of a block, one column per earlier token. With Follow ticked it moves with the forward pass; hover a cell for its number.</dd>
            <dt>Mouse</dt><dd>Drag to orbit, right-drag or shift-drag to pan, wheel to zoom towards the pointer. Hover a slab for its numbers, click to pin it and fly there, click empty space to release.</dd>
            <dt>Keys</dt><dd><kbd>Space</kbd> play or pause the run, <kbd>←</kbd> <kbd>→</kbd> previous or next checkpoint, <kbd>Home</kbd> <kbd>End</kbd> first or last, <kbd>R</kbd> reset the view, <kbd>G</kbd> play the forward pass, <kbd>Esc</kbd> release a pinned slab.</dd>
          </dl>
        </div>
      </dialog>
    </>
  )
})
