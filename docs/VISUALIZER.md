# The 3D model visualizer

An interactive view of a GW1B model while it trains, in the spirit of [bbycroft.net/llm](https://bbycroft.net/llm).
The model stands as a tower: the token embedding is the base, every transformer block is a floor
(`Q K V O | residual stream | gate up down`), the output head lies on top. Every slab is one weight matrix, drawn to
scale and coloured by the **actual weights of a checkpoint**. Three things move:

* **the run** — one frame per checkpoint. Playing the timeline blends the weights from checkpoint to checkpoint and
  shows each **update** as colour and as slab height, with the loss, the learning rate and the update size per block
  underneath;
* **a forward pass** — a prompt, token by token: the token enters at its row of the embedding, climbs the residual
  stream through every block, leaves through the output head as a distribution over the vocabulary, and the chosen
  token drops back to the embedding as the next input. That loop is autoregressive generation;
* **you** — orbit, pan and zoom; hover a slab for its numbers down to a single cell; click to pin it and fly there.

![what you get](img/visualizer.png)

*A miniature with GW-1B's 32 blocks and proportions (1/16 of the width, 4.5M parameters) at step 240 of a test run.
Orange: how much each cell changed since the previous checkpoint. Green: a forward pass on its way up — block 11 is
reading the token "T".*

It is built for the full model: GW-1B (32 blocks, 290 tensors, 1.15B parameters) is about 4 MB per checkpoint in
the browser, and a frame of it takes 20 to 25 seconds to make ([numbers](#what-it-costs-at-gw-1b-size)).

## Open it

Nothing to install: the visualizer is part of the class checkout. Three things have to run: a Jupyter job on a GPU
node, a tunnel from your laptop to that node, and the visualizer inside the job.

```
 your laptop                       Pegasus login node                 GPU node, e.g. gpu022
 browser: localhost:6007  ──ssh──▶  you type gw1b … here  ──6007──▶  your Jupyter job,
 terminal: the tunnel               (the tunnel passes through)       the visualizer inside it
```

1. **On Pegasus:** `gw1b jupyter`. If you already have a session, it prints the connection lines again.
2. **On your laptop:** copy line 1 of what it printed into a new terminal and leave that terminal open:
   `ssh -N -L 8888:<node>:<port> -L 6006:<node>:6006 -L 6007:<node>:6007 … <netid>@pegasus.arc.gwu.edu`. It asks for
   your 2FA code and then shows nothing: the tunnel is open. Its `6007` part is the visualizer's.
   (`laptop/gw1b-connect.sh <netid>`, on Windows `laptop\gw1b-connect.ps1 <netid>`, does steps 1 and 2 from the
   laptop.)
3. **On Pegasus:** start the visualizer on a run folder, or on a folder of runs.

   ```bash
   gw1b viz                                                            # your runs: $GW1B_SCRATCH/users/<netid>/runs
   gw1b viz /scratch/gw1b-class/teams/<team>/runs/<run>                # one run of a team
   gw1b viz /scratch/gw1b-class/teams/team3/runs/team3-e10-resv-test   # the GW-1B production run of November 2026
   ```

   It prints `[gw1b] visualizer on <node> inside Jupyter job …`, then `[viz] serving on …`. Leave it running: Ctrl-C
   stops the visualizer, not the Jupyter job.
4. **On your laptop:** open http://localhost:6007.

`gw1b viz` starts a small server inside your Jupyter job (CPU only, it never touches the GPU). When a folder holds
many runs, name the one you want: a team's `runs` folder with a hundred runs is slow to list.

The page opens on the newest checkpoint of the run written to last. The first look at a checkpoint reads it
(seconds for the proxy models, about 20 seconds for GW-1B); after that its frame is on disk. With **Follow**
ticked the page asks every 30 s; when the training job has written a new checkpoint, the update plays in and your
camera stays where it was.

### If it does not work

| What you see | Why | What to do |
|---|---|---|
| `gw1b: no running Jupyter job` | The visualizer runs inside a job started with `gw1b jupyter`; an Open OnDemand session does not count. | Step 1, then `gw1b viz` again. |
| The browser cannot reach `localhost:6007` | No tunnel is open to the node your Jupyter job is on now. | `gw1b jupyter --info` on Pegasus prints the tunnel line again: paste it into a laptop terminal and reload. `http://127.0.0.1:6007` works where `localhost` resolves oddly. |
| The tunnel prints `connect failed: Connection refused` | The tunnel works, but no visualizer is running on that node. | Start `gw1b viz` again, then reload. |
| The tunnel prints `connect failed: Name or service not known` | The node name in the tunnel command is not a node. | Use the line from `gw1b jupyter --info` unchanged. |
| The tunnel ends with `Address already in use` or `cannot listen to port` | An older tunnel is still open on the laptop. | Close that terminal, then run the line again. |
| `gw1b viz` ends with `OSError: [Errno 98] Address already in use` | A visualizer already uses port 6007 on that node: yours from another terminal, or another student's (the port is the same for everyone on a node). | Open http://localhost:6007: if it shows the run you want, use it. Otherwise use another port (below). |
| The page shows runs you did not ask for | Your tunnel reaches a visualizer that another student started on the same node. | Start your own on another port (below). |
| The page worked and then stopped | The Jupyter job reached its time limit (4 hours by default), and the visualizer ended with it. | Start again from step 1. The node is usually another one, so the tunnel is new too. |
| The page has no timeline under the tower | The browser kept the page of the earlier visualizer, or your `gw1b viz` was started before the update. | Reload with Ctrl-Shift-R (Cmd-Shift-R on a Mac). If it is still old, stop `gw1b viz` and start it again. |
| The timeline starts late or has gaps | Those checkpoints were deleted before anything read them. | Nothing brings them back. Start a watcher with the next run (next section). |

Another port, when 6007 is taken on your node. On Pegasus, written with the equals sign:

```bash
gw1b viz <run folder> --port=6107
```

The first lines it prints still say 6007; go by the last one, `[viz] serving on …`. On the laptop, with the node
name from the line `visualizer on <node>`: `ssh -N -L 6107:<node>:6107 <netid>@pegasus.arc.gwu.edu`, then open
http://localhost:6107. Any free port will do (6100 to 6199 is a quiet range); use the same number in all three
places.

## Keep the whole run: `gw1b viz --watch`

The trainer keeps the last `run.ckpt_keep` checkpoints (3) plus every `ckpt_keep_every`-th (GW-1B: every 5,000th).
A checkpoint that is deleted before anything looked at it leaves a hole in the timeline that cannot be filled later.
The server reads new checkpoints of the runs somebody has open; for a run that trains unattended, start the watcher:

```bash
gw1b viz --watch <run dir> --prompt "The students trained a language model on" --init
```

The run folder has to exist, so start the watcher as soon as the training job is running; before that the command
only prints its usage line. One watcher per run is enough. For a run that trains in a reservation, submit the
watcher from a shell where `GW1B_SBATCH_EXTRA` is not set: with `--reservation=…` in it the CPU job is sent to the
reservation as well and never starts.

It submits a CPU job (4 cores, 32 GB, `cpu` partition, up to 7 days; `GW1B_VIZ_WATCH_MEM=48G gw1b viz --watch …`
asks for more) that writes one frame per checkpoint until the
run's `summary.json` says it is finished: `gw1b log <jobid>` shows a line per frame, `gw1b cancel <jobid>` stops it,
frames written so far are kept. Start it when the run starts. Started late, it captures what is still on disk; the
first frame it writes is then compared with the previous checkpoint that survived, and the page says so
("Update since step 5,000"). Such a frame spans many more steps than the others, so its update is much larger: the
chart draws it as a wide column, and the colour and height scales are set by the frames with the usual spacing
(the wide ones saturate, the legend then reads "≥").

* `--prompt "…"` (repeatable) records a completion of that prompt in every frame, so the timeline also shows what
  the model writes at each checkpoint. Needs the run's tokenizer and the whole model in memory (GW-1B: ~8 GB).
* `--init` adds step 0: the initial weights, rebuilt from `config.yaml` and the run's seed (JAX's random numbers do
  not depend on the device; the tests compare it with what a sharded training job starts from). The earliest
  checkpoint that still exists is then shown as its change from random initialisation — the first checkpoint, if the
  watcher ran from the start. Needs the whole model in memory once.
* The prompts and `--init` are written to `<run>/viz/frames/capture.json`, and every later capture of the run uses
  them — a restarted watcher, or a server that writes a frame itself — so all frames of a run record the same
  things. To change them, pass new `--prompt`s (frames written from then on record those); to stop recording, delete
  the file.
* While the watcher runs (`watcher.json` in the same folder is its heartbeat), the servers showing the run leave new
  checkpoints to it and just show the frames as they arrive. If the watcher dies, they take over after three
  minutes, with the same settings.
* Frames go to `<run>/viz/frames`, with the permissions your umask gives them, like the checkpoints: other people's
  servers show them if they can read them. If you cannot write to the run directory they go to
  `$GW1B_SCRATCH/users/<netid>/viz-cache` instead (`$GW1B_VIZ_CACHE`), where only your own server sees them — so the
  watcher of a shared run should be started by someone who can write to it. Frames you write to your cache record
  no prompts unless you name some yourself.
* Without Slurm: `python -m gw1b.viz.timeline --run <run dir> --watch`. Without `--watch` it writes the missing
  frames of the checkpoints on disk and exits.

## Reading the tower

* **Slabs** are drawn to one scale. The depth of every slab is `d_model` (the residual stream); the width is the
  matrix's other dimension (`heads × head_dim`, `d_ff`, vocabulary). Area is therefore parameter count: the MLP wing
  is wide because three quarters of GW-1B's parameters are there. The panel on the right opens with the split.
* **Cells.** Every cell summarises a block of weights; the block edge is the same for all tensors of a run — the
  smallest power of two that leaves at most 56 cells along `d_model`. GW-1B: 32 × 32 = 1,024 weights per cell, and
  two columns of a Q, K or V slab are one attention head.
* **The embedding** (32,000 × 1,792) would be one and a half times as wide as the tower, so it is folded into rows
  of equal length (GW-1B: two rows of 16,000 token ids); row *k* holds the *k*-th part of the token ids. With tied embeddings the same slab returns on top, faded,
  as the output head.
* **The spine** between the two wings is the residual stream. The thin strips beside it are the RMSNorm gains of the
  block; the middle strip shows the residual vector of the current token during a forward pass.
* **Data flow lines** (View menu): along the front edge a block reads the stream into Q, K, V and into gate, up;
  along the back edge the results meet in O and in down, which write back to the stream.
* **Labels** drop out where they would collide; zoom in and they return.

Mouse: drag = orbit, right-drag or shift-drag = pan, wheel = zoom towards the pointer, click a slab = pin it and fly
there, click empty space = release. Keys: `Space` play/pause, `←` `→` previous/next checkpoint, `Home` `End`,
`R` reset the view, `G` play the forward pass, `Esc` release. The View menu has the light/dark switch (light is the
one for slides).

## The timeline

The dock under the tower is the run: validation loss (the line to read) over train loss, the learning rate, and
**update by block** — one column per checkpoint, one row per block (block 0 at the bottom, the embedding below it),
coloured by how far that block's matrices moved since the previous checkpoint, relative to their size. Ticks on the
step axis are checkpoints that have a frame; hollow ones are on disk and still being read.

* **Play** runs through the checkpoints (*Speed* = checkpoints per second). Between two checkpoints the weights are
  blended linearly; the update colours and the slab heights switch to the interval being crossed.
* Click or drag in the chart to move the playhead; hover for the numbers at a step, or for one cell of the update
  chart. **Checkpoint table** lists the same numbers per checkpoint and jumps to the row you click.
* **Height shows update size**: a slab's height and wall colour are the tensor's relative update
  `rms(w − w_prev) / rms(w)`, on a square-root scale up to the 98th percentile over the run. Early checkpoints stand
  tall; after the learning-rate decay the tower settles.

## Colours and scales

| Colour | cell value | ramp |
|---|---|---|
| **Weights, size** | RMS of the weights in the cell | blue |
| **Weights, sign** | mean of the weights in the cell | blue – grey – red |
| **Update, size** | RMS of `w − w_prev` in the cell | orange |
| **Update, sign** | mean of `w − w_prev` in the cell | blue – grey – red |
| **Update ÷ weights** | update size divided by weight size, per cell | orange |

Blue always means weights, orange always means updates, teal is the signal of a forward pass. Zero recedes into the
background in both themes.

| Scale | range | use it for |
|---|---|---|
| **Per tensor, this checkpoint** | each tile from its own 1st to 99th percentile | structure inside a matrix |
| **Per tensor, whole run** | each tile on one range for all checkpoints | watching a matrix grow or settle while the film plays |
| **All matrices together** | one range for every matrix at this checkpoint (the legend shows the numbers) | comparing layers; with *Update ÷ weights* at an early step the residual projections O and down stand out |

Hovering a slab fills the panel on the right: shape, statistics, the update since the previous checkpoint, the tile
enlarged, the distribution of the weights, and the tensor's update and RMS over all checkpoints.

## Run a prompt: the forward pass

The **Prompt** panel shows a completion for the checkpoint at the playhead:

* recorded ones (`--prompt` of the watcher or the server) exist for every frame, so the text changes as the
  timeline plays — from noise to words;
* with the live server, type any prompt and **Run prompt**: the server runs the checkpoint on the CPU
  (`gw1b/viz/trace.py`, a plain-numpy re-implementation of the model that the tests check against the JAX one;
  GW-1B: about half a second per token). This needs the checkpoint itself, so it works for the steps still on disk.

**Play forward pass** then animates the tokens one at a time (**One token** stops after each):

1. the input token lights up at its row of the embedding and moves to the spine;
2. floor by floor: the block reads the stream (norm → Q K V), mixes (→ O), writes back, then the same through the
   MLP; the strip in the spine shows the residual vector after the block (64 cells, blue negative, red positive, one
   scale per token); the tokens in the panel are shaded by that block's attention from the new token (mean over heads);
3. on the output head the next-token distribution rises as bars where those tokens sit in the vocabulary, the chosen
   one in teal; the panel lists the top 8;
4. the chosen token travels down to its row of the embedding: it is the next input.

*Time per block* sets the pace (GW-1B at 200 ms: 7 s per token).

## Pages to send around

```bash
gw1b python -m gw1b.viz.export --run <run dir> --site run-site/              # a folder for any static web server
gw1b python -m gw1b.viz.export --run <run dir> --html run.html --shrink 2    # one self-contained file
```

Both are built from the run's frames (checkpoints on disk without a frame are read first; `--no-capture` skips
that). They contain the timeline and the recorded completions; they cannot run new prompts.

* `--site` writes `index.html` (script inlined) and `data/` (one `.png` + `.json` per checkpoint, fetched as the
  film plays), so a whole run fits at full detail: GW-1B's 38 checkpoints are about 165 MB.
  Try it with `python -m http.server -d run-site`.
* `--html` inlines everything (three.js, the script, the atlases as base64) and opens from a laptop's disk without
  server or internet. Keep it small: `--shrink 2` pools 2 × 2 cells into one (a quarter of the bytes; 4 and 8 also
  work), `--every 2` keeps every second checkpoint, `--steps 500,5000,9500` picks them. GW-1B with
  `--shrink 2 --every 2`: about 28 MB. With `--every`, the update channels still describe each kept checkpoint's
  last interval, not the gap to the previous kept one.
* `--prompt "…"` adds a completion for the latest checkpoint. A run whose frames record no prompt yet records
  this one from then on.
* `--note "…"` puts a line next to the run's name (what the reader is looking at); `--title "…"` sets the page
  title, by default `<run> — GW1B model visualizer`.
* On a slow connection to the live server, open `http://localhost:6007/?shrink=2`.

`python -m gw1b.viz.export --run <run dir> [--step N --compare M --out file.json]` still writes one checkpoint as
JSON tiles, the format before the timeline (`/api/export` serves it), for notebooks that read it.

## What it costs at GW-1B size

Times and sizes were measured on Pegasus on the GW-1B production run (November 27, 2026: the watcher job on a `cpu`
node, 4 cores, one recorded prompt). Memory was not measured there; the job ran within its 32 GB. The memory column
is an estimate from checkpoints with GW-1B's tensor shapes and half its depth, made off the cluster.

| | time | memory (estimated) | disk |
|---|---|---|---|
| step 0, rebuilt from the config and the seed (`--init`) | 6.0 s | | 2.8 MB |
| one frame with one recorded completion (this checkpoint and the previous one, read a module at a time) | 19 to 24.5 s | ~1.5 GB without a completion, ~8 GB with one (the whole model) | 4.2 MB |
| the watcher's first round with `--init` and a prompt (the initial weights are held next to the checkpoint) | | ~15 GB | |
| the 20B-token run, 38 checkpoints | | | ~165 MB |

The reader restores one module at a time (embedding, block 0, block 1, …) with Orbax's partial restore, from this
checkpoint and from the one it is compared with, so memory does not grow with depth.

## How it works

* `gw1b/viz/timeline.py` — frames. `<run>/viz/frames/layout.json` (the tensors, their tiles, where each tile sits in
  the atlas; once per run), `step-000009500.png` (the atlas: all tiles in one RGBA image, 8 bits per channel:
  R = RMS of the weights, G = mean, B = RMS of the update, A = mean of the update) and `step-000009500.json` (per
  tensor the value range behind each channel, statistics, a histogram; the metrics at that step; the recorded
  completions). Tiles are stored with `d_model` along y whatever the orientation of the array. Magnitudes are
  quantised on a square-root scale between the tile's minimum and maximum, `lo + (q/255)² · (hi − lo)`; signed
  channels linearly around 127. `capture()` writes the missing frames, `watch()` keeps doing it, `shrink_frame()`
  pools a frame. `capture.json` (what the frames of the run record) and `watcher.json` (the heartbeat of a running
  watcher) sit next to the frames.
* `gw1b/viz/server.py` — stdlib HTTP server: `/api/runs`, `/api/timeline?run=` (layout + a summary per frame +
  which checkpoints are on disk), `/api/frame?run=&step=&part=png|json`, `/api/metrics?run=`, `/api/generate`,
  `/api/export`, and the static page. A background thread captures new checkpoints of the runs a page asked about
  in the last hour, unless a watcher is doing that (`--no-capture` turns it off).
* `gw1b/viz/trace.py` — the model in ~120 lines of numpy (RMSNorm, RoPE, GQA attention with a KV cache, SwiGLU, tied
  head) with every intermediate exposed; `trace_generate` records residual stream, attention and the distribution
  per generated token; `compact_trace` is the form stored in a frame.
* `gw1b/viz/export.py` — reading a checkpoint as plain arrays (`load_params`), the pages (`write_site`,
  `write_html`), the JSON export.
* `gw1b/viz/static/` — the page: `index.html` and `viz.js` (three.js r160 + OrbitControls, vendored under `vendor/`,
  MIT). One shader draws every slab from the two atlases around the playhead; the frame PNGs are decoded in the page
  (the alpha channel is data, which a canvas would premultiply). `window.gw1b` in the browser console holds the
  state.

Ideas students can add: attention per head (the trace already has the maximum over heads) drawn on the Q/K/V slabs;
the optimizer's second moments (`opt` in the checkpoint) as a sixth colour; MLP neuron activations per token; two
runs side by side on one step axis (Team 3's schedules); probe accuracy per layer as a strip next to the spine
(Team 5).
