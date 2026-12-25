---
title: GW-1B visualizer
sdk: docker
app_port: 7860
short_description: Prompt a 1.15B-parameter model and watch it work, in 3D
header: mini
models:
  - GW1B/GW-1B-Base
---

# The GW model visualizer

A web app that shows a GW language model as a 3D tower of its weight matrices, replays its training run checkpoint
by checkpoint, and runs a prompt on the published weights while the forward pass climbs the tower. It is the class
visualizer ([docs/VISUALIZER.md](../docs/VISUALIZER.md)) made public: the same 3D scene, served from one container
that Hugging Face can run as a Space.

Three parts, in this folder:

| Part | Where | What it is |
| --- | --- | --- |
| Model registry | `registry.yaml` | Which model versions exist and where their files are |
| API server | `server/` | The standard API `/api/v1`: token generation, attention maps, intermediate activations, the training timeline |
| Page | `web/` | A React app around the class's 3D scene. It asks the API and never names a network |

The lines between `---` at the top of this file are the Space's settings. Hugging Face reads them; GitHub shows
them as a table.

## Run it on a laptop

You need Python 3.11 or newer and Node.js 22. All commands start in `app/`. The image uses Python 3.12; the tests ran on 3.13.

```bash
pip install -r server/requirements.txt            # on Linux, first the CPU build of PyTorch: see the file's top
cd web && npm install && npm run build && cd ..   # builds the page into web/dist
hf auth login                                     # once, and only while the model repository is private
uvicorn server.main:app --port 7860
```

Open http://localhost:7860. The tower appears once the timeline is downloaded (about 75 MB for GW-1B). The prompt runs once
the weights are downloaded and loaded (2.3 GB; the page says so while it waits). http://localhost:7860/api/v1/docs
lists the requests and lets you try them.

To work on the page, leave the server running and start `npm run dev` in `web/`: http://localhost:5173 reloads on
every change and passes `/api` on to port 7860.

To run without any download, point a registry entry at a folder (`source: {path: ...}`) that holds the files listed
below, and start the server with `GW1B_REGISTRY=<that file>`.

## The registry

`registry.yaml` lists the model versions. The server reads it when it starts.

```yaml
models:
  - id: gw-1b                      # with the version, the name of this entry: gw-1b@1.0
    version: "1.0"                 # in quotes
    name: GW-1B, Fall 2026         # what the model picker shows
    default: true                  # the model the page opens with
    source:
      repo: GW1B/GW-1B-Base        # a Hugging Face model repository ...
      revision: v1.0               # ... at a tag. A published version never changes.
    engine: llama                  # which code runs it: a key of server/engines/__init__.py
    metadata:                      # free text for the page
      term: Fall 2026
```

A model version is a repository at a tag, with these files:

| Files | Written by | Used for |
| --- | --- | --- |
| `config.json`, `model.safetensors` | `python -m gw1b.export_hf` | The architecture and the weights |
| `tokenizer.json`, `tokenizer.model`, `tokenizer_config.json` | the release guide's tokenizer step | Prompts and token texts |
| `timeline/index.json`, `timeline/step-*.png`, `timeline/step-*.json` | the `data` folder of `python -m gw1b.viz.export --site` | The tower's colours at every checkpoint, the loss curves, the recorded completions |
| `gw1b/config.yaml`, `gw1b/summary.json` | the trainer | The step and the validation loss of the published weights |

### Add a model version

1. Publish its files to a model repository and tag them, as for GW-1B: `hf repos tag create ORG/REPO v2.0`.
2. Add an entry to `registry.yaml`. A new version of the same model keeps the `id`; a different model gets its own.
3. Upload this folder to the Space again. The page needs no change.

A mid-training checkpoint can be an entry too, for example `gw-1b@1.0-step5000` at its own tag.

A network that is not a Llama-style decoder needs a new engine: a subclass of `Engine` in `server/engines/`,
registered under a name. The API and the page stay as they are.

## The API

Every request starts with `/api/v1`. The path names a registry entry and nothing else about the model.

| Request | Answer |
| --- | --- |
| `GET /models` | Every registry entry, and whether its weights are in memory |
| `GET /models/{id}/{version}` | Architecture, limits, what the model can show, the layout of its tensors |
| `GET /models/{id}/{version}/timeline` | The recorded training steps and the loss curves |
| `GET /models/{id}/{version}/timeline/{step}` | One frame: its statistics as JSON, or its image with `?part=png` |
| `POST /models/{id}/{version}/generate` | Token generation: each new token, its eight most likely alternatives, a trace, a trace id |
| `GET /traces/{trace}/attention?layer=&token=` | Attention maps: every head of one block, for one new token |
| `GET /traces/{trace}/activations?layer=&token=` | Intermediate activations: the residual stream at one level, pooled (`cells=64`) or `cells=full` |
| `GET /health` | Whether a model is loaded |

```bash
curl -s localhost:7860/api/v1/models/gw-1b/1.0/generate -H 'Content-Type: application/json' \
     -d '{"prompt": "The students trained a language model on", "max_new_tokens": 16, "temperature": 0}'
```

- `trace` in the body is `summary` (arrays as numbers, the default), `compact` (the same as base64 bytes, what the
  page asks for) or `none` (tokens only).
- Sizes travel with the data: every answer states its blocks, heads, positions and cells.
- The model's description lists what it can show: `timeline`, `generate`, `attention`, `activations`.
- An error is always `{"error": "<a sentence>", "code": "<a word>"}`. `503` with `loading` means the weights are
  on their way; `410` with `trace_gone` means the server has dropped that trace, and the prompt must run again.
- A change that would break a request becomes `/api/v2`; `/api/v1` keeps answering.

## The page

`web/` is a Vite project with React and TypeScript.

| Folder in `web/src/` | Holds |
| --- | --- |
| `api/` | The eight requests (`client.ts`), their shapes (`types.ts`), and what the scene asks for (`towerSource.ts`). No other file knows an address |
| `scene/` | `tower.js`: the 3D scene, generated from `gw1b/viz/static/viz.js` by `web/tools/make_tower.py` |
| `components/` | The model picker and the attention view |
| `store/` | The page's state: the models, the open one, where the forward pass is |
| `Page.tsx`, `App.tsx` | The page's elements, and the wiring between scene and state |

The scene still draws the timeline, the chart, the tensor panel and the prompt panel itself, as in `gw1b viz`.
Turning them into React components is the next step; `make_tower.py` says when to stop generating `tower.js`.

## The container and the Space

`Dockerfile` builds one image in two stages: Node.js builds the page, then a Python image gets the server, the
registry and the built page. It listens on port 7860 and runs as user 1000, as a Docker Space requires.

1. On huggingface.co: New Space, SDK Docker, hardware CPU Basic, private. A Docker Space needs a paid plan.
2. While the model repository is private: Settings, Variables and secrets, New secret, name `HF_TOKEN`, value a
   read token. Type it there and nowhere else.
3. Upload this folder:

   ```bash
   hf upload OWNER/SPACE app . --repo-type space \
      --exclude "web/node_modules/*" --exclude "web/dist/*" --exclude "*__pycache__*" --exclude "*.pytest_cache*"
   ```

4. Watch the Space's Logs tab: `files ready`, then `weights loaded`. Check the page while the Space is private, then
   make it public. Once the model repository is public, delete the secret.

## Settings

Environment variables, all optional. On a Space: Settings, Variables and secrets.

| Variable | Default | Meaning |
| --- | --- | --- |
| `GW1B_MAX_NEW_TOKENS` | 64 | Most new tokens per request |
| `GW1B_MAX_PROMPT_TOKENS` | 256 | Longest prompt, in tokens |
| `GW1B_MAX_QUEUE` | 8 | Prompts that may wait for the model; further ones are told to try again |
| `GW1B_MAX_LOADED` | 1 | Models whose weights stay in memory |
| `GW1B_KEEP_TRACES`, `GW1B_TRACE_MB` | 8, 512 | Traces kept for attention and activation requests, and their memory |
| `GW1B_PRELOAD` | `default` | `none` loads no weights until the first prompt |
| `GW1B_REGISTRY`, `GW1B_WEB_DIST` | `registry.yaml`, `web/dist` | Other places for the registry and the built page |

## Tests

```bash
pip install -r server/requirements-dev.txt
python -m pytest server/tests           # on a random 3-block model built on the spot; no download
cd web && npm run lint && npm run build # the page: lint, type check, build
```

## What was measured, and what was not

On two CPU cores, with random weights in GW-1B's exact shape (1,151M parameters, the published file format) and
this server:

| | |
| --- | --- |
| Weights from disk into memory | 5 s, peak memory 5.7 GB |
| 32 new tokens after an 18-token prompt | 7.0 s, 217 ms a token; answer 177 kB (`compact`) |
| The longest request: 255-token prompt, 64 new tokens | 17 s; answer 1.1 MB |
| One attention answer | 28 heads × 49 positions: 3 ms, 13 kB |

On a 2M-parameter model exported with the class tools, this server chose the same 16 tokens as the class's own
tracer (`gw1b/viz/trace.py`) and gave the completion recorded in the timeline frame of that step.

The Docker image is built and started by the `app` workflow on GitHub: on December 24, 2026 it built in 94 s, and
the container answered `/api/v1/health` and served the page. It has not been built on a laptop.

Not run: anything on Hugging Face, and the real GW-1B weights.

## Limits of this first version

- One generation runs at a time; others wait in line, up to `GW1B_MAX_QUEUE`.
- With several entries and `GW1B_MAX_LOADED=1`, a prompt on another model first lets go of the loaded one. Two
  visitors on two models make the server load back and forth. More memory and `GW1B_MAX_LOADED=2` avoid that.
- A model version without `timeline/` answers the API but has no tower on the page.
- Frames are sent at full detail, about 4 MB each for GW-1B. The class page's `?shrink=2` is not offered here.
- This is a base model. It continues text and can write things that are wrong or offensive; the model card says so.
