// What /api/v1 answers. The server's side of these shapes is app/server/main.py.

export interface ModelSummary {
  id: string
  version: string
  key: string // id@version
  name: string
  default: boolean
  engine: string
  source: { repo: string; revision: string } | { local: true }
  metadata: Record<string, unknown>
  state: ModelState
}

/** fetching: its small files are on their way. idle: files there, weights not in memory. loading: weights on their way. */
export type ModelState = 'fetching' | 'idle' | 'loading' | 'ready' | 'error'

export interface Architecture {
  n_layers: number
  d_model: number
  n_heads: number
  n_kv_heads: number
  head_dim: number
  d_ff: number
  vocab_size: number
  max_seq_len: number
  activation: string
  tie_embeddings: boolean
  n_params: number
}

export interface Limits {
  max_new_tokens: number
  max_prompt_tokens: number
  queue: number
}

export type Capability = 'timeline' | 'generate' | 'attention' | 'activations'

export interface ModelDetail extends ModelSummary {
  error: string | null
  step: number | null // the training step of the published weights
  training: Record<string, unknown>
  architecture: Architecture | null
  tokenizer: Record<string, unknown> | null
  limits: Limits
  capabilities: Capability[]
  layout: Layout | null // the tensors of the tower and where each sits in a frame's image
}

export interface Layout {
  atlas: [number, number]
  tensors: unknown[]
  model: Record<string, unknown>
  n_params: number
}

export interface Metrics {
  step: number[]
  loss: number[]
  lr: number[]
  gnorm: number[]
  val_step: number[]
  val_loss: number[]
}

export interface Timeline {
  model: { id: string; version: string }
  weights_step: number | null
  run?: string
  note?: string
  total_steps?: number
  tokens_per_step?: number
  steps: number[]
  frames: { step: number; probes?: { prompt: string; completion: string }[] }[]
  metrics: Metrics
}

export interface TokenText {
  id: number
  text: string
}

export interface TraceStep {
  position: number
  token: TokenText & { p: number }
  top: (TokenText & { p: number })[]
}

/** One completion. `trace_id` names it in the attention and activation requests; a completion recorded during
 *  training (it comes with a timeline frame) has none. */
export interface Trace {
  model?: { id: string; version: string }
  trace_id?: string | null
  step?: number | null
  prompt: string
  prompt_tokens: TokenText[]
  steps: TraceStep[]
  completion: string
  reached_eos: boolean
  seconds: number
}

export interface GenerateBody {
  prompt: string
  max_new_tokens: number
  temperature: number
  seed?: number
  trace?: 'summary' | 'compact' | 'none'
}

export interface Attention {
  trace_id: string
  layer: number
  layers: number
  token: number
  tokens: number
  predicts: TokenText
  heads: number
  positions: number
  context: TokenText[]
  weights: number[][] // [heads][positions]; every row sums to 1
  mean: number[]
}

export interface Activations {
  trace_id: string
  layer: number
  levels: number
  name: string
  token: number
  d_model: number
  cells: number
  values: number[]
  norm: number
}

export interface Health {
  ok: boolean
  default: string
  loaded: string[]
  models: { key: string; state: ModelState; error: string | null }[]
}
