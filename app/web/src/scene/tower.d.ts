// Types of tower.js, the 3D scene (plain JavaScript, moved over from gw1b/viz/static/viz.js).
import type { Layout, Limits, Metrics, Trace } from '../api/types'

/** A model version as the scene sees it: the layout of its tensors and one summary per recorded checkpoint. */
export interface TowerIndex {
  run: string
  note?: string
  layout: Layout
  frames: unknown[]
  total_steps?: number
  tokens_per_step?: number
  pending: number[]
  on_disk: number[]
  weights_step: number | null
  can_generate: boolean
  limits: Limits
}

/** Where the scene gets its data. `run` is a model version, id@version. */
export interface TowerSource {
  kind: 'server'
  timeline(run: string): Promise<TowerIndex>
  metrics(run: string): Promise<Metrics>
  frame(run: string, step: number): Promise<{ header: unknown; png: Uint8Array }>
  generate(run: string, step: number, prompt: string, maxNew: number, temperature: number,
    say: (message: string) => void): Promise<Trace>
}

/** What the scene reports: the completion it shows, the new token and the block the forward pass is at, the
 *  training step under the playhead, a change of colours. */
export interface TowerEvents {
  trace: { trace: Trace | null; step?: number }
  token: { token: number }
  layer: { layer: number } // -1 between blocks
  step: { step: number }
  theme: { theme: 'light' | 'dark' }
}

export interface Tower {
  /** Show a model version. `title` is what the status line calls it while it opens. */
  open(run: string, title?: string): Promise<void>
  /** Take the shown completion away, when another model version has been chosen and its files are still on their way. */
  close(): void
  /** A line over the scene; empty clears it. */
  status(message: string, isError?: boolean): void
  dispose(): void
}

export function createTower(options: {
  source: TowerSource
  onEvent?: <K extends keyof TowerEvents>(name: K, detail: TowerEvents[K]) => void
}): Tower
