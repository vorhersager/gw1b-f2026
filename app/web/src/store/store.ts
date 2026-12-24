// The page's state outside the 3D scene: which models exist, which one is open, and where the forward pass is.
// One object, changed only through setState; components read it with useStore(selector).
import { useSyncExternalStore } from 'react'
import type { ModelDetail, ModelSummary, Trace } from '../api/types'

export interface State {
  models: ModelSummary[]
  current: string | null // the open model version, id@version
  detail: ModelDetail | null // its description; `state` says whether its weights are in memory
  problem: string | null // the server could not be reached, or the model could not be opened
  trace: Trace | null // the completion the scene shows (recorded with a checkpoint, or just run)
  token: number // the new token the forward pass is at
  layer: number // the block it is in, or was in last
  step: number | null // the training step under the playhead
  theme: number // goes up when the colours change, so canvases redraw
}

let state: State = {
  models: [], current: null, detail: null, problem: null, trace: null, token: 0, layer: 0, step: null, theme: 0,
}
const listeners = new Set<() => void>()

export const getState = (): State => state

export function setState(change: Partial<State>): void {
  state = { ...state, ...change }
  for (const listener of listeners) listener()
}

function subscribe(listener: () => void): () => void {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

/** The selected part of the state; the component draws again when that part changes. Select a value that stays the
 *  same object while unchanged (a field of the state, not a new array or object). */
export function useStore<T>(select: (s: State) => T): T {
  return useSyncExternalStore(subscribe, () => select(state))
}
