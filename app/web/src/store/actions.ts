// What changes the state: reading the registry, choosing a model, following a model while its files and weights load.
import { api, ApiError, splitKey } from '../api/client'
import { getState, setState } from './store'

const say = (e: unknown) => (e instanceof ApiError || e instanceof Error ? e.message : String(e))
let timer: number | undefined

/** Ask which models the registry holds and open one: ?model=id@version if the address names it, else the default. */
export async function loadModels(): Promise<void> {
  try {
    const models = await api.models()
    const want = new URLSearchParams(location.search).get('model')
    const pick = models.find((m) => m.key === want) ?? models.find((m) => m.default) ?? models[0]
    setState({ models, problem: pick ? null : 'The registry of this server lists no model.' })
    if (pick) selectModel(pick.key, false)
  } catch (e) {
    setState({ problem: say(e) })
    timer = window.setTimeout(loadModels, 10000)
  }
}

export function selectModel(key: string, remember = true): void {
  if (getState().current === key) return
  setState({ current: key, detail: null, trace: null, token: 0, layer: 0, step: null, problem: null })
  if (remember) { // the address then opens this model again, and can be sent to someone
    const url = new URL(location.href)
    url.searchParams.set('model', key)
    history.replaceState(null, '', url)
  }
  void refreshDetail()
}

/** Read the open model's description again; while its files or weights are on their way, keep asking. */
export async function refreshDetail(): Promise<void> {
  window.clearTimeout(timer)
  const key = getState().current
  if (!key) return
  try {
    const detail = await api.model(...splitKey(key))
    if (getState().current !== key) return
    setState({ detail, problem: null })
    if (detail.state === 'fetching' || detail.state === 'loading') timer = window.setTimeout(refreshDetail, 3000)
    else if (detail.state === 'error') timer = window.setTimeout(refreshDetail, 30000) // the server tries again, too
  } catch (e) {
    if (getState().current !== key) return
    setState({ problem: say(e) })
    timer = window.setTimeout(refreshDetail, 10000)
  }
}
