// The eight requests of /api/v1. No other file of the page knows an address, and none of them names a network:
// the path carries a registry entry (id, version), and sizes come with the answers.
import type {
  Activations, Attention, GenerateBody, Health, ModelDetail, ModelSummary, Timeline, Trace,
} from './types'

// relative to the page, so it also works behind a proxy that serves the app under a path
const BASE = new URL('api/v1/', document.baseURI).toString()

/** An answer that is not a success: the server's sentence, its one-word code and, if it said so, when to ask again. */
export class ApiError extends Error {
  status: number
  code: string
  retryAfter: number | null

  constructor(message: string, status: number, code: string, retryAfter: number | null) {
    super(message)
    this.name = 'ApiError'
    this.status = status
    this.code = code
    this.retryAfter = retryAfter
  }
}

async function send(path: string, init?: RequestInit): Promise<Response> {
  let r: Response
  try {
    r = await fetch(BASE + path, init)
  } catch {
    throw new ApiError('The server did not answer. Check the connection and try again.', 0, 'network', null)
  }
  if (r.ok) return r
  let body: { error?: string; code?: string } | null = null
  try {
    body = await r.json()
  } catch {
    /* not JSON: a proxy's own error page */
  }
  const wait = Number(r.headers.get('Retry-After'))
  throw new ApiError(body?.error || `The server answered ${r.status} ${r.statusText}.`, r.status, body?.code || 'http_error',
    Number.isFinite(wait) && wait > 0 ? wait : null)
}

const get = async <T>(path: string, signal?: AbortSignal): Promise<T> => (await send(path, { signal })).json()
const model = (id: string, version: string) => `models/${encodeURIComponent(id)}/${encodeURIComponent(version)}`

export const api = {
  models: async (): Promise<ModelSummary[]> => (await get<{ models: ModelSummary[] }>('models')).models,
  model: (id: string, version: string) => get<ModelDetail>(model(id, version)),
  timeline: (id: string, version: string) => get<Timeline>(`${model(id, version)}/timeline`),
  frameHeader: (id: string, version: string, step: number) => get<unknown>(`${model(id, version)}/timeline/${step}`),
  frameImage: async (id: string, version: string, step: number): Promise<Uint8Array> =>
    new Uint8Array(await (await send(`${model(id, version)}/timeline/${step}?part=png`)).arrayBuffer()),
  generate: async (id: string, version: string, body: GenerateBody): Promise<Trace> =>
    (await send(`${model(id, version)}/generate`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body),
    })).json(),
  attention: (trace: string, layer: number, token: number, signal?: AbortSignal) =>
    get<Attention>(`traces/${encodeURIComponent(trace)}/attention?layer=${layer}&token=${token}`, signal),
  activations: (trace: string, layer: number | 'final', token: number, cells: number | 'full' = 64) =>
    get<Activations>(`traces/${encodeURIComponent(trace)}/activations?layer=${layer}&token=${token}&cells=${cells}`),
  health: () => get<Health>('health'),
}

/** id@version -> [id, version] */
export function splitKey(key: string): [string, string] {
  const i = key.lastIndexOf('@')
  return [key.slice(0, i), key.slice(i + 1)]
}
