// What the 3D scene asks for, answered from /api/v1. The scene (src/scene/tower.js) still speaks of a "run" with a
// timeline, metrics, frames and a generate call, as it did against the class's own server; here a run is a model
// version, id@version.
import type { TowerSource } from '../scene/tower.js'
import { api, ApiError, splitKey } from './client'
import type { ModelDetail, Timeline } from './types'

const sleep = (ms: number) => new Promise((resolve) => setTimeout(resolve, ms))

/** `detailOf` gives the model's description (the page already has it); `onModelUsed` says a prompt reached the server. */
export function towerSource(detailOf: (key: string) => ModelDetail | null, onModelUsed: () => void): TowerSource {
  const timelines = new Map<string, Promise<Timeline>>()
  const timelineOf = (key: string): Promise<Timeline> => {
    let t = timelines.get(key)
    if (!t) {
      t = api.timeline(...splitKey(key))
      t.catch(() => timelines.delete(key)) // a failed request is asked again next time
      timelines.set(key, t)
    }
    return t
  }
  return {
    kind: 'server',
    async timeline(key) {
      const detail = detailOf(key)
      if (!detail?.layout) throw new Error('This model version was published without a training timeline, so there is no tower to draw.')
      const t = await timelineOf(key)
      return {
        run: detail.name, note: t.note, layout: detail.layout, frames: t.frames, total_steps: t.total_steps,
        tokens_per_step: t.tokens_per_step, pending: [], on_disk: t.weights_step == null ? [] : [t.weights_step],
        weights_step: t.weights_step, can_generate: detail.capabilities.includes('generate'), limits: detail.limits,
      }
    },
    metrics: async (key) => (await timelineOf(key)).metrics,
    async frame(key, step) {
      const [id, version] = splitKey(key)
      const [header, png] = await Promise.all([api.frameHeader(id, version, step), api.frameImage(id, version, step)])
      return { header, png }
    },
    async generate(key, _step, prompt, maxNew, temperature, say) {
      const [id, version] = splitKey(key)
      const started = Date.now()
      for (;;) {
        try {
          // compact: the arrays of every token as bytes; what the scene reads from a recorded frame, too
          const trace = await api.generate(id, version, { prompt, max_new_tokens: maxNew, temperature, trace: 'compact' })
          onModelUsed()
          return trace
        } catch (e) {
          const code = e instanceof ApiError ? e.code : ''
          const minutes = Math.floor((Date.now() - started) / 60000)
          const sofar = minutes ? ` (${minutes} min so far)` : ''
          if (minutes >= 30) throw e
          if (code === 'busy') { // other prompts are ahead: ask again when the server says
            say(`Other prompts are ahead of yours. It runs as soon as the model is free${sofar}.`)
            await sleep(((e as ApiError).retryAfter ?? 10) * 1000)
          } else if (code === 'loading' || code === 'fetching') { // that request made the server load the weights
            say(`The model's weights are loading. Your prompt runs as soon as they are ready${sofar}.`)
            onModelUsed() // the page now follows the model's state
            for (let state = ''; state !== 'ready';) {
              await sleep(1000)
              const detail = detailOf(key)
              state = detail?.state ?? ''
              if (state === 'error') throw new Error(detail?.error ?? 'The model could not be loaded.')
              if (Date.now() - started > 30 * 60000) throw e
            }
          } else throw e
        }
      }
    },
  }
}
