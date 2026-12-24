// The attention view: for one block and one new token, what every head looks at. Rows are heads, columns are the
// tokens before the new one. The numbers come from GET /api/v1/traces/{trace}/attention, so the view draws whatever
// number of heads and positions the answer states.
import { useEffect, useRef, useState } from 'react'
import { api, ApiError } from '../api/client'
import type { Attention } from '../api/types'
import { useStore } from '../store/store'

type Mark = { head: number; position: number }
type Answer = { data: Attention | null; problem: string }

const show = (text: string) => text.replace(/<0x0A>|\n/g, '⏎') // as the scene writes a token: newlines show
const percent = (x: number) => (100 * x).toFixed(100 * x < 1 ? 2 : 1) + '%'
const rgb = (hex: string) => [1, 3, 5].map((i) => parseInt(hex.trim().slice(i, i + 2), 16))
const NONE = new Map<string, Answer>()
const largest = (a: Attention) => Math.max(1e-9, ...a.weights.map((row) => Math.max(...row)))

function draw(canvas: HTMLCanvasElement, a: Attention | null, mark: Mark | null): void {
  const dpr = Math.min(2, window.devicePixelRatio || 1)
  const width = canvas.clientWidth || 318 // the side column's inner width
  const heads = a?.heads ?? 0
  const row = heads ? Math.max(3, Math.min(14, Math.floor(196 / heads))) : 0
  const height = Math.max(28, heads * row)
  canvas.width = Math.round(width * dpr)
  canvas.height = Math.round(height * dpr)
  canvas.style.height = `${height}px`
  const g = canvas.getContext('2d')
  if (!g) return
  g.setTransform(dpr, 0, 0, dpr, 0, 0)
  const css = getComputedStyle(document.documentElement)
  const low = rgb(css.getPropertyValue('--panel-2')), high = rgb(css.getPropertyValue('--signal'))
  g.fillStyle = css.getPropertyValue('--panel-2')
  g.fillRect(0, 0, width, height)
  if (!a) return
  const col = width / a.positions, top = largest(a)
  for (let h = 0; h < a.heads; h++) {
    for (let p = 0; p < a.positions; p++) {
      const w = Math.min(1, a.weights[h][p] / top) // the largest weight of this map gets the full colour
      if (w < 0.004) continue
      g.fillStyle = `rgb(${low.map((c, i) => Math.round(c + (high[i] - c) * w)).join(',')})`
      g.fillRect(p * col, h * row, Math.max(1, col - (col > 5 ? 1 : 0)), row - (row > 5 ? 1 : 0))
    }
  }
  if (mark && mark.head < a.heads && mark.position < a.positions) {
    g.strokeStyle = css.getPropertyValue('--ink')
    g.lineWidth = 1
    g.strokeRect(mark.position * col + 0.5, mark.head * row + 0.5, Math.max(1, col - 1), row - 1)
  }
}

/** The map itself. It draws when it appears and whenever the numbers, the pointed cell or the colours change. */
function Heatmap({ data, mark, theme, onMark }: {
  data: Attention | null; mark: Mark | null; theme: number; onMark: (mark: Mark | null) => void
}) {
  const canvas = useRef<HTMLCanvasElement>(null)
  useEffect(() => {
    if (canvas.current) draw(canvas.current, data, mark)
  }, [data, mark, theme])
  const point = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!data) return
    const r = e.currentTarget.getBoundingClientRect()
    const position = Math.min(data.positions - 1, Math.max(0, Math.floor(((e.clientX - r.left) / r.width) * data.positions)))
    const head = Math.min(data.heads - 1, Math.max(0, Math.floor(((e.clientY - r.top) / r.height) * data.heads)))
    if (!mark || mark.head !== head || mark.position !== position) onMark({ head, position })
  }
  return (
    <canvas id="attnmap" ref={canvas} role="img" onPointerMove={point} onPointerLeave={() => onMark(null)}
      aria-label={data ? `Attention of the ${data.heads} heads of block ${data.layer} over the ${data.positions} tokens before new token ${data.token + 1}` : 'Attention by head'} />
  )
}

export function AttentionView() {
  const detail = useStore((s) => s.detail)
  const trace = useStore((s) => s.trace)
  const passToken = useStore((s) => s.token)
  const passLayer = useStore((s) => s.layer)
  const theme = useStore((s) => s.theme)
  const [follow, setFollow] = useState(true)
  const [pick, setPick] = useState({ trace: '', layer: 0, token: 0 }) // what the two menus say, for one completion
  // the answers of one completion, by "block/token", and the newest of them: it stays on screen while the next loads
  const [kept, setKept] = useState<{ trace: string; answers: Map<string, Answer>; newest: string }>(
    () => ({ trace: '', answers: new Map(), newest: '' }))
  const asked = useRef<{ trace: string; keys: Set<string> }>({ trace: '', keys: new Set() })
  const [mark, setMark] = useState<Mark | null>(null)

  const traceId = trace?.trace_id ?? null
  const steps = trace?.steps ?? []
  const layers = detail?.architecture?.n_layers ?? 0
  const mine = pick.trace === traceId ? pick : { layer: 0, token: 0 } // a new completion starts at its first block
  // with Follow, the view is where the forward pass is
  const layer = Math.min(follow ? passLayer : mine.layer, Math.max(0, layers - 1))
  const token = Math.min(follow ? passToken : mine.token, Math.max(0, steps.length - 1))
  const answers = kept.trace === traceId ? kept.answers : NONE
  const answer = answers.get(`${layer}/${token}`)
  const ahead = follow && layer + 1 < layers ? layer + 1 : layer // with Follow, the block the pass reaches next

  useEffect(() => { // ask for what is shown and, one block ahead of the pass, for what comes next; each once
    if (!traceId) return
    if (asked.current.trace !== traceId) asked.current = { trace: traceId, keys: new Set() }
    const keys = asked.current.keys
    for (const l of new Set([layer, ahead])) {
      const k = `${l}/${token}`
      if (keys.has(k)) continue
      keys.add(k)
      const keep = (a: Answer) => setKept((old) => ({
        trace: traceId,
        answers: new Map(old.trace === traceId ? old.answers : NONE).set(k, a),
        newest: a.data ? k : old.trace === traceId ? old.newest : '',
      }))
      api.attention(traceId, l, token).then((data) => keep({ data, problem: '' })).catch((e: unknown) => {
        const gone = e instanceof ApiError && e.code === 'trace_gone'
        if (!gone) keys.delete(k) // a failed request is asked again when the view comes back to it
        keep({ data: null, problem: gone ? 'The server no longer keeps this completion. Run the prompt again to see its attention.'
          : e instanceof Error ? e.message : String(e) })
      })
    }
  }, [traceId, layer, ahead, token])

  if (detail && !detail.capabilities.includes('attention')) return null // a model that cannot fill the panel has none

  const choose = (change: { layer?: number; token?: number }) => {
    setPick({ trace: traceId ?? '', layer, token, ...change })
    setFollow(false)
  }
  const toggleFollow = (on: boolean) => {
    if (!on) setPick({ trace: traceId ?? '', layer, token }) // the view stays where the pass was
    setFollow(on)
  }

  let body
  if (!trace) {
    body = <p className="note">Run a prompt to see which earlier tokens each attention head looks at.</p>
  } else if (!traceId) {
    body = <p className="note">This completion was recorded during training, with the mean over the heads only (the shading
      above). Run a prompt to see every head.</p>
  } else {
    // while an answer is on its way, the map keeps the one that arrived before it
    const data = answer ? answer.data : answers.get(kept.newest)?.data ?? null
    const seen = mark && data && mark.head < data.heads && mark.position < data.positions ? mark : null
    body = (
      <>
        <div className="row">
          <label className="field"><span>Block</span>
            <select id="attnlayer" value={layer} onChange={(e) => choose({ layer: Number(e.target.value) })}>
              {Array.from({ length: layers }, (_, k) => <option key={k} value={k}>{k}</option>)}
            </select></label>
          <label className="field"><span>New token</span>
            <select id="attntoken" value={token} onChange={(e) => choose({ token: Number(e.target.value) })}>
              {steps.map((s, k) => <option key={k} value={k}>{`${k + 1}: ${show(s.token.text)}`}</option>)}
            </select></label>
        </div>
        <label className="check"><input type="checkbox" id="attnfollow" checked={follow}
          onChange={(e) => toggleFollow(e.target.checked)} /><span>Follow the forward pass</span></label>
        <Heatmap data={data} mark={mark} theme={theme} onMark={setMark} />
        <p className="note readout" id="attnreadout">
          {answer?.problem || (!data ? 'Loading …' : seen
            ? `Head ${seen.head} puts ${percent(data.weights[seen.head][seen.position])} on “${show(data.context[seen.position].text)}”, position ${seen.position}.`
            : `Block ${data.layer}, predicting “${show(data.predicts.text)}”. Rows: ${data.heads} heads. Columns: the ${data.positions} tokens before it, the newest on the right. The darkest cell is ${percent(largest(data))}.`)}
        </p>
      </>
    )
  }
  return (
    <section id="attn">
      <h2>Attention <small>by head</small></h2>
      {body}
    </section>
  )
}
