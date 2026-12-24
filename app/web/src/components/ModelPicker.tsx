// The model picker: every entry of the registry, as GET /api/v1/models lists them. Choosing one opens its tower.
import { selectModel } from '../store/actions'
import { useStore } from '../store/store'

export function ModelPicker() {
  const models = useStore((s) => s.models)
  const current = useStore((s) => s.current)
  return (
    <label className="field" id="modelfield">
      <span>Model</span>
      <select id="model" aria-label="Model" value={current ?? ''} disabled={!models.length}
        onChange={(e) => selectModel(e.target.value)}>
        {models.length === 0 && <option value="">…</option>}
        {models.map((m) => (
          <option key={m.key} value={m.key} title={m.key}>{m.name}</option>
        ))}
      </select>
    </label>
  )
}

/** Under the prompt: what a visitor should know about the weights before pressing Run. */
export function ModelNote() {
  const detail = useStore((s) => s.detail)
  if (!detail || !detail.capabilities.includes('generate')) return null
  const text = {
    fetching: '',
    ready: '',
    loading: 'The weights of this model are loading into memory. A prompt you run now starts when they are ready.',
    idle: 'The weights of this model are not in memory. The first prompt loads them, which can take a few minutes.',
    error: detail.error ?? 'The weights of this model could not be loaded.',
  }[detail.state]
  return text ? <p className="note" id="modelnote" role="status">{text}</p> : null
}
