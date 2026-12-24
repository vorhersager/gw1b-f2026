// The app: the page's elements, the 3D scene created on them once, and the wiring between the scene and the state.
import { useEffect, useRef } from 'react'
import { towerSource } from './api/towerSource'
import { Page } from './Page'
import { createTower, type Tower, type TowerEvents } from './scene/tower.js'
import { loadModels, refreshDetail } from './store/actions'
import { getState, setState, useStore } from './store/store'

export default function App() {
  const tower = useRef<Tower | null>(null)
  const opened = useRef<string | null>(null) // the model version the scene shows
  const waiting = useRef(false) // the status line holds a message of this file
  const current = useStore((s) => s.current)
  const detail = useStore((s) => s.detail)
  const problem = useStore((s) => s.problem)

  useEffect(() => { // once: the scene on the elements of <Page>, then the registry
    let scene: Tower
    try {
      scene = createTower({
        source: towerSource((key) => (getState().detail?.key === key ? getState().detail : null), () => void refreshDetail()),
        onEvent: (name, d) => {
          if (name === 'trace') setState({ trace: (d as TowerEvents['trace']).trace, token: 0, layer: 0 })
          else if (name === 'token') setState({ token: (d as TowerEvents['token']).token, layer: 0 }) // it starts at the bottom
          else if (name === 'layer') { // -1 between blocks: the state keeps the block the pass was in last
            if ((d as TowerEvents['layer']).layer >= 0) setState({ layer: (d as TowerEvents['layer']).layer })
          }
          else if (name === 'step') setState({ step: (d as TowerEvents['step']).step })
          else if (name === 'theme') setState({ theme: getState().theme + 1 })
        },
      })
    } catch {
      return // no WebGL: the scene has said so in its status line
    }
    tower.current = scene
    void loadModels()
    return () => {
      scene.dispose()
      tower.current = null
      opened.current = null
    }
  }, [])

  useEffect(() => { // show the chosen model as soon as the server has its files; until then, say what is happening
    const scene = tower.current
    if (!scene) return
    const say = (message: string, isError = false) => {
      scene.status(message, isError)
      waiting.current = true
    }
    if (opened.current && opened.current !== current) { // another model was chosen: the old completion goes at once
      scene.close()
      opened.current = null
    }
    if (problem) say(problem, true)
    else if (!current) say('Asking the server which models it has …')
    else if (!detail || detail.key !== current || detail.state === 'fetching') say(`Getting the files of ${detail?.name ?? 'the model'} …`)
    else if (detail.state === 'error' && !detail.layout) say(detail.error ?? 'This model could not be opened.', true)
    else if (opened.current !== current) {
      opened.current = current
      waiting.current = false
      document.title = `${detail.name} · GW model visualizer`
      void scene.open(current, detail.name)
    } else if (waiting.current) { // the server answers again and the model is already open
      waiting.current = false
      scene.status('')
    }
  }, [current, detail, problem])

  return <Page />
}
