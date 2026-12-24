import { createRoot } from 'react-dom/client'
import App from './App'
import './styles.css'

// Without <StrictMode>: in development it mounts every component twice, and the 3D scene keeps one WebGL context
// on one canvas for the life of the page.
createRoot(document.getElementById('root')!).render(<App />)
