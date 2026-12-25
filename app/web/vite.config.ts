import react from '@vitejs/plugin-react'
import { defineConfig } from 'vite'

export default defineConfig({
  plugins: [react()],
  base: './', // relative addresses in the built page: it works wherever a proxy puts it
  build: { chunkSizeWarningLimit: 1200 }, // one file of about 1 MB, most of it three.js; 270 kB over the wire
  server: {
    proxy: { '/api': 'http://localhost:7860' }, // `npm run dev` talks to the API server started in app/
  },
})
