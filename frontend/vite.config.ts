import react from '@vitejs/plugin-react'
import { defineConfig } from 'vitest/config'

export default defineConfig({
  plugins: [react()],
  server: {
    host: '127.0.0.1',
    // The API runs separately (scripts/serve_api.py). Forwarding /api to it keeps the
    // browser on one origin, so no CORS setup is needed.
    proxy: { '/api': process.env.ZEITNOT_API_URL ?? 'http://127.0.0.1:8000' },
  },
  test: { environment: 'jsdom' },
})
