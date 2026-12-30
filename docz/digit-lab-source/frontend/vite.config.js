import { defineConfig } from 'vite'
import tailwindcss from '@tailwindcss/vite'

export default defineConfig({
  plugins: [tailwindcss()],
  server: {
    host: '127.0.0.1',
    proxy: Object.fromEntries(['/health', '/features', '/preprocess', '/predict', '/cluster', '/clustering/models'].map(path => [path, 'http://127.0.0.1:8000'])),
  },
})

