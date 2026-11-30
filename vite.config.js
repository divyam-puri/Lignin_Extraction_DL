import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  build: {
    rolldownOptions: {
      output: {
        // Keep recharts and its CommonJS helpers (es-toolkit) in one chunk.
        // When they are split across the lazy-loaded page chunks, Rolldown 1.0.x
        // emits `var require_identity = require_identity()`, which crashes
        // /predict and /compare with "n is not a function".
        codeSplitting: {
          groups: [
            {
              name: 'charts',
              test: /node_modules[\\/](recharts|es-toolkit|victory-vendor|d3-[^\\/]+|decimal\.js-light|@reduxjs|redux|reselect|immer|eventemitter3)[\\/]/,
            },
          ],
        },
      },
    },
  },
})
