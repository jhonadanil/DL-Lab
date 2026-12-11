import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// base relativa: funciona en GitHub Pages (jhonadanil.github.io/DL-Lab/) y en local.
export default defineConfig({
  base: './',
  plugins: [react()],
})
