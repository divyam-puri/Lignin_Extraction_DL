import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import fs from 'node:fs'
import path from 'node:path'
import { SITE_URL, PUBLIC_ROUTES } from './src/seo/routes.js'

const escapeHtml = (s) =>
  s.replace(/&/g, '&amp;').replace(/"/g, '&quot;').replace(/</g, '&lt;').replace(/>/g, '&gt;')

// After the build, write dist/<route>/index.html for every public route with that page's
// title, description and canonical URL already in the HTML (crawlers and link previews
// read these without running JavaScript), plus a sitemap.xml listing those routes.
function seoPages() {
  let outDir = 'dist'
  return {
    name: 'seo-pages',
    apply: 'build',
    configResolved(config) {
      outDir = path.resolve(config.root, config.build.outDir)
    },
    writeBundle() {
      const baseHtml = fs.readFileSync(path.join(outDir, 'index.html'), 'utf8')
      const today = new Date().toISOString().slice(0, 10)

      for (const [route, meta] of Object.entries(PUBLIC_ROUTES)) {
        const url = SITE_URL + route
        const title = escapeHtml(meta.title)
        const desc = escapeHtml(meta.description)
        const html = baseHtml
          .replace(/<title>[^<]*<\/title>/, `<title>${title}</title>`)
          .replace(/(<meta name="description" content=")[^"]*/, `$1${desc}`)
          .replace(/(<meta name="keywords" content=")[^"]*/, `$1${escapeHtml(meta.keywords)}`)
          .replace(/(<link rel="canonical" href=")[^"]*/, `$1${url}`)
          .replace(/(<meta property="og:title" content=")[^"]*/, `$1${title}`)
          .replace(/(<meta property="og:description" content=")[^"]*/, `$1${desc}`)
          .replace(/(<meta property="og:url" content=")[^"]*/, `$1${url}`)
          .replace(/(<meta name="twitter:title" content=")[^"]*/, `$1${title}`)
          .replace(/(<meta name="twitter:description" content=")[^"]*/, `$1${desc}`)
        const dir = path.join(outDir, route.slice(1))
        fs.mkdirSync(dir, { recursive: true })
        fs.writeFileSync(path.join(dir, 'index.html'), html)
      }

      const urls = Object.keys(PUBLIC_ROUTES)
        .map((route) => {
          const priority = route === '/' ? '1.0' : route === '/predict' ? '0.9' : '0.8'
          return `  <url>\n    <loc>${SITE_URL}${route}</loc>\n    <lastmod>${today}</lastmod>\n    <priority>${priority}</priority>\n  </url>`
        })
        .join('\n')
      fs.writeFileSync(
        path.join(outDir, 'sitemap.xml'),
        `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${urls}\n</urlset>\n`,
      )
    },
  }
}

// https://vite.dev/config/
export default defineConfig({
  plugins: [react(), seoPages()],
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
