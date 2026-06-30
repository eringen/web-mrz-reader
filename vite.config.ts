import { defineConfig } from 'vite';
import { resolve, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));

export default defineConfig(({ mode }) => mode === 'demo' ? {
  base: '/workbench/web-mrz-reader/',
  plugins: [{
    name: 'demo-analytics',
    apply: 'build',
    transformIndexHtml() {
      // Preserve the existing eringen.com analytics in the deployed demo only.
      return [
        { tag: 'script', attrs: { src: '/public/analytics.js', defer: true }, injectTo: 'head' },
        {
          tag: 'script',
          attrs: {
            src: 'https://nanolytica.org/nanolytica.js',
            'data-site-id': '7247837a-b94a-4a63-bb84-d199f11d3d5b',
            defer: true,
          },
          injectTo: 'head',
        },
      ];
    },
  }],
  build: {
    outDir: 'demo-dist',
  },
} : {
  build: {
    copyPublicDir: false,
    lib: {
      entry: {
        'web-mrz-reader': resolve(__dirname, 'src/index.ts'),
        parsers: resolve(__dirname, 'src/parsers.ts'),
      },
      name: 'WebMRZ',
      formats: ['es'],
      fileName: (_format, entryName) => `${entryName}.js`,
    },
    rollupOptions: {
      external: ['tesseract.js'],
      output: {
        globals: {
          'tesseract.js': 'Tesseract',
        },
      },
    },
  },
});
