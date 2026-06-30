import { defineConfig } from 'vite';
import { resolve, dirname } from 'path';
import { fileURLToPath } from 'url';

const __dirname = dirname(fileURLToPath(import.meta.url));

export default defineConfig({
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
