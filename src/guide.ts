import type { ScanRegion } from './capture.js';

/** A compositor-driven sweep that never becomes part of the OCR snapshot. */
export function createScanGuide(region: ScanRegion) {
  const element = document.createElement('div');
  element.className = 'web-mrz-guide';
  element.setAttribute('aria-hidden', 'true');
  element.style.cssText = `position:absolute;pointer-events:none;box-sizing:border-box;overflow:hidden;border:2px dashed #4ade80;left:${region.left * 100}%;top:${region.top * 100}%;width:${region.width * 100}%;height:${region.height * 100}%`;

  // Keep styles with their reader so unmounting also cleans up the style element.
  const style = document.createElement('style');
  style.textContent = `
    @keyframes web-mrz-sweep {
      from { transform: translateY(0); }
      to { transform: translateY(100%); }
    }
    .web-mrz-scanline {
      position:absolute;left:4%;top:0;width:92%;height:calc(100% - 2px);
      animation:web-mrz-sweep 1.25s ease-in-out infinite alternate;
    }
    .web-mrz-scanline::before {
      content:'';display:block;height:2px;border-radius:1px;
      background:#4ade80;box-shadow:0 0 8px #4ade80;
    }
    .web-mrz-scanline[hidden] { display:none; }
    @media (prefers-reduced-motion: reduce) {
      .web-mrz-scanline { animation:none;transform:translateY(50%); }
    }
  `;
  const line = document.createElement('div');
  line.className = 'web-mrz-scanline';
  line.hidden = true;
  line.style.animationPlayState = 'paused';
  element.appendChild(style);
  element.appendChild(line);
  return {
    element,
    setScanning(active: boolean) {
      line.hidden = !active;
      line.style.animationPlayState = active ? 'running' : 'paused';
    },
  };
}
