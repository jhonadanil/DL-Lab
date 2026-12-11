/** Convierte el dibujo en una entrada tipo MNIST: recorta, escala a 20x20, centra por centro de masa en 28x28. */
export const SIZE = 280;

export function toMnist(src) {
  const d = src.getContext("2d").getImageData(0, 0, SIZE, SIZE).data;
  let x0 = SIZE, y0 = SIZE, x1 = -1, y1 = -1;
  for (let y = 0; y < SIZE; y++) for (let x = 0; x < SIZE; x++) if (d[(y * SIZE + x) * 4] > 20) {
    if (x < x0) x0 = x; if (x > x1) x1 = x; if (y < y0) y0 = y; if (y > y1) y1 = y;
  }
  if (x1 < 0) return null;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, s = 20 / Math.max(bw, bh);
  const t = document.createElement("canvas");
  t.width = t.height = 28;
  const c = t.getContext("2d");
  c.imageSmoothingQuality = "high";
  c.fillStyle = "#000"; c.fillRect(0, 0, 28, 28);
  c.drawImage(src, x0, y0, bw, bh, (28 - bw * s) / 2, (28 - bh * s) / 2, bw * s, bh * s);
  const px = c.getImageData(0, 0, 28, 28).data;
  let m = 0, mx = 0, my = 0;
  for (let i = 0; i < 784; i++) { const v = px[i * 4]; m += v; mx += v * (i % 28); my += v * Math.floor(i / 28); }
  const sx = Math.round(13.5 - mx / m), sy = Math.round(13.5 - my / m);
  const out = new Float32Array(784);
  for (let i = 0; i < 784; i++) {
    const x = (i % 28) - sx, y = Math.floor(i / 28) - sy;
    if (x >= 0 && x < 28 && y >= 0 && y < 28) out[i] = px[(y * 28 + x) * 4] / 255;
  }
  return out;
}

