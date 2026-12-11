export const css = (name) => getComputedStyle(document.documentElement).getPropertyValue(name).trim();

/** Mapa de color divergente (azul - blanco - rojo) para pesos; v en [-1, 1]. */
export function diverging(v) {
  const t = Math.max(-1, Math.min(1, v));
  if (t >= 0) return [255, Math.round(255 * (1 - t * 0.8)), Math.round(255 * (1 - t * 0.85))];
  return [Math.round(255 * (1 + t * 0.85)), Math.round(255 * (1 + t * 0.55)), 255];
}
