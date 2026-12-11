// Red neuronal feedforward (MLP) en JS puro. Sirve tanto en el navegador como en Node,
// así que el mismo código entrena el modelo de MNIST y el "playground" de la web.

export function rng(seed = 1) {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

export function gauss(r) {
  return Math.sqrt(-2 * Math.log(r() + 1e-12)) * Math.cos(2 * Math.PI * r());
}

const ACT = {
  relu: { f: (z) => (z > 0 ? z : 0), d: (z) => (z > 0 ? 1 : 0) },
  tanh: { f: Math.tanh, d: (z) => 1 - Math.tanh(z) ** 2 },
  sigmoid: { f: (z) => 1 / (1 + Math.exp(-z)), d: (z) => { const s = 1 / (1 + Math.exp(-z)); return s * (1 - s); } },
};

/** sizes = [entradas, ...ocultas, salidas]. W[l] es una matriz (sizes[l+1] x sizes[l]) aplanada. */
export function createMLP(sizes, act = "relu", seed = 1, out = "softmax") {
  const r = rng(seed);
  const W = [], b = [];
  for (let l = 0; l < sizes.length - 1; l++) {
    const nin = sizes[l], nout = sizes[l + 1];
    const scale = act === "relu" ? Math.sqrt(2 / nin) : Math.sqrt(1 / nin);
    const w = new Float32Array(nin * nout);
    for (let i = 0; i < w.length; i++) w[i] = gauss(r) * scale;
    W.push(w);
    b.push(new Float32Array(nout));
  }
  return { sizes, act, out, W, b };
}

export function softmax(z) {
  let m = -Infinity;
  for (const v of z) if (v > m) m = v;
  const e = new Float32Array(z.length);
  let s = 0;
  for (let i = 0; i < z.length; i++) { e[i] = Math.exp(z[i] - m); s += e[i]; }
  for (let i = 0; i < e.length; i++) e[i] /= s;
  return e;
}

/** Devuelve las activaciones de cada capa (a[0] = entrada, a[última] = probabilidades). */
export function forward(net, x) {
  const f = ACT[net.act].f;
  const L = net.sizes.length - 1;
  const a = [x], z = [null];
  for (let l = 0; l < L; l++) {
    const nin = net.sizes[l], nout = net.sizes[l + 1];
    const W = net.W[l], bb = net.b[l], prev = a[l];
    const zl = new Float32Array(nout);
    for (let j = 0; j < nout; j++) {
      let s = bb[j];
      const off = j * nin;
      for (let i = 0; i < nin; i++) s += W[off + i] * prev[i];
      zl[j] = s;
    }
    z.push(zl);
    a.push(l === L - 1 ? (net.out && net.out !== "softmax" ? zl.map(ACT[net.out].f) : softmax(zl)) : zl.map(f));
  }
  return { a, z };
}

export function predict(net, x) {
  const { a } = forward(net, x);
  return a[a.length - 1];
}

/**
 * Un paso de SGD con un minibatch. ys[i] puede ser una clase (softmax + entropía cruzada)
 * o un vector objetivo (salida sigmoide + entropía cruzada binaria, p. ej. un autoencoder).
 * Devuelve la pérdida media.
 */
export function trainBatch(net, xs, ys, lr) {
  const L = net.sizes.length - 1;
  const df = ACT[net.act].d;
  const gW = net.W.map((w) => new Float32Array(w.length));
  const gb = net.b.map((v) => new Float32Array(v.length));
  let loss = 0;
  for (let n = 0; n < xs.length; n++) {
    const { a, z } = forward(net, xs[n]);
    const p = a[L];
    let delta = Float32Array.from(p);
    if (typeof ys[n] === "number") { loss -= Math.log(p[ys[n]] + 1e-9); delta[ys[n]] -= 1; }
    else { const t = ys[n]; for (let i = 0; i < p.length; i++) { loss -= t[i] * Math.log(p[i] + 1e-9) + (1 - t[i]) * Math.log(1 - p[i] + 1e-9); delta[i] -= t[i]; } }
    for (let l = L - 1; l >= 0; l--) {
      const nin = net.sizes[l], nout = net.sizes[l + 1];
      const prev = a[l], W = net.W[l];
      const next = l > 0 ? new Float32Array(nin) : null;
      for (let j = 0; j < nout; j++) {
        const d = delta[j];
        gb[l][j] += d;
        const off = j * nin;
        for (let i = 0; i < nin; i++) {
          gW[l][off + i] += d * prev[i];
          if (next) next[i] += W[off + i] * d;
        }
      }
      if (next) { for (let i = 0; i < nin; i++) next[i] *= df(z[l][i]); delta = next; }
    }
  }
  const k = 1 / xs.length;
  if (net.adam) {
    // Adam: cada peso tiene su propio paso, adaptado a la media y la varianza de su gradiente.
    const A = net.adam, t = ++A.t, c1 = 1 - 0.9 ** t, c2 = 1 - 0.999 ** t;
    const upd = (p, g, m, v) => { for (let i = 0; i < p.length; i++) { const gi = g[i] * k; m[i] = 0.9 * m[i] + 0.1 * gi; v[i] = 0.999 * v[i] + 0.001 * gi * gi; p[i] -= (lr * (m[i] / c1)) / (Math.sqrt(v[i] / c2) + 1e-8); } };
    for (let l = 0; l < L; l++) { upd(net.W[l], gW[l], A.mW[l], A.vW[l]); upd(net.b[l], gb[l], A.mb[l], A.vb[l]); }
  } else {
    for (let l = 0; l < L; l++) {
      const W = net.W[l], b = net.b[l];
      for (let i = 0; i < W.length; i++) W[i] -= lr * k * gW[l][i];
      for (let i = 0; i < b.length; i++) b[i] -= lr * k * gb[l][i];
    }
  }
  return loss / xs.length;
}

/** Activa Adam (usa tasas de aprendizaje pequeñas, ~0.001). */
export function enableAdam(net) {
  const z = (arr) => arr.map((a) => new Float32Array(a.length));
  net.adam = { t: 0, mW: z(net.W), vW: z(net.W), mb: z(net.b), vb: z(net.b) };
  return net;
}

export function accuracy(net, xs, ys) {
  let ok = 0;
  for (let n = 0; n < xs.length; n++) {
    const p = predict(net, xs[n]);
    let best = 0;
    for (let i = 1; i < p.length; i++) if (p[i] > p[best]) best = i;
    if (best === ys[n]) ok++;
  }
  return ok / xs.length;
}

export function serialize(net, digits = 3) {
  const round = (arr) => Array.from(arr, (v) => Math.round(v * 10 ** digits) / 10 ** digits);
  return { sizes: net.sizes, act: net.act, out: net.out, W: net.W.map(round), b: net.b.map(round) };
}

export function deserialize(json) {
  return { sizes: json.sizes, act: json.act, out: json.out, W: json.W.map((w) => Float32Array.from(w)), b: json.b.map((v) => Float32Array.from(v)) };
}
