// Entrena un autoencoder 784-64-2-64-784 con MNIST. El cuello de botella de 2 números
// permite dibujar el "espacio latente" y generar dígitos nuevos desde el decodificador.
// Uso: node scripts/train-autoencoder.mjs <carpeta con los 4 ficheros idx>
import fs from "node:fs";
import path from "node:path";
import { createMLP, enableAdam, trainBatch, forward, serialize, rng } from "../src/lib/nn.js";

const dir = process.argv[2];
if (!dir) { console.error("Indica la carpeta con los ficheros idx de MNIST"); process.exit(1); }
const readImages = (f, max) => {
  const b = fs.readFileSync(path.join(dir, f));
  const n = Math.min(b.readUInt32BE(4), max);
  return Array.from({ length: n }, (_, i) => Float32Array.from(b.subarray(16 + i * 784, 16 + (i + 1) * 784), (v) => v / 255));
};
const readLabels = (f, max) => Array.from(fs.readFileSync(path.join(dir, f)).subarray(8, 8 + max));

const N = 20000, EPOCHS = 24, BATCH = 32;
const X = readImages("train-images-idx3-ubyte", N);
const Xte = readImages("t10k-images-idx3-ubyte", 1500), Yte = readLabels("t10k-labels-idx1-ubyte", 1500);

const net = enableAdam(createMLP([784, 64, 2, 64, 784], "tanh", 5, "sigmoid"));
const r = rng(11), idx = Array.from(X.keys()), history = [];
const mse = (set) => { let s = 0; for (const x of set) { const p = forward(net, x).a[4]; for (let i = 0; i < 784; i++) s += (p[i] - x[i]) ** 2; } return s / set.length / 784; };

for (let e = 0; e < EPOCHS; e++) {
  for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  const lr = e < 16 ? 0.002 : 0.0007;
  for (let s = 0; s + BATCH <= idx.length; s += BATCH) {
    const b = idx.slice(s, s + BATCH);
    trainBatch(net, b.map((i) => X[i]), b.map((i) => X[i]), lr);
  }
  const m = mse(Xte);
  history.push(+m.toFixed(5));
  console.log(`época ${e + 1}/${EPOCHS}  error de reconstrucción (test) ${m.toFixed(5)}`);
}

const out = path.resolve("public/models");
const model = serialize(net, 3);
model.history = history;
// posición de 1500 dígitos de test en el espacio latente (la 3.ª capa de activaciones)
model.latent = Xte.map((x, i) => { const z = forward(net, x).a[2]; return [+z[0].toFixed(3), +z[1].toFixed(3), Yte[i]]; });
fs.writeFileSync(path.join(out, "mnist-autoencoder.json"), JSON.stringify(model));
console.log("Guardado");
