// Entrena el MLP de MNIST (784-64-32-10) y lo guarda en public/models.
// Uso: node scripts/train-mnist.mjs <carpeta con los 4 ficheros idx>
import fs from "node:fs";
import path from "node:path";
import { createMLP, trainBatch, accuracy, serialize, rng } from "../src/lib/nn.js";

const dir = process.argv[2];
if (!dir) { console.error("Indica la carpeta con los ficheros idx de MNIST"); process.exit(1); }

const readImages = (f) => {
  const b = fs.readFileSync(path.join(dir, f));
  const n = b.readUInt32BE(4), px = 28 * 28;
  return Array.from({ length: n }, (_, i) => Float32Array.from(b.subarray(16 + i * px, 16 + (i + 1) * px), (v) => v / 255));
};
const readLabels = (f) => Array.from(fs.readFileSync(path.join(dir, f)).subarray(8));

const Xtr = readImages("train-images-idx3-ubyte"), Ytr = readLabels("train-labels-idx1-ubyte");
const Xte = readImages("t10k-images-idx3-ubyte"), Yte = readLabels("t10k-labels-idx1-ubyte");

const net = createMLP([784, 64, 32, 10], "relu", 7);
const r = rng(3);
const idx = Array.from(Xtr.keys());
const EPOCHS = 12, BATCH = 64;

for (let e = 0; e < EPOCHS; e++) {
  for (let i = idx.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [idx[i], idx[j]] = [idx[j], idx[i]]; }
  const lr = 0.1 * (e < 8 ? 1 : 0.4);
  let loss = 0, nb = 0;
  for (let s = 0; s + BATCH <= idx.length; s += BATCH) {
    const b = idx.slice(s, s + BATCH);
    loss += trainBatch(net, b.map((i) => Xtr[i]), b.map((i) => Ytr[i]), lr);
    nb++;
  }
  console.log(`época ${e + 1}/${EPOCHS}  pérdida ${(loss / nb).toFixed(4)}  test ${(accuracy(net, Xte, Yte) * 100).toFixed(2)}%`);
}

const out = path.resolve("public/models");
fs.mkdirSync(out, { recursive: true });
const model = serialize(net, 3);
model.testAccuracy = accuracy(net, Xte, Yte);
fs.writeFileSync(path.join(out, "mnist-mlp.json"), JSON.stringify(model));

// 40 dígitos de ejemplo del conjunto de test (4 por clase) para probar sin dibujar.
const ex = [];
for (let d = 0; d < 10; d++) {
  let c = 0;
  for (let i = 0; i < Xte.length && c < 4; i++) if (Yte[i] === d) { ex.push({ label: d, px: Array.from(Xte[i], (v) => Math.round(v * 255)) }); c++; }
}
fs.writeFileSync(path.join(out, "mnist-examples.json"), JSON.stringify(ex));
console.log("Guardado en", out);
