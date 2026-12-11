import { useEffect, useMemo, useRef, useState } from "react";
import Cv from "../lib/Cv.jsx";
import { css } from "../lib/util.js";
import { createMLP, trainBatch, predict, rng, gauss, accuracy } from "../lib/nn.js";

const R = 1.25; // los datos viven en [-R, R]²

function makeData(kind, noise, seed) {
  const r = rng(seed), pts = [];
  const n = 100;
  for (let k = 0; k < 2; k++) for (let i = 0; i < n; i++) {
    let x, y;
    if (kind === "circles") {
      const a = r() * 6.283, rad = k === 0 ? 0.1 + r() * 0.4 : 0.75 + r() * 0.3;
      x = Math.cos(a) * rad; y = Math.sin(a) * rad;
    } else if (kind === "xor") {
      x = (r() * 2 - 1) * 1.05; y = (r() * 2 - 1) * 1.05;
      const c = x * y > 0 ? 0 : 1;
      if (c !== k) { x = -x; }
    } else if (kind === "spiral") {
      const t = (i / n) * 3.2 + 0.25, a = t * 2 + k * Math.PI;
      x = Math.cos(a) * t * 0.33; y = Math.sin(a) * t * 0.33;
    } else {
      x = (k ? 0.5 : -0.5) + gauss(r) * 0.28; y = (k ? 0.35 : -0.35) + gauss(r) * 0.28;
    }
    pts.push({ x: x + gauss(r) * noise, y: y + gauss(r) * noise, c: k });
  }
  // mezcla y separa 70 % entrenamiento / 30 % test
  for (let i = pts.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [pts[i], pts[j]] = [pts[j], pts[i]]; }
  const cut = Math.floor(pts.length * 0.7);
  return { train: pts.slice(0, cut), test: pts.slice(cut) };
}

const DATASETS = { circles: "Círculos", xor: "XOR", spiral: "Espiral", blobs: "Dos nubes" };

function Slider({ label, value, set, min, max, step = 1, fmt = (v) => v }) {
  return (
    <label className="ctrl">
      <span>{label}</span>
      <input type="range" min={min} max={max} step={step} value={value} onChange={(e) => set(+e.target.value)} />
      <output>{fmt(value)}</output>
    </label>
  );
}

export default function Playground({ theme }) {
  const [kind, setKind] = useState("circles");
  const [noise, setNoise] = useState(0.05);
  const [seed, setSeed] = useState(1);
  const [layers, setLayers] = useState(2);
  const [neurons, setNeurons] = useState(6);
  const [act, setAct] = useState("tanh");
  const [lr, setLr] = useState(0.3);
  const [running, setRunning] = useState(false);
  const [tick, setTick] = useState(0);

  const data = useMemo(() => makeData(kind, noise, seed), [kind, noise, seed]);
  const net = useRef(null);
  const hist = useRef({ tr: [], te: [] });

  const xs = (set) => set.map((p) => Float32Array.of(p.x, p.y));
  const train = useMemo(() => ({ X: xs(data.train), Y: data.train.map((p) => p.c) }), [data]);
  const test = useMemo(() => ({ X: xs(data.test), Y: data.test.map((p) => p.c) }), [data]);

  // reinicia la red cuando cambia la configuración o los datos
  useEffect(() => {
    net.current = createMLP([2, ...Array(layers).fill(neurons), 2], act, seed + 11);
    hist.current = { tr: [], te: [] };
    setRunning(false);
    setTick((t) => t + 1);
  }, [layers, neurons, act, data, seed]);

  const lossOf = (set) => {
    let l = 0;
    set.X.forEach((x, i) => { l -= Math.log(predict(net.current, x)[set.Y[i]] + 1e-9); });
    return l / set.X.length;
  };

  const step = (epochs) => {
    for (let e = 0; e < epochs; e++) {
      const tr = trainBatch(net.current, train.X, train.Y, lr);
      hist.current.tr.push(tr);
      hist.current.te.push(lossOf(test));
    }
    setTick((t) => t + 1);
  };

  const stepRef = useRef(step);
  stepRef.current = step;
  useEffect(() => {
    if (!running) return;
    let id;
    const loop = () => { stepRef.current(4); id = requestAnimationFrame(loop); };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running]);

  const toPx = (v, size) => ((v + R) / (2 * R)) * size;

  const drawBoundary = (ctx, w, h) => {
    const blue = css("--blue"), red = css("--red"), text = css("--text"), base = css("--base");
    ctx.clearRect(0, 0, w, h);
    if (!net.current) return;
    const N = 48;
    const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    const A = rgb(blue), B = rgb(red);
    const im = new ImageData(N, N);
    for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) {
      const x = ((i + 0.5) / N) * 2 * R - R, y = R - ((j + 0.5) / N) * 2 * R;
      const p = predict(net.current, Float32Array.of(x, y))[1];
      const c = A.map((a, k) => Math.round(a + (B[k] - a) * p));
      im.data.set([c[0], c[1], c[2], Math.round(255 * (0.1 + Math.abs(p - 0.5) * 0.5))], (j * N + i) * 4);
    }
    const off = document.createElement('canvas'); off.width = off.height = N;
    off.getContext('2d').putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.drawImage(off, 0, 0, w, h);
    const dot = (p, hollow) => {
      ctx.beginPath(); ctx.arc(toPx(p.x, w), h - toPx(p.y, h), 4, 0, 7);
      if (hollow) { ctx.strokeStyle = p.c ? red : blue; ctx.lineWidth = 2; ctx.fillStyle = base; ctx.fill(); ctx.stroke(); }
      else { ctx.fillStyle = p.c ? red : blue; ctx.fill(); ctx.strokeStyle = text; ctx.lineWidth = 0.6; ctx.stroke(); }
    };
    data.train.forEach((p) => dot(p, false));
    data.test.forEach((p) => dot(p, true));
  };

  const drawLoss = (ctx, w, h) => {
    const blue = css("--blue"), red = css("--red"), sub = css("--sub"), surf = css("--surface");
    ctx.clearRect(0, 0, w, h);
    const { tr, te } = hist.current;
    ctx.strokeStyle = surf; ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
    ctx.fillStyle = sub; ctx.font = "11px 'Geist Variable', system-ui";
    if (tr.length < 2) { ctx.fillText("Pulsa «Entrenar» para ver la pérdida", 12, h / 2); return; }
    const max = Math.max(0.8, ...tr.slice(0, 30), ...te.slice(0, 30));
    const line = (arr, color) => {
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath();
      arr.forEach((v, i) => {
        const x = (i / (arr.length - 1)) * (w - 8) + 4, y = h - 6 - (Math.min(v, max) / max) * (h - 12);
        i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
      });
      ctx.stroke();
    };
    line(tr, blue); line(te, red);
    ctx.fillStyle = blue; ctx.fillText("entrenamiento", 10, 14);
    ctx.fillStyle = red; ctx.fillText("test", 100, 14);
  };

  const drawNet = (ctx, w, h) => {
    const sizes = net.current?.sizes; if (!sizes) return;
    const text = css("--text"), blue = css("--blue"), red = css("--red"), surf = css("--surface"), base = css("--base"), sub = css("--sub");
    ctx.clearRect(0, 0, w, h);
    const colX = (l) => 36 + (l * (w - 72)) / (sizes.length - 1);
    const pos = (l, i) => [colX(l), ((i + 1) * h) / (sizes[l] + 1)];
    let m = 1e-6; net.current.W.forEach((W) => W.forEach((v) => { if (Math.abs(v) > m) m = Math.abs(v); }));
    for (let l = 0; l < sizes.length - 1; l++) for (let j = 0; j < sizes[l + 1]; j++) for (let i = 0; i < sizes[l]; i++) {
      const wv = net.current.W[l][j * sizes[l] + i];
      ctx.strokeStyle = wv > 0 ? blue : red; ctx.globalAlpha = 0.15 + 0.85 * Math.abs(wv) / m;
      ctx.lineWidth = 0.4 + 2.6 * Math.abs(wv) / m;
      ctx.beginPath(); ctx.moveTo(...pos(l, i)); ctx.lineTo(...pos(l + 1, j)); ctx.stroke();
    }
    ctx.globalAlpha = 1;
    const labels = [["x", "y"], null, ["azul", "rojo"]];
    sizes.forEach((n, l) => { for (let i = 0; i < n; i++) {
      const [x, y] = pos(l, i);
      ctx.beginPath(); ctx.arc(x, y, 9, 0, 7); ctx.fillStyle = base; ctx.fill(); ctx.lineWidth = 2; ctx.strokeStyle = surf; ctx.stroke();
      const lb = l === 0 ? labels[0][i] : l === sizes.length - 1 ? labels[2][i] : null;
      if (lb) { ctx.fillStyle = sub; ctx.font = "11px 'Geist Variable', system-ui"; ctx.textAlign = l === 0 ? "right" : "left"; ctx.fillText(lb, l === 0 ? x - 14 : x + 14, y + 4); }
    } });
    ctx.fillStyle = text;
  };

  const e = hist.current.tr.length;
  const trAcc = net.current ? accuracy(net.current, train.X, train.Y) : 0;
  const teAcc = net.current ? accuracy(net.current, test.X, test.Y) : 0;
  const params = net.current ? net.current.W.reduce((s, w) => s + w.length, 0) + net.current.b.reduce((s, b) => s + b.length, 0) : 0;

  return (
    <>
      <h1>Entrenar una red neuronal</h1>
      <p className="lead">
        La red empieza con pesos al azar y, en cada época, los ajusta un poquito para equivocarse menos (descenso del gradiente + retropropagación). Cambia la arquitectura y comprueba qué problemas puede resolver.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "minmax(280px, 330px) 1fr", alignItems: "start" }}>
        <div className="grid">
          <div className="card">
            <h2>Datos</h2>
            <div className="row">
              <select value={kind} onChange={(ev) => setKind(ev.target.value)}>
                {Object.entries(DATASETS).map(([k, v]) => <option key={k} value={k}>{v}</option>)}
              </select>
              <button className="btn ghost" onClick={() => setSeed((s) => s + 1)}>Nuevos puntos</button>
            </div>
            <Slider label="Ruido" value={noise} set={setNoise} min={0} max={0.3} step={0.01} fmt={(v) => v.toFixed(2)} />
          </div>
          <div className="card">
            <h2>Red</h2>
            <Slider label="Capas ocultas" value={layers} set={setLayers} min={0} max={3} />
            <Slider label="Neuronas / capa" value={neurons} set={setNeurons} min={1} max={8} />
            <label className="ctrl"><span>Activación</span>
              <select value={act} onChange={(ev) => setAct(ev.target.value)}>
                <option value="tanh">tanh</option><option value="relu">ReLU</option><option value="sigmoid">sigmoide</option>
              </select>
            </label>
            <Slider label="Tasa de aprendizaje" value={lr} set={setLr} min={0.01} max={1} step={0.01} fmt={(v) => v.toFixed(2)} />
            <div className="row" style={{ marginTop: 12 }}>
              <button className="btn" onClick={() => setRunning((r) => !r)}>{running ? "Pausar" : "Entrenar"}</button>
              <button className="btn ghost" disabled={running} onClick={() => step(1)}>+1 época</button>
              <button className="btn ghost" onClick={() => { net.current = createMLP([2, ...Array(layers).fill(neurons), 2], act, Math.floor(Math.random() * 1e6)); hist.current = { tr: [], te: [] }; setRunning(false); setTick((t) => t + 1); }}>Reiniciar</button>
            </div>
            <p className="stat" style={{ marginTop: 12 }}>
              Época <b>{e}</b> · parámetros <b>{params}</b><br />
              Acierto: entrenamiento <b>{(trAcc * 100).toFixed(0)} %</b> · test <b>{(teAcc * 100).toFixed(0)} %</b>
            </p>
          </div>
        </div>
        <div className="grid">
          <div className="card">
            <h2>Frontera de decisión</h2>
            <div className="row" style={{ alignItems: "flex-start", gap: 18 }}>
              <Cv w={400} h={400} draw={drawBoundary} deps={[tick, data, theme]} />
              <div>
                <div className="legend" style={{ flexDirection: "column", gap: 6 }}>
                  <span><i style={{ background: "var(--blue)" }} />clase azul</span>
                  <span><i style={{ background: "var(--red)" }} />clase roja</span>
                  <span>● entrenamiento</span>
                  <span>○ test (no se usa para aprender)</span>
                </div>
              </div>
            </div>
            {layers === 0 && <p className="note">Sin capas ocultas la red es una regresión logística: solo puede separar con una línea recta. Prueba a añadir capas en «Círculos» o «XOR».</p>}
          </div>
          <div className="grid cols">
            <div className="card"><h2>Pérdida</h2><Cv w={300} h={150} draw={drawLoss} deps={[tick, theme]} />
              <p className="note">Si la de test sube mientras la de entrenamiento baja, hay sobreajuste.</p></div>
            <div className="card"><h2>La red por dentro</h2><Cv w={300} h={190} draw={drawNet} deps={[tick, layers, neurons, theme]} />
              <p className="note">Azul: peso positivo · rojo: negativo · grosor: magnitud.</p></div>
          </div>
        </div>
      </div>
    </>
  );
}
