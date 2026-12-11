import { useEffect, useMemo, useState } from "react";
import Cv from "../lib/Cv.jsx";
import { css, diverging } from "../lib/util.js";
import useLoop from "../lib/useLoop.js";

const KERNELS = {
  vertical: ["Bordes verticales", [-1, 0, 1, -2, 0, 2, -1, 0, 1]],
  horizontal: ["Bordes horizontales", [-1, -2, -1, 0, 0, 0, 1, 2, 1]],
  outline: ["Contorno (Laplaciano)", [-1, -1, -1, -1, 8, -1, -1, -1, -1]],
  blur: ["Desenfoque", [1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9, 1 / 9]],
  sharpen: ["Nitidez", [0, -1, 0, -1, 5, -1, 0, -1, 0]],
  identity: ["Identidad", [0, 0, 0, 0, 1, 0, 0, 0, 0]],
  custom: ["Personalizado", null],
};

function convolve(img, n, k, stride, pad) {
  const o = Math.floor((n + 2 * pad - 3) / stride) + 1, out = new Float32Array(o * o);
  for (let oy = 0; oy < o; oy++) for (let ox = 0; ox < o; ox++) {
    let s = 0;
    for (let ky = 0; ky < 3; ky++) for (let kx = 0; kx < 3; kx++) {
      const y = oy * stride - pad + ky, x = ox * stride - pad + kx;
      if (y >= 0 && y < n && x >= 0 && x < n) s += img[y * n + x] * k[ky * 3 + kx];
    }
    out[oy * o + ox] = s;
  }
  return { out, o };
}
const maxPool = (m, n) => { const o = Math.floor(n / 2), out = new Float32Array(o * o); for (let y = 0; y < o; y++) for (let x = 0; x < o; x++) out[y * o + x] = Math.max(m[2 * y * n + 2 * x], m[2 * y * n + 2 * x + 1], m[(2 * y + 1) * n + 2 * x], m[(2 * y + 1) * n + 2 * x + 1]); return { out, o }; };

/** Dibuja una matriz n×n como imagen ampliada. mode: "gray" (0..1) o "div" (valores con signo). */
function paint(ctx, m, n, size, mode, scale, mask = Infinity) {
  const t = document.createElement("canvas"); t.width = t.height = n;
  const im = new ImageData(n, n);
  for (let i = 0; i < n * n; i++) {
    let c;
    if (i >= mask) c = [128, 128, 128, 28];
    else if (mode === "gray") { const v = Math.round(Math.max(0, Math.min(1, m[i] / scale)) * 255); c = [v, v, v, 255]; }
    else c = [...diverging(m[i] / scale), 255];
    im.data.set(c, i * 4);
  }
  t.getContext("2d").putImageData(im, 0, 0);
  ctx.imageSmoothingEnabled = false; ctx.drawImage(t, 0, 0, size, size);
}
const maxAbs = (a) => { let m = 1e-6; for (const v of a) if (Math.abs(v) > m) m = Math.abs(v); return m; };

export default function Cnn({ theme }) {
  const [examples, setExamples] = useState([]);
  const [ex, setEx] = useState(0);
  const [kname, setKname] = useState("vertical");
  const [custom, setCustom] = useState([0, 1, 0, 1, -4, 1, 0, 1, 0]);
  const [stride, setStride] = useState(1);
  const [pad, setPad] = useState(0);
  const [relu, setRelu] = useState(true);
  const [pool, setPool] = useState(true);
  const [pos, setPos] = useState(0);
  const [playing, setPlaying] = useState(true);

  useEffect(() => { fetch("./models/mnist-examples.json").then((r) => r.json()).then(setExamples); }, []);

  const kernel = kname === "custom" ? custom : KERNELS[kname][1];
  const img = useMemo(() => (examples[ex] ? Float32Array.from(examples[ex].px, (v) => v / 255) : null), [examples, ex]);
  const conv = useMemo(() => (img ? convolve(img, 28, kernel, stride, pad) : null), [img, kernel, stride, pad]);
  const act = useMemo(() => (conv ? (relu ? conv.out.map((v) => Math.max(0, v)) : conv.out) : null), [conv, relu]);
  const pooled = useMemo(() => (act ? maxPool(act, conv.o) : null), [act, conv]);
  const total = conv ? conv.o * conv.o : 1;
  const p = Math.min(pos, total - 1);

  useEffect(() => { setPos(0); setPlaying(true); }, [ex, kname, custom, stride, pad]);
  useLoop(playing && !!conv, () => setPos((v) => { if (v >= total - 1) { setPlaying(false); return total - 1; } return v + Math.max(1, Math.round(total / 140)); }));

  const done = p >= total - 1;
  const oy = conv ? Math.floor(p / conv.o) : 0, ox = conv ? p % conv.o : 0;
  const patch = img && conv ? Array.from({ length: 9 }, (_, i) => { const y = oy * stride - pad + Math.floor(i / 3), x = ox * stride - pad + (i % 3); return y >= 0 && y < 28 && x >= 0 && x < 28 ? img[y * 28 + x] : 0; }) : [];
  const sum = patch.reduce((s, v, i) => s + v * kernel[i], 0);
  const S = 280;

  const drawInput = (ctx) => {
    ctx.clearRect(0, 0, S, S);
    if (!img) return;
    paint(ctx, img, 28, S, "gray", 1);
    const c = S / 28, x = (ox * stride - pad) * c, y = (oy * stride - pad) * c;
    ctx.strokeStyle = css("--red"); ctx.lineWidth = 3; ctx.strokeRect(x + 1.5, y + 1.5, 3 * c - 3, 3 * c - 3);
  };
  const drawConv = (ctx) => {
    ctx.clearRect(0, 0, S, S);
    if (!conv) return;
    paint(ctx, conv.out, conv.o, S, "div", maxAbs(conv.out), p + 1);
    const c = S / conv.o; ctx.strokeStyle = css("--red"); ctx.lineWidth = 2; ctx.strokeRect(ox * c, oy * c, c, c);
  };
  const drawAct = (ctx) => { ctx.clearRect(0, 0, S, S); if (act) paint(ctx, act, conv.o, S, relu ? "gray" : "div", maxAbs(act), done ? Infinity : p + 1); };
  const drawPool = (ctx) => { ctx.clearRect(0, 0, S, S); if (pooled) paint(ctx, pooled.out, pooled.o, S, relu ? "gray" : "div", maxAbs(pooled.out), done ? Infinity : 0); };

  const fmt = (v) => (Math.abs(v) < 0.005 ? "0" : v.toFixed(2));
  const cell = { padding: "3px 6px", textAlign: "right", fontVariantNumeric: "tabular-nums", fontSize: 12 };

  return (
    <>
      <h1>Convoluciones</h1>
      <p className="lead">
        Las redes convolucionales (CNN) no miran la imagen entera de golpe: deslizan un filtro pequeño (aquí 3×3) y en cada posición multiplican y suman. Cada filtro detecta un patrón distinto. Cambia el filtro y mira qué ve.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "minmax(250px, 290px) 1fr", alignItems: "start" }}>
        <div className="grid">
          <div className="card">
            <h2>Imagen</h2>
            <div className="digits">
              {examples.filter((_, i) => i % 4 === 0).map((e, i) => (
                <button key={i} onClick={() => setEx(i * 4)} style={ex === i * 4 ? { borderColor: "var(--accent)" } : null}><DigitThumb px={e.px} /></button>
              ))}
            </div>
          </div>
          <div className="card">
            <h2>Filtro 3×3</h2>
            <select value={kname} onChange={(e) => setKname(e.target.value)} style={{ width: "100%" }}>
              {Object.entries(KERNELS).map(([k, [n]]) => <option key={k} value={k}>{n}</option>)}
            </select>
            <div style={{ display: "grid", gridTemplateColumns: "repeat(3, 1fr)", gap: 4, marginTop: 10 }}>
              {kernel.map((v, i) => kname === "custom"
                ? <input key={i} type="number" step="0.5" value={v} onChange={(e) => setCustom(custom.map((c, j) => (j === i ? +e.target.value : c)))} style={{ width: "100%", padding: 6, background: "var(--base)", color: "var(--text)", border: "1px solid var(--border)", borderRadius: 8, font: "inherit", fontSize: 13, textAlign: "center" }} />
                : <div key={i} style={{ padding: "8px 0", textAlign: "center", borderRadius: 8, fontSize: 13, fontVariantNumeric: "tabular-nums", background: `rgb(${diverging(v / 2).join(",")})`, color: "#17171c" }}>{fmt(v)}</div>)}
            </div>
            <p className="note">Rojo: suma. Azul: resta. El filtro «bordes verticales» responde cuando a un lado hay tinta y al otro no.</p>
          </div>
          <div className="card">
            <h2>Opciones</h2>
            <label className="ctrl"><span>Paso (stride)</span><input type="range" min={1} max={2} value={stride} onChange={(e) => setStride(+e.target.value)} /><output>{stride}</output></label>
            <label className="ctrl"><span>Relleno</span><input type="range" min={0} max={1} value={pad} onChange={(e) => setPad(+e.target.value)} /><output>{pad}</output></label>
            <label className="row" style={{ fontSize: 13, margin: "8px 0" }}><input type="checkbox" checked={relu} onChange={(e) => setRelu(e.target.checked)} /> ReLU (quita los negativos)</label>
            <label className="row" style={{ fontSize: 13 }}><input type="checkbox" checked={pool} onChange={(e) => setPool(e.target.checked)} /> Max-pooling 2×2</label>
            <div className="row" style={{ marginTop: 12 }}>
              <button className="btn" onClick={() => { if (done) setPos(0); setPlaying((v) => !v); }}>{playing ? "Pausar" : done ? "Repetir" : "Reproducir"}</button>
              <input type="range" min={0} max={total - 1} value={p} onChange={(e) => { setPlaying(false); setPos(+e.target.value); }} style={{ flex: 1, minWidth: 80 }} />
            </div>
          </div>
        </div>
        <div className="grid">
          <div className="card">
            <div className="row" style={{ alignItems: "flex-start", gap: 20 }}>
              <div><h2>1 · Entrada</h2><Cv w={S} h={S} draw={drawInput} deps={[img, ox, oy, stride, pad, theme]} /></div>
              <div><h2>2 · Mapa de activación</h2><Cv w={S} h={S} draw={drawConv} deps={[conv, p, theme]} /></div>
            </div>
            <div style={{ marginTop: 14 }}>
              <h2>En esta posición</h2>
              <div className="row" style={{ gap: 18, alignItems: "center" }}>
                <table style={{ borderCollapse: "collapse" }}><tbody>{[0, 1, 2].map((r) => <tr key={r}>{[0, 1, 2].map((c) => <td key={c} style={cell}>{fmt(patch[r * 3 + c] ?? 0)}</td>)}</tr>)}</tbody></table>
                <span>×</span>
                <table style={{ borderCollapse: "collapse" }}><tbody>{[0, 1, 2].map((r) => <tr key={r}>{[0, 1, 2].map((c) => <td key={c} style={cell}>{fmt(kernel[r * 3 + c])}</td>)}</tr>)}</tbody></table>
                <span>=</span>
                <b style={{ fontSize: 20, color: sum >= 0 ? "var(--red)" : "var(--blue)" }}>{sum.toFixed(2)}</b>
              </div>
              <p className="note">Parche de la imagen × filtro, sumado: ese número es un píxel del mapa de activación.</p>
            </div>
          </div>
          <div className="card">
            <div className="row" style={{ alignItems: "flex-start", gap: 20 }}>
              <div><h2>3 · {relu ? "Tras ReLU" : "Sin ReLU"}</h2><Cv w={S / 2 + 40} h={S / 2 + 40} draw={(ctx) => { ctx.save(); ctx.scale((S / 2 + 40) / S, (S / 2 + 40) / S); drawAct(ctx); ctx.restore(); }} deps={[act, p, relu, theme]} /></div>
              {pool && <div><h2>4 · Max-pooling 2×2</h2><Cv w={S / 2 + 40} h={S / 2 + 40} draw={(ctx) => { ctx.save(); ctx.scale((S / 2 + 40) / S, (S / 2 + 40) / S); drawPool(ctx); ctx.restore(); }} deps={[pooled, done, relu, theme]} /></div>}
            </div>
            <p className="note">El max-pooling se queda con el valor más alto de cada bloque 2×2: la imagen se hace {pooled ? `${pooled.o}×${pooled.o}` : "más pequeña"} pero conserva dónde ha saltado el detector. Una CNN real apila muchas capas así, con decenas de filtros que aprende sola.</p>
          </div>
        </div>
      </div>
    </>
  );
}

function DigitThumb({ px }) {
  return <Cv w={32} h={32} deps={[px]} draw={(ctx, w, h) => {
    const t = document.createElement("canvas"); t.width = t.height = 28;
    const im = new ImageData(28, 28);
    for (let i = 0; i < 784; i++) im.data.set([px[i], px[i], px[i], 255], i * 4);
    t.getContext("2d").putImageData(im, 0, 0); ctx.imageSmoothingEnabled = false; ctx.drawImage(t, 0, 0, w, h);
  }} />;
}
