import { useEffect, useMemo, useRef, useState } from "react";
import Cv from "../lib/Cv.jsx";
import { css, diverging } from "../lib/util.js";
import { deserialize, forward } from "../lib/nn.js";
import { SIZE, toMnist } from "../lib/mnist.js";

function Digit({ px, size = 28 }) {
  return <Cv w={size} h={size} deps={[px]} draw={(ctx, w, h) => {
    const im = new ImageData(28, 28);
    for (let i = 0; i < 784; i++) { const v = px[i]; im.data.set([v, v, v, 255], i * 4); }
    const t = document.createElement("canvas"); t.width = t.height = 28; t.getContext("2d").putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = false; ctx.drawImage(t, 0, 0, w, h);
  }} />;
}

const norm = (a) => { let m = 1e-6; for (const v of a) if (Math.abs(v) > m) m = Math.abs(v); return m; };

export default function Mnist({ theme }) {
  const [net, setNet] = useState(null);
  const [acc, setAcc] = useState(null);
  const [examples, setExamples] = useState([]);
  const [input, setInput] = useState(null);
  const cv = useRef(null);
  const drawing = useRef(false);
  const last = useRef(null);

  useEffect(() => {
    fetch("./models/mnist-mlp.json").then((r) => r.json()).then((j) => { setNet(deserialize(j)); setAcc(j.testAccuracy); });
    fetch("./models/mnist-examples.json").then((r) => r.json()).then(setExamples);
  }, []);

  const clear = () => {
    const c = cv.current.getContext("2d");
    c.fillStyle = "#000"; c.fillRect(0, 0, SIZE, SIZE);
    setInput(null);
  };
  useEffect(() => { clear(); }, []);

  const pos = (e) => {
    const r = cv.current.getBoundingClientRect();
    return [((e.clientX - r.left) / r.width) * SIZE, ((e.clientY - r.top) / r.height) * SIZE];
  };
  const stroke = (e) => {
    const c = cv.current.getContext("2d");
    const p = pos(e);
    c.strokeStyle = "#fff"; c.fillStyle = "#fff"; c.lineWidth = 22; c.lineCap = c.lineJoin = "round";
    c.beginPath(); c.moveTo(...(last.current ?? p)); c.lineTo(...p); c.stroke();
    last.current = p;
    setInput(toMnist(cv.current));
  };

  const loadExample = (ex) => {
    const px = Float32Array.from(ex.px, (v) => v / 255);
    const c = cv.current.getContext("2d");
    c.fillStyle = "#000"; c.fillRect(0, 0, SIZE, SIZE);
    const t = document.createElement("canvas"); t.width = t.height = 28;
    const im = new ImageData(28, 28);
    for (let i = 0; i < 784; i++) { const v = ex.px[i]; im.data.set([v, v, v, 255], i * 4); }
    t.getContext("2d").putImageData(im, 0, 0);
    c.imageSmoothingEnabled = false; c.drawImage(t, 0, 0, SIZE, SIZE);
    setInput(px);
  };

  const res = useMemo(() => (net && input ? forward(net, input) : null), [net, input]);
  const probs = res ? res.a[3] : null;
  const best = probs ? probs.indexOf(Math.max(...probs)) : -1;

  const drawNet = (ctx, w, h) => {
    const text = css("--text"), sub = css("--sub"), surf = css("--surface"), acc = css("--accent"), blue = css("--blue"), red = css("--red");
    ctx.clearRect(0, 0, w, h);
    ctx.font = "12px 'Geist Variable', system-ui"; ctx.textAlign = "center";
    const cols = [
      { x: 70, n: 784, label: "Entrada 28×28" },
      { x: 250, n: 64, label: "Capa 1 · 64" },
      { x: 420, n: 32, label: "Capa 2 · 32" },
      { x: 640, n: 10, label: "Salida · 10" },
    ];
    // posiciones de las neuronas
    const pts = [
      [], 
      Array.from({ length: 64 }, (_, i) => [cols[1].x - 70 + (i % 8) * 20, 50 + Math.floor(i / 8) * 20]),
      Array.from({ length: 32 }, (_, i) => [cols[2].x - 30 + (i % 4) * 20, 50 + Math.floor(i / 4) * 20]),
      Array.from({ length: 10 }, (_, i) => [cols[3].x - 100, 48 + i * 26]),
    ];
    ctx.fillStyle = sub;
    cols.forEach((c) => ctx.fillText(c.label, c.x, 22));
    if (!res) {
      ctx.fillStyle = sub; ctx.font = "14px 'Geist Variable', system-ui";
      ctx.fillText("Dibuja un dígito para ver cómo se activa la red", w / 2, h / 2 + 10);
      return;
    }
    const t = document.createElement("canvas"); t.width = t.height = 28;
    const im = new ImageData(28, 28);
    for (let i = 0; i < 784; i++) { const v = input[i] * 255; im.data.set([v, v, v, 255], i * 4); }
    t.getContext("2d").putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = false; ctx.drawImage(t, 14, 50, 112, 112);
    ctx.strokeStyle = surf; ctx.strokeRect(14.5, 50.5, 112, 112);
    // conexiones más influyentes (peso × activación)
    const links = (l, from) => {
      const W = net.W[l], a = res.a[l], nin = net.sizes[l], nout = net.sizes[l + 1];
      let m = 1e-9; const cs = [];
      for (let j = 0; j < nout; j++) for (let i = 0; i < nin; i++) { const c = W[j * nin + i] * a[i]; cs.push([i, j, c]); if (Math.abs(c) > m) m = Math.abs(c); }
      ctx.lineWidth = 1;
      for (const [i, j, c] of cs) {
        const r = Math.abs(c) / m;
        if (r < 0.28) continue;
        ctx.strokeStyle = (c > 0 ? blue : red) + Math.round(r * 150 + 20).toString(16).padStart(2, "0");
        ctx.beginPath(); ctx.moveTo(...from(i)); ctx.lineTo(...pts[l + 1][j]); ctx.stroke();
      }
    };
    links(1, (i) => pts[1][i]);
    links(2, (i) => pts[2][i]);
    // neuronas
    for (const l of [1, 2]) {
      const a = res.a[l], m = norm(a);
      a.forEach((v, i) => {
        const [x, y] = pts[l][i];
        ctx.beginPath(); ctx.arc(x, y, 7.5, 0, 7);
        ctx.fillStyle = surf; ctx.fill();
        ctx.globalAlpha = Math.min(1, v / m); ctx.fillStyle = acc; ctx.fill(); ctx.globalAlpha = 1;
        ctx.strokeStyle = surf; ctx.stroke();
      });
    }
    // salida
    probs.forEach((p, i) => {
      const [x, y] = pts[3][i];
      ctx.textAlign = "left"; ctx.font = (i === best ? "bold " : "") + "13px 'Geist Variable', system-ui";
      ctx.fillStyle = i === best ? acc : text; ctx.fillText(String(i), x - 20, y + 4);
      ctx.fillStyle = surf; ctx.fillRect(x, y - 7, 150, 14);
      ctx.fillStyle = i === best ? acc : sub; ctx.fillRect(x, y - 7, 150 * p, 14);
      ctx.fillStyle = text; ctx.font = "11px 'Geist Variable', system-ui"; ctx.fillText((p * 100).toFixed(p > 0.995 ? 0 : 1) + "%", x + 156, y + 4);
    });
  };

  const gallery = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    if (!net) return;
    const T = 64, G = 4, surf = css("--surface"), acc = css("--accent");
    const a = res?.a[1]; const m = a ? norm(a) : 1;
    for (let n = 0; n < 64; n++) {
      const ox = (n % 8) * (T + G), oy = Math.floor(n / 8) * (T + G);
      const wn = net.W[0].subarray(n * 784, (n + 1) * 784), mw = norm(wn);
      const t = document.createElement("canvas"); t.width = t.height = 28;
      const im = new ImageData(28, 28);
      for (let i = 0; i < 784; i++) im.data.set([...diverging(wn[i] / mw), 255], i * 4);
      t.getContext("2d").putImageData(im, 0, 0);
      ctx.imageSmoothingEnabled = false; ctx.drawImage(t, ox, oy, T, T);
      ctx.lineWidth = 3; ctx.strokeStyle = a ? acc : surf; ctx.globalAlpha = a ? Math.min(1, a[n] / m) : 0.4;
      ctx.strokeRect(ox + 1.5, oy + 1.5, T - 3, T - 3); ctx.globalAlpha = 1;
    }
  };

  return (
    <>
      <h1>Reconocer dígitos</h1>
      <p className="lead">
        Una red neuronal de 784 → 64 → 32 → 10 entrenada con MNIST{acc && <> ({(acc * 100).toFixed(1)} % de acierto en test)</>}. Dibuja un número y mira cómo se activan sus neuronas hasta llegar a la respuesta.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "minmax(280px, 300px) 1fr", alignItems: "start" }}>
        <div className="card">
          <h2>Tu dibujo</h2>
          <canvas ref={cv} width={SIZE} height={SIZE} style={{ width: SIZE, height: SIZE, touchAction: "none", cursor: "crosshair", background: "#000" }}
            onPointerDown={(e) => { drawing.current = true; last.current = null; e.currentTarget.setPointerCapture(e.pointerId); stroke(e); }}
            onPointerMove={(e) => drawing.current && stroke(e)}
            onPointerUp={() => { drawing.current = false; last.current = null; }} />
          <div className="row" style={{ marginTop: 10 }}>
            <button className="btn ghost" onClick={clear}>Borrar</button>
            {input && <><span className="stat">Lo que ve la red:</span><Digit px={Array.from(input, (v) => v * 255)} size={44} /></>}
          </div>
          <h2 style={{ marginTop: 16 }}>O prueba un ejemplo</h2>
          <div className="digits">
            {examples.filter((_, i) => i % 4 === 0).map((ex) => (
              <button key={ex.label} onClick={() => loadExample(ex)} title={`Un ${ex.label} del conjunto de test`}><Digit px={ex.px} size={32} /></button>
            ))}
          </div>
          <div className="row" style={{ marginTop: 8 }}>
            <button className="btn ghost" onClick={() => examples.length && loadExample(examples[Math.floor(Math.random() * examples.length)])}>Ejemplo al azar</button>
          </div>
        </div>
        <div className="card">
          <h2>Cómo piensa la red {probs && <span className="stat" style={{ textTransform: "none", letterSpacing: 0 }}>· cree que es un <b style={{ fontSize: 18, color: "var(--accent)" }}>{best}</b> ({(probs[best] * 100).toFixed(1)} %)</span>}</h2>
          <Cv w={740} h={320} draw={drawNet} deps={[res, theme]} />
          <div className="legend" style={{ marginTop: 6 }}>
            <span><i style={{ background: "var(--accent)" }} />neurona activa</span>
            <span><i style={{ background: "var(--blue)" }} />empuja a favor</span>
            <span><i style={{ background: "var(--red)" }} />empuja en contra</span>
          </div>
          <p className="note">Solo se dibujan las conexiones más influyentes (peso × activación). Cada neurona de salida suma esas pistas y el <i>softmax</i> las convierte en probabilidades.</p>
        </div>
      </div>
      <div className="card" style={{ marginTop: 18 }}>
        <h2>Qué busca cada neurona de la capa 1</h2>
        <div className="row" style={{ alignItems: "flex-start", gap: 24 }}>
          <Cv w={8 * 68 - 4} h={8 * 68 - 4} draw={gallery} deps={[net, res, theme]} />
          <p className="note" style={{ maxWidth: 380, marginTop: 0 }}>
            Cada cuadro son los 784 pesos de una neurona, vistos como imagen. <b style={{ color: "var(--red)" }}>Rojo</b>: píxeles que la activan. <b style={{ color: "var(--blue)" }}>Azul</b>: píxeles que la apagan. Nadie programó estos patrones: la red los ha aprendido sola al entrenar. El borde se ilumina cuando la neurona se activa con tu dibujo.
          </p>
        </div>
      </div>
    </>
  );
}
