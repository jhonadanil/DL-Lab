import { useEffect, useMemo, useRef, useState } from "react";
import Cv from "../lib/Cv.jsx";
import { css } from "../lib/util.js";
import { deserialize, forward } from "../lib/nn.js";
import { SIZE, toMnist } from "../lib/mnist.js";

const hue = (d) => `hsl(${d * 36} 62% 52%)`;

function Img({ px, size = 140 }) {
  return <Cv w={size} h={size} deps={[px]} draw={(ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    const t = document.createElement("canvas"); t.width = t.height = 28;
    const im = new ImageData(28, 28);
    for (let i = 0; i < 784; i++) { const v = Math.round((px ? px[i] : 0) * 255); im.data.set([v, v, v, 255], i * 4); }
    t.getContext("2d").putImageData(im, 0, 0);
    ctx.imageSmoothingEnabled = true; ctx.drawImage(t, 0, 0, w, h);
  }} />;
}

export default function Autoencoder({ theme }) {
  const [m, setM] = useState(null);
  const [examples, setExamples] = useState([]);
  const [z, setZ] = useState([0, 0]);
  const [mine, setMine] = useState(null);
  const cv = useRef(null), drawing = useRef(false), last = useRef(null);

  useEffect(() => {
    fetch("./models/mnist-autoencoder.json").then((r) => r.json()).then((j) => setM({ net: deserialize(j), latent: j.latent, history: j.history }));
    fetch("./models/mnist-examples.json").then((r) => r.json()).then(setExamples);
  }, []);

  // El autoencoder = codificador (784→64→2) + decodificador (2→64→784)
  const parts = useMemo(() => {
    if (!m) return null;
    const { net } = m;
    return {
      enc: { sizes: [784, 64, 2], act: "tanh", out: "tanh", W: net.W.slice(0, 2), b: net.b.slice(0, 2) },
      dec: { sizes: [2, 64, 784], act: "tanh", out: "sigmoid", W: net.W.slice(2), b: net.b.slice(2) },
    };
  }, [m]);
  const decode = (p) => (parts ? forward(parts.dec, Float32Array.from(p)).a[2] : null);
  const encode = (x) => (parts ? Array.from(forward(parts.enc, x).a[2]) : null);

  const out = useMemo(() => decode(z), [parts, z]);
  const mineZ = useMemo(() => (mine ? encode(mine) : null), [parts, mine]);
  const mineRec = useMemo(() => (mineZ ? decode(mineZ) : null), [parts, mineZ]);

  const centers = useMemo(() => {
    if (!m) return [];
    const acc = Array.from({ length: 10 }, () => [0, 0, 0]);
    m.latent.forEach(([x, y, c]) => { acc[c][0] += x; acc[c][1] += y; acc[c][2]++; });
    return acc.map(([x, y, n]) => [x / n, y / n]);
  }, [m]);

  const W = 440, PAD = 14;
  const px = (v) => PAD + ((v + 1) / 2) * (W - 2 * PAD), py = (v) => W - PAD - ((v + 1) / 2) * (W - 2 * PAD);
  const fromEvent = (e) => {
    const r = e.currentTarget.getBoundingClientRect();
    const x = ((e.clientX - r.left) / r.width) * W, y = ((e.clientY - r.top) / r.height) * W;
    const c = (v) => Math.max(-1, Math.min(1, ((v - PAD) / (W - 2 * PAD)) * 2 - 1));
    return [c(x), -c(y)];
  };

  const drawMap = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    if (!m) return;
    ctx.strokeStyle = css("--border"); ctx.lineWidth = 1; ctx.strokeRect(PAD, PAD, w - 2 * PAD, h - 2 * PAD);
    m.latent.forEach(([x, y, c]) => { ctx.beginPath(); ctx.arc(px(x), py(y), 3, 0, 7); ctx.fillStyle = hue(c); ctx.globalAlpha = 0.65; ctx.fill(); });
    ctx.globalAlpha = 1; ctx.font = "bold 18px 'Geist Variable', system-ui"; ctx.textAlign = "center";
    centers.forEach(([x, y], d) => { ctx.lineWidth = 4; ctx.strokeStyle = css("--mantle"); ctx.strokeText(d, px(x), py(y) + 6); ctx.fillStyle = hue(d); ctx.fillText(d, px(x), py(y) + 6); });
    if (mineZ) { ctx.beginPath(); ctx.arc(px(mineZ[0]), py(mineZ[1]), 9, 0, 7); ctx.lineWidth = 3; ctx.strokeStyle = css("--text"); ctx.stroke(); }
    ctx.strokeStyle = css("--text"); ctx.lineWidth = 1.5; ctx.beginPath();
    ctx.moveTo(px(z[0]) - 9, py(z[1])); ctx.lineTo(px(z[0]) + 9, py(z[1])); ctx.moveTo(px(z[0]), py(z[1]) - 9); ctx.lineTo(px(z[0]), py(z[1]) + 9); ctx.stroke();
  };

  const drawHist = (ctx, w, h) => {
    ctx.clearRect(0, 0, w, h);
    if (!m?.history) return;
    const a = m.history, lo = Math.min(...a) * 0.98, hi = Math.max(...a) * 1.02;
    ctx.strokeStyle = css("--border"); ctx.strokeRect(0.5, 0.5, w - 1, h - 1);
    ctx.strokeStyle = css("--accent"); ctx.lineWidth = 2; ctx.beginPath();
    a.forEach((v, i) => { const x = 6 + (i / (a.length - 1)) * (w - 12), y = h - 8 - ((v - lo) / (hi - lo)) * (h - 16); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); ctx.stroke();
    ctx.fillStyle = css("--sub"); ctx.font = "11px 'Geist Variable', system-ui"; ctx.textAlign = "left";
    ctx.fillText(`error de reconstrucción: ${a[0].toFixed(3)} → ${a[a.length - 1].toFixed(3)}`, 10, 16);
  };

  const clear = () => { const c = cv.current.getContext("2d"); c.fillStyle = "#000"; c.fillRect(0, 0, SIZE, SIZE); setMine(null); };
  useEffect(() => { clear(); }, []);
  const stroke = (e) => {
    const c = cv.current.getContext("2d"), r = cv.current.getBoundingClientRect();
    const p = [((e.clientX - r.left) / r.width) * SIZE, ((e.clientY - r.top) / r.height) * SIZE];
    c.strokeStyle = "#fff"; c.lineWidth = 22; c.lineCap = c.lineJoin = "round";
    c.beginPath(); c.moveTo(...(last.current ?? p)); c.lineTo(...p); c.stroke(); last.current = p;
    setMine(toMnist(cv.current));
  };
  const loadExample = (ex) => {
    const x = Float32Array.from(ex.px, (v) => v / 255);
    const c = cv.current.getContext("2d"); c.fillStyle = "#000"; c.fillRect(0, 0, SIZE, SIZE);
    const t = document.createElement("canvas"); t.width = t.height = 28;
    const im = new ImageData(28, 28); for (let i = 0; i < 784; i++) im.data.set([ex.px[i], ex.px[i], ex.px[i], 255], i * 4);
    t.getContext("2d").putImageData(im, 0, 0); c.imageSmoothingEnabled = false; c.drawImage(t, 0, 0, SIZE, SIZE);
    setMine(x);
  };

  return (
    <>
      <h1>Autoencoder</h1>
      <p className="lead">
        Una red que aprende a comprimir y reconstruir. El <b>codificador</b> resume un dígito de 784 píxeles en solo <b>2 números</b>; el <b>decodificador</b> intenta volver a dibujarlo desde ellos. Esos 2 números forman un mapa: mueve el cursor y la red inventa dígitos.
      </p>
      <div className="grid" style={{ gridTemplateColumns: "minmax(0, 480px) 1fr", alignItems: "start" }}>
        <div className="card">
          <h2>Espacio latente <span className="stat" style={{ textTransform: "none", letterSpacing: 0 }}>· arrastra por el mapa</span></h2>
          <Cv w={W} h={W} draw={drawMap} deps={[m, z, mineZ, centers, theme]} style={{ cursor: "crosshair", touchAction: "none" }}
            onPointerDown={(e) => { drawing.current = true; e.currentTarget.setPointerCapture(e.pointerId); setZ(fromEvent(e)); }}
            onPointerMove={(e) => drawing.current && setZ(fromEvent(e))}
            onPointerUp={() => { drawing.current = false; }} />
          <p className="note">Cada punto es un dígito real de test, coloreado por su clase. La red nunca vio las etiquetas: ha agrupado los dígitos parecidos ella sola.</p>
        </div>
        <div className="grid">
          <div className="card">
            <h2>El decodificador dibuja desde ({z[0].toFixed(2)}, {z[1].toFixed(2)})</h2>
            <Img px={out} size={196} />
            <p className="note">Entre dos grupos aparecen formas intermedias, a veces ambiguas: así se ve cómo la red organiza el espacio.</p>
          </div>
          <div className="card">
            <h2>Prueba con tu dígito</h2>
            <div className="row" style={{ alignItems: "flex-start", gap: 18 }}>
              <div>
                <canvas ref={cv} width={SIZE} height={SIZE} style={{ width: 150, height: 150, touchAction: "none", cursor: "crosshair", background: "#000" }}
                  onPointerDown={(e) => { drawing.current = "mine"; last.current = null; e.currentTarget.setPointerCapture(e.pointerId); stroke(e); }}
                  onPointerMove={(e) => drawing.current === "mine" && stroke(e)}
                  onPointerUp={() => { drawing.current = false; last.current = null; }} />
                <div className="row" style={{ marginTop: 8 }}><button className="btn ghost" onClick={clear}>Borrar</button>
                  <button className="btn ghost" onClick={() => examples.length && loadExample(examples[Math.floor(Math.random() * examples.length)])}>Ejemplo</button></div>
              </div>
              <div><div className="stat" style={{ marginBottom: 4 }}>Reconstrucción</div><Img px={mineRec} size={150} /></div>
            </div>
            <p className="note">{mineZ ? <>Tu dígito se comprime a ({mineZ[0].toFixed(2)}, {mineZ[1].toFixed(2)}) (aro en el mapa) y se reconstruye con solo esos 2 números. Lo que no cabe en 2 números se pierde: por eso sale algo borroso.</> : "Dibuja un dígito o usa un ejemplo: verás dónde cae en el mapa y cómo lo reconstruye la red."}</p>
          </div>
          <div className="card"><h2>Entrenamiento</h2><Cv w={420} h={110} draw={drawHist} deps={[m, theme]} />
            <p className="note">784 → 64 → 2 → 64 → 784, entrenada con 20 000 dígitos y el optimizador Adam. El objetivo es que la salida se parezca a la entrada.</p></div>
        </div>
      </div>
    </>
  );
}
