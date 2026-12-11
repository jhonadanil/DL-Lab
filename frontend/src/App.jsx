import { useEffect, useState } from "react";
import Mnist from "./pages/Mnist.jsx";
import Playground from "./pages/Playground.jsx";
import Cnn from "./pages/Cnn.jsx";
import Autoencoder from "./pages/Autoencoder.jsx";

const PAGES = [
  { id: "mnist", label: "Reconocer dígitos", desc: "Dibuja un número y mira cómo lo ve la red, capa a capa.", C: Mnist },
  { id: "playground", label: "Entrenar una red", desc: "Cambia capas, neuronas y activaciones y mira cómo aprende en directo.", C: Playground },
  { id: "cnn", label: "Convoluciones", desc: "Desliza un filtro por un dígito y mira cómo una CNN detecta bordes, con ReLU y max-pooling.", C: Cnn },
  { id: "autoencoder", label: "Autoencoder", desc: "Comprime un dígito a 2 números y deja que la red lo dibuje de nuevo: explora su mapa latente.", C: Autoencoder },
];

const fromHash = () => PAGES.find((p) => p.id === location.hash.slice(1))?.id ?? "home";

export default function App() {
  const [page, setPage] = useState(fromHash());
  const [theme, setTheme] = useState(document.documentElement.dataset.theme);

  useEffect(() => {
    const on = () => setPage(fromHash());
    addEventListener("hashchange", on);
    return () => removeEventListener("hashchange", on);
  }, []);

  const toggle = () => {
    const next = theme === "light" ? "dark" : "light";
    document.documentElement.dataset.theme = next;
    try { localStorage.setItem("theme", next); } catch { /* sin almacenamiento */ }
    setTheme(next);
  };
  const go = (id) => { location.hash = id === "home" ? "" : id; };
  const Current = PAGES.find((p) => p.id === page)?.C;

  return (
    <>
      <header className="top">
        <span className="brand">DL <b>Lab</b></span>
        <nav>
          <button className={page === "home" ? "on" : ""} onClick={() => go("home")}>Inicio</button>
          {PAGES.map((p) => <button key={p.id} className={page === p.id ? "on" : ""} onClick={() => go(p.id)}>{p.label}</button>)}
        </nav>
        <button className="icon" onClick={toggle} aria-label="Cambiar tema">{theme === "light" ? "Oscuro" : "Claro"}</button>
      </header>
      <main>
        {Current ? <Current theme={theme} /> : (
          <>
            <h1>DL Lab</h1>
            <p className="lead">Redes neuronales explicadas de forma visual. Todo se ejecuta en tu navegador: nada se envía a ningún servidor.</p>
            <div className="grid cols">
              {PAGES.map((p) => (
                <button key={p.id} className="card link" onClick={() => go(p.id)}>
                  <h3>{p.label}</h3>
                  <p>{p.desc}</p>
                </button>
              ))}
            </div>
          </>
        )}
      </main>
    </>
  );
}
