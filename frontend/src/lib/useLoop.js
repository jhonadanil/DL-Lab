import { useEffect, useRef } from "react";

/** Ejecuta `fn` en cada frame mientras `running` sea true. */
export default function useLoop(running, fn) {
  const ref = useRef(fn);
  useEffect(() => { ref.current = fn; });
  useEffect(() => {
    if (!running) return;
    let id;
    const loop = () => { ref.current(); id = requestAnimationFrame(loop); };
    id = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(id);
  }, [running]);
}
