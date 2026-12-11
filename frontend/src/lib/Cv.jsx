import { useEffect, useRef } from "react";

/** Canvas con soporte de pantallas HiDPI. `draw(ctx, w, h)` se vuelve a llamar cuando cambia `deps`. */
export default function Cv({ w, h, draw, deps = [], ...rest }) {
  const ref = useRef(null);
  useEffect(() => {
    const c = ref.current;
    const dpr = window.devicePixelRatio || 1;
    c.width = w * dpr;
    c.height = h * dpr;
    c.style.width = w + "px";
    c.style.height = h + "px";
    const ctx = c.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    draw(ctx, w, h);
  }, [w, h, ...deps]);
  return <canvas ref={ref} {...rest} />;
}
