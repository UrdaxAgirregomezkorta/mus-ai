"""Gráficas de un entrenamiento a partir de su `log.csv`.

Genera `<carpeta>/grafica.html`: una página sin dependencias (abre con doble clic, sin
internet) que se recarga sola cada minuto. El entrenador la regenera tras cada evaluación.

Uso:
    python -m musai.train.grafica runs/largo
"""
from __future__ import annotations

import argparse
import csv
import html
import math
import os
import time


def leer_log(carpeta: str) -> list[dict]:
    """Filas del log por iteración. Si una iteración aparece varias veces (se reanudó desde un
    checkpoint anterior), vale la última."""
    path = os.path.join(carpeta, "log.csv")
    if not os.path.exists(path):
        return []
    por_iter: dict[int, dict] = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            try:
                por_iter[int(r["iter"])] = r
            except (KeyError, ValueError, TypeError):
                continue
    return [por_iter[k] for k in sorted(por_iter)]


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _ticks(lo: float, hi: float, n: int = 5) -> list[float]:
    if hi <= lo:
        hi = lo + 1
    raw = (hi - lo) / n
    mag = 10 ** math.floor(math.log10(raw))
    step = min((m * mag for m in (1, 2, 2.5, 5, 10) if m * mag >= raw), default=raw)
    t = math.ceil(lo / step) * step
    out = []
    while t <= hi + 1e-9:
        out.append(round(t, 10))
        t += step
    return out


def _fmt(v: float) -> str:
    if abs(v) >= 1000:
        return f"{v:,.0f}".replace(",", ".")
    if abs(v - round(v)) < 1e-9:
        return f"{v:.0f}"
    return f"{v:.2f}".rstrip("0").rstrip(".").replace(".", ",")


def grafico(titulo: str, xs: list[float], series: list[tuple[str, list, str]],
            y_min=None, y_max=None, unidad: str = "", bandas=None, referencia=None, nota: str = "") -> str:
    """SVG de líneas. series = [(nombre, valores, clase_css)]; bandas = {nombre: (lo, hi)}."""
    W, H, ml, mr, mt, mb = 720, 250, 56, 16, 14, 34
    pts_all = [v for _, vals, _ in series for v in vals if v is not None]
    if bandas:
        for lo, hi in bandas.values():
            pts_all += [v for v in lo + hi if v is not None]
    if referencia is not None:
        pts_all.append(referencia)
    if not xs or not pts_all:
        return f'<section class="card"><h2>{html.escape(titulo)}</h2><p class="vacio">Aún no hay datos.</p></section>'
    lo = min(pts_all) if y_min is None else y_min
    hi = max(pts_all) if y_max is None else y_max
    if hi - lo < 1e-9:
        lo, hi = lo - 1, hi + 1
    pad = (hi - lo) * 0.06
    if y_min is None:
        lo -= pad
    if y_max is None:
        hi += pad
    x0, x1 = min(xs), max(xs)
    if x1 == x0:
        x1 = x0 + 1
    X = lambda x: ml + (x - x0) / (x1 - x0) * (W - ml - mr)
    Y = lambda y: mt + (1 - (y - lo) / (hi - lo)) * (H - mt - mb)
    g = [f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="{html.escape(titulo)}">']
    for t in _ticks(lo, hi):
        y = Y(t)
        g.append(f'<line class="grid" x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}"/>')
        g.append(f'<text class="eje" x="{ml - 8}" y="{y + 4:.1f}" text-anchor="end">{_fmt(t)}{unidad}</text>')
    for t in _ticks(x0, x1, 6):
        x = X(t)
        g.append(f'<text class="eje" x="{x:.1f}" y="{H - 10}" text-anchor="middle">{_fmt(t)}</text>')
    if referencia is not None and lo <= referencia <= hi:
        y = Y(referencia)
        g.append(f'<line class="ref" x1="{ml}" x2="{W - mr}" y1="{y:.1f}" y2="{y:.1f}"/>')
    for nombre, vals, cls in series:
        if bandas and nombre in bandas:
            blo, bhi = bandas[nombre]
            up = [(X(x), Y(h)) for x, h in zip(xs, bhi) if h is not None]
            dn = [(X(x), Y(l)) for x, l in zip(xs, blo) if l is not None]
            if len(up) > 1:
                poly = " ".join(f"{a:.1f},{b:.1f}" for a, b in up + dn[::-1])
                g.append(f'<polygon class="banda {cls}" points="{poly}"/>')
        p = [(X(x), Y(v)) for x, v in zip(xs, vals) if v is not None]
        if len(p) > 1:
            g.append(f'<polyline class="linea {cls}" points="{" ".join(f"{a:.1f},{b:.1f}" for a, b in p)}"/>')
        if p:
            a, b = p[-1]
            g.append(f'<circle class="punto {cls}" cx="{a:.1f}" cy="{b:.1f}" r="3.5"/>')
    g.append("</svg>")
    ley = "".join(f'<span class="ley {cls}">{html.escape(n)}</span>' for n, _, cls in series) if len(series) > 1 else ""
    nota_html = f'<p class="nota">{html.escape(nota)}</p>' if nota else ""
    return (f'<section class="card"><div class="cab"><h2>{html.escape(titulo)}</h2>'
            f'<div class="leyenda">{ley}</div></div>{"".join(g)}{nota_html}</section>')


CSS = """
:root { --bg:#f6f7f4; --panel:#ffffff; --fg:#1d2321; --muted:#5d6762; --grid:#e3e7e2;
  --a:#1f6f5c; --b:#b5651d; --c:#4b5fb0; --ref:#9aa39e; color-scheme:light;
  --display: "Iowan Old Style","Palatino Linotype",Palatino,Georgia,serif;
  --body: system-ui,-apple-system,"Segoe UI",Roboto,sans-serif; }
@media (prefers-color-scheme: dark) { :root { --bg:#141917; --panel:#1c2320; --fg:#e7ece9;
  --muted:#9aa6a0; --grid:#2c3531; --a:#5cc3a6; --b:#e0a060; --c:#8fa2f0; --ref:#66706b; color-scheme:dark; } }
body { margin:0; background:var(--bg); color:var(--fg); font:15px/1.5 var(--body); }
main { max-width:900px; margin:0 auto; padding:28px 16px 48px; display:grid; gap:18px; }
h1 { font:600 28px/1.15 var(--display); margin:0; text-wrap:balance; }
.sub { color:var(--muted); margin:4px 0 0; }
.cifras { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:12px; }
@media (max-width:560px) { .cifras { grid-template-columns:repeat(2,minmax(0,1fr)); } }
.cifra { background:var(--panel); border-radius:10px; padding:12px 14px; }
.cifra b { display:block; font:600 22px/1.2 var(--display); font-variant-numeric:tabular-nums; }
.cifra span { color:var(--muted); font-size:13px; }
.card { background:var(--panel); border-radius:12px; padding:14px 16px 10px; min-width:0; }
.cab { display:flex; justify-content:space-between; align-items:baseline; gap:12px; flex-wrap:wrap; }
h2 { font:600 16px/1.3 var(--body); margin:0 0 6px; }
svg { width:100%; height:auto; display:block; }
.grid { stroke:var(--grid); stroke-width:1; }
.ref { stroke:var(--ref); stroke-dasharray:5 4; stroke-width:1.2; }
.eje { fill:var(--muted); font:11px var(--body); font-variant-numeric:tabular-nums; }
.linea { fill:none; stroke-width:2.2; stroke-linejoin:round; }
.banda { stroke:none; opacity:.16; }
.s-a { stroke:var(--a); fill:var(--a); } .s-b { stroke:var(--b); fill:var(--b); } .s-c { stroke:var(--c); fill:var(--c); }
.linea.s-a, .linea.s-b, .linea.s-c { fill:none; }
.leyenda { display:flex; gap:14px; flex-wrap:wrap; }
.ley { font-size:13px; color:var(--muted); display:inline-flex; align-items:center; gap:6px; }
.ley::before { content:""; width:14px; height:3px; border-radius:2px; background:currentColor; }
.ley.s-a { color:var(--a); } .ley.s-b { color:var(--b); } .ley.s-c { color:var(--c); }
.nota { color:var(--muted); font-size:13px; margin:6px 0 4px; }
.vacio { color:var(--muted); }
"""


def generar(carpeta: str) -> str:
    filas = leer_log(carpeta)
    nombre = os.path.basename(os.path.normpath(carpeta))
    it = [int(r["iter"]) for r in filas]
    ev = [r for r in filas if _f(r.get("eval_heur")) is not None]
    xe = [int(r["iter"]) for r in ev]
    pct = lambda k: [100 * _f(r[k]) for r in ev]
    ci = lambda k: [100 * (_f(r[k]) or 0) for r in ev]
    h, hc = (pct("eval_heur"), ci("eval_heur_ci")) if ev else ([], [])
    a, ac = (pct("eval_alea"), ci("eval_alea_ci")) if ev else ([], [])

    mejor = max(zip(h, xe), default=None)
    ultimo = filas[-1] if filas else {}
    hist_dir = os.path.join(carpeta, "historia")
    n_liga = len([f for f in os.listdir(hist_dir) if f.endswith(".pt")]) if os.path.isdir(hist_dir) else 0
    dec = int(_f(ultimo.get("decisiones")) or 0)
    partidas = int(_f(ultimo.get("partidas")) or 0)

    cifras = [
        (f"{it[-1]:,}".replace(",", ".") if it else "0", "iteraciones"),
        (f"{dec / 1e6:,.1f} M".replace(".", ","), "decisiones jugadas"),
        (f"{partidas:,}".replace(",", "."), "partidas completas"),
        (f"{mejor[0]:.1f} %".replace(".", ",") if mejor else "—",
         f"mejor contra el heurístico (it. {mejor[1]})" if mejor else "mejor contra el heurístico"),
        (f"{h[-1]:.1f} %".replace(".", ",") if h else "—", "última evaluación"),
        (str(n_liga), "versiones en la liga"),
    ]
    partes = [
        grafico("Partidas ganadas en evaluación duplicada", xe,
                [("contra el heurístico", h, "s-a"), ("contra el aleatorio", a, "s-b")],
                y_min=0, y_max=100, unidad=" %", referencia=50,
                bandas={"contra el heurístico": ([x - c for x, c in zip(h, hc)], [x + c for x, c in zip(h, hc)]),
                        "contra el aleatorio": ([x - c for x, c in zip(a, ac)], [x + c for x, c in zip(a, ac)])},
                nota="La banda es el margen de error (95 %). La línea discontinua es el 50 %: por encima, gana."),
        grafico("Entropía de la política", it, [("entropía", [_f(r.get("entropia")) for r in filas], "s-c")],
                y_min=0, nota="Cuánto «duda» al elegir. Si sube sin parar, se está volviendo aleatoria."),
        grafico("Error del crítico", it, [("error", [_f(r.get("loss_v")) for r in filas], "s-b")],
                y_min=0, nota="Lo que falla al predecir si va ganando. Debe bajar poco a poco."),
        grafico("Velocidad", it, [("decisiones por segundo", [_f(r.get("dec_por_s")) for r in filas], "s-a")],
                y_min=0, nota="Decisiones de la red por segundo mientras juega."),
    ]
    hecho = time.strftime("%d/%m/%Y %H:%M")
    doc = f"""<!doctype html>
<html lang="es"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="refresh" content="60">
<title>Entrenamiento {html.escape(nombre)}</title>
<style>{CSS}</style></head>
<body><main>
<header><h1>Entrenamiento «{html.escape(nombre)}»</h1>
<p class="sub">Actualizado el {hecho}. La página se recarga sola cada minuto.</p></header>
<div class="cifras">{"".join(f'<div class="cifra"><b>{html.escape(v)}</b><span>{html.escape(t)}</span></div>' for v, t in cifras)}</div>
{"".join(partes)}
</main></body></html>"""
    out = os.path.join(carpeta, "grafica.html")
    tmp = out + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write(doc)
    os.replace(tmp, out)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("carpeta", help="carpeta del entrenamiento, p. ej. runs/largo")
    args = ap.parse_args()
    print(f"gráfica en {generar(args.carpeta)}")


if __name__ == "__main__":
    main()
