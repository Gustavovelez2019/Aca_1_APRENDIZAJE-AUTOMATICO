"""Genera el póster en PDF (A1 vertical) con las cifras de `resultados/`.

Uso:  1) completa poster/datos_poster.json  2) python poster/generar_poster.py
Requiere Google Chrome y `pip install playwright segno`.
"""
import base64
import json
import re
from pathlib import Path

import pandas as pd
import segno
from playwright.sync_api import sync_playwright

R = Path(__file__).resolve().parent.parent
cfg = json.loads((R / "poster/datos_poster.json").read_text("utf-8"))
info = json.loads((R / "resultados/info.json").read_text("utf-8"))
met = pd.read_csv(R / "resultados/metricas.csv", index_col=0)
neg = pd.read_csv(R / "resultados/negocio.csv")
N = ["Regresión logística", "Random Forest", "Red neuronal (MLP)"]
REGLA = "Regla: recencia"
COL = dict(zip(N + [REGLA], ["#257de0", "#f47230", "#00b894", "#7a7f87"]))
f = lambda v, d=3: f"{v:.{d}f}".replace(".", ",")
mil = lambda v: f"{v:,}".replace(",", ".")
img = lambda n: "data:image/png;base64," + base64.b64encode((R / "poster/capturas" / n).read_bytes()).decode()
falta = lambda s: f'<span class="falta">{s}</span>'

integrantes = " · ".join(cfg["integrantes"]) or falta("Pendiente: nombres de los integrantes")

# --- tabla de métricas (el mejor valor de los tres modelos va en negrita)
cols = ["ROC-AUC", "PR-AUC", "F1", "Precisión", "Recall", "Exactitud"]
filas = ""
for n in N + [REGLA]:
    celdas = "".join(f'<td class="{"mejor" if n in N and met.loc[n, c] == met.loc[N, c].max() else ""}">{f(met.loc[n, c])}</td>' for c in cols)
    filas += f'<tr class="{"" if n in N else "regla"}"><th><i style="background:{COL[n]}"></i>{n}</th>{celdas}</tr>'
tabla = f'<table><thead><tr><th></th>{"".join(f"<th>{c}</th>" for c in cols)}</tr></thead><tbody>{filas}</tbody></table>'

# --- ROC-AUC con intervalos
X = lambda v: 330 + (v - .74) / (.85 - .74) * 600
s = ""
for t in (.74, .76, .78, .80, .82, .84):
    s += f'<line x1="{X(t)}" x2="{X(t)}" y1="10" y2="280" stroke="#e3e7ec" stroke-width="2"/><text x="{X(t)}" y="318" text-anchor="middle" class="eje">{f(t, 2)}</text>'
for i, n in enumerate(N + [REGLA]):
    y, (a, b), v = 45 + i * 66, info["ic_auc"][n], met.loc[n, "ROC-AUC"]
    s += (f'<text x="310" y="{y + 9}" text-anchor="end" class="et">{n}</text><line x1="{X(a)}" x2="{X(b)}" y1="{y}" y2="{y}" stroke="{COL[n]}" stroke-width="6" stroke-linecap="round"/>'
          f'<circle cx="{X(v)}" cy="{y}" r="13" fill="{COL[n]}" stroke="#fff" stroke-width="4"/><text x="{X(v)}" y="{y - 20}" text-anchor="middle" class="val">{f(v)}</text>')
g_auc = f'<svg viewBox="0 0 960 330">{s}</svg>'

# --- fugas encontradas al contactar al 20 %
q = neg[neg.contactados.str.startswith("20%")].set_index("modelo")
k20 = int(re.search(r"\((\d+)\)", q.contactados.iloc[0]).group(1))
azar = info["fugas_prueba"] * k20 / info["n_prueba"]
s = ""
for i, (n, v) in enumerate([(n, q.loc[n, "fugas encontradas"]) for n in N + [REGLA]] + [("Al azar (esperado)", azar)]):
    y, w = 8 + i * 60, v / 200 * 560
    s += (f'<text x="310" y="{y + 28}" text-anchor="end" class="et">{n}</text><path d="M330 {y}h{w - 8}q8 0 8 8v22q0 8 -8 8h-{w - 8}z" fill="{COL.get(n, "#c3c8cf")}"/>'
          f'<text x="{330 + w + 14}" y="{y + 29}" class="val">{v:.0f}</text>')
g_neg = f'<svg viewBox="0 0 960 305">{s}</svg>'

rf = q.loc["Random Forest"]
enlaces = ""
for n, u in cfg["enlaces"].items():
    if u:
        qr = segno.make(u, error="m").svg_inline(scale=1, border=0, dark="#0e2f5e", omitsize=True)
        enlaces += f'<div class="enlace"><div class="qr">{qr}</div><b>{n}</b><a href="{u}">{re.sub("^https?://(www.)?", "", u).rstrip("/").replace("/", "/<wbr>").replace("-", "-<wbr>")}</a></div>'
    else:
        enlaces += f'<div class="enlace"><div class="qr vacio"></div><b>{n}</b>{falta("Pendiente")}</div>'

FUENTES = [("Pedidos", "99.441"), ("Ítems", "112.650"), ("Clientes", "99.441"), ("Reseñas", "99.224"), ("Pagos", "103.886"),
           ("Productos", "32.951"), ("Vendedores", "3.095"), ("Geolocalización", "1.000.163"), ("Traducción", "71")]
fuentes = "".join(f"<div><b>{a}</b><span>{b}</span></div>" for a, b in FUENTES)
# --- diagrama de flujo: iconos y conexiones, con los tres modelos en paralelo
AZ, CY = "#0e2f5e", 118
ICONOS = {
    "base": '<ellipse cx="0" cy="-30" rx="36" ry="13"/><path d="M-36-30v60c0 17 72 17 72 0v-60M-36-10c0 17 72 17 72 0M-36 10c0 17 72 17 72 0"/>',
    "embudo": '<path d="M-42-38h84l-31 38v38l-22-13v-25z"/><path d="M-26-52h.1M0-54h.1M26-52h.1" stroke-width="10"/>',
    "barras": '<path d="M-42 38h84M-42 38v-78"/><path d="M-20 34v-26M4 34v-46M28 34v-64" stroke-width="13" stroke-linecap="butt"/>',
    "app": '<rect x="-46" y="-36" width="92" height="72" rx="9"/><path d="M-46-14h92M-33-25h.1M-20-25h.1"/><path d="M-30 6h36M-30 20h60"/><circle cx="16" cy="6" r="7" fill="#fff"/>',
    "contacto": '<circle cx="-12" cy="-20" r="17"/><path d="M-46 38c0-46 68-46 68 0z"/><path d="M26-34c11 9 11 25 0 34M39-45c19 15 19 41 0 56"/>',
}


def nodo(x, icono, titulo, detalle, n=None):
    r = f'<circle cx="{x}" cy="{CY}" r="86" fill="#e6effb"/><g transform="translate({x} {CY})" fill="none" stroke="{AZ}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round">{ICONOS[icono]}</g>'
    if n:
        r += f'<circle cx="{x - 66}" cy="{CY - 66}" r="27" fill="{AZ}" stroke="#fff" stroke-width="5"/><text x="{x - 66}" y="{CY - 56}" text-anchor="middle" class="fn">{n}</text>'
    return r + f'<text x="{x}" y="250" text-anchor="middle" class="ft">{titulo}</text><text x="{x}" y="288" text-anchor="middle" class="fd">{detalle}</text>'


flecha = lambda d, c="#7f9cc4": f'<path d="{d}" fill="none" stroke="{c}" stroke-width="6" marker-end="url(#p)"/>'
MINI = ['<path d="M-24 18c26 0 22-36 48-36"/>', '<path d="M0-20l-18 20M0-20l18 20M-18 0l-9 18M-18 0l9 18M18 0l-9 18M18 0l9 18"/>',
        '<path d="M-22-13L0-20M-22-13L0 0M-22-13L0 20M-22 13L0-20M-22 13L0 0M-22 13L0 20M0-20L24 0M0 0h24M0 20L24 0" stroke-width="2.5"/><path d="M-22-13h.1M-22 13h.1M0-20h.1M0 0h.1M0 20h.1M24 0h.1" stroke-width="11"/>']
d = ('<defs><marker id="p" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="4.2" markerHeight="4.2" orient="auto"><path d="M0 0l10 5-10 5z" fill="#7f9cc4"/></marker></defs>'
     + flecha(f"M232 {CY}H476") + flecha(f"M1766 {CY}H1990") + flecha(f"M2186 {CY}H2420"))
for i, n in enumerate(N):
    y = 34 + i * 84
    d += flecha(f"M672 {CY}C790 {CY} 770 {y} 884 {y}") + flecha(f"M1296 {y}C1410 {y} 1400 {CY} 1576 {CY}")
    d += (f'<rect x="896" y="{y - 34}" width="400" height="68" rx="34" fill="{COL[n]}"/><circle cx="932" cy="{y}" r="30" fill="#fff"/>'
          f'<g transform="translate(932 {y}) scale(.68)" fill="none" stroke="{COL[n]}" stroke-width="6" stroke-linecap="round" stroke-linejoin="round">{MINI[i]}</g>'
          f'<text x="980" y="{y + 10}" class="fm">{n}</text>')
d += (f'<circle cx="765" cy="16" r="27" fill="{AZ}" stroke="#fff" stroke-width="5"/><text x="765" y="26" text-anchor="middle" class="fn">3</text>'
      '<text x="1096" y="288" text-anchor="middle" class="fd">Entrenan con el pasado y validan con el futuro</text>')
d += (nodo(140, "base", "Exploración", "9 tablas", 1) + nodo(580, "embudo", "Limpieza y datos", "28 variables", 2) + nodo(1674, "barras", "Evaluación", f"{mil(info['n_prueba'])} vendedores", 4)
      + nodo(2094, "app", "App Streamlit", "Riesgo en vivo", 5) + nodo(2520, "contacto", "Decisión", "A quién contactar"))
flujo = f'<svg class="flujo" viewBox="0 -14 2660 312">{d}</svg>'

html = f"""<!doctype html><html lang="es"><meta charset="utf-8"><title>Fuga de vendedores en Olist: póster ACA 1</title><style>
@page{{size:594mm 841mm;margin:0}}*{{box-sizing:border-box;margin:0}}
body{{width:2900px;height:4104px;font:400 31px/1.42 Inter,'Source Sans 3',Arial,sans-serif;color:#1b2430;background:#eef2f7;-webkit-print-color-adjust:exact;display:flex;flex-direction:column}}
header{{background:#0e2f5e;color:#fff;padding:40px 80px 34px}}header h1{{font-size:94px;line-height:1.04;letter-spacing:-.025em;font-weight:750;white-space:nowrap}}
header p{{font-size:38px;margin-top:22px;color:#cfe0f7}}header .eq{{font-size:40px;color:#fff;font-weight:600;margin-top:16px}}
main{{flex:1;padding:24px 80px 0;display:flex;flex-direction:column;justify-content:space-between;gap:18px}}
.f{{display:grid;gap:26px}}section{{background:#fff;border-radius:18px;padding:24px 34px}}
h2{{font-size:42px;line-height:1.15;color:#0e2f5e;margin-bottom:14px;letter-spacing:-.01em}}
.num{{display:grid;grid-template-columns:repeat(4,1fr);gap:26px}}.num div{{border-left:7px solid #257de0;padding-left:22px}}.num b{{display:block;font-size:78px;line-height:1.05;color:#0e2f5e;letter-spacing:-.02em}}.num span{{font-size:29px;line-height:1.3;display:block;margin-top:6px}}
.arq{{display:grid;grid-template-columns:1150px 1fr 1fr 1fr;gap:54px;align-items:stretch}}.src{{display:grid;grid-template-columns:repeat(3,1fr);gap:10px}}.src div{{background:#e6effb;border-radius:10px;padding:10px 16px;display:flex;flex-direction:column}}.src b{{font-size:28px}}.src span{{font-size:26px;color:#44546a}}
.caja{{border:3px solid #257de0;border-radius:14px;padding:18px 20px;position:relative;display:flex;flex-direction:column;justify-content:center}}.caja::before{{content:"";position:absolute;left:-44px;top:50%;margin-top:-15px;border:15px solid transparent;border-left:26px solid #257de0;border-right:0}}.caja b{{font-size:32px;line-height:1.2}}.caja span{{font-size:27px;line-height:1.35;color:#44546a;margin-top:6px}}
.fn{{font-size:29px;font-weight:700;fill:#fff}}.ft{{font-size:32px;font-weight:700;fill:#1b2430}}.fd{{font-size:28px;fill:#44546a}}.fm{{font-size:30px;font-weight:700;fill:#10243f}}
.mod{{border-top:10px solid var(--c)}}.mod h2{{margin-bottom:8px}}.mod p{{font-size:30px}}.mod p+p{{margin-top:10px;color:#44546a;font-size:27px}}
table{{width:100%;border-collapse:collapse;font-size:31px;font-variant-numeric:tabular-nums}}th,td{{text-align:right;padding:10px 12px;border-bottom:2px solid #e3e7ec;font-weight:400}}thead th{{color:#44546a;font-size:27px}}tbody th{{text-align:left;white-space:nowrap}}tbody th i{{display:inline-block;width:20px;height:20px;border-radius:5px;margin-right:14px}}td.mejor{{font-weight:750}}tr.regla{{color:#5b6572}}
svg{{width:100%;display:block}}.eje{{font-size:23px;fill:#5b6572}}.et{{font-size:27px;fill:#1b2430}}.val{{font-size:25px;font-weight:700;fill:#1b2430}}h3{{font-size:32px;margin:0 0 12px}}.nota{{font-size:27px;color:#44546a;margin-top:12px;line-height:1.38}}
.comp{{display:flex;flex-direction:column;justify-content:space-between}}.comp svg{{width:80%}}.cap img{{width:100%;display:block;border:2px solid #dfe5ec;border-radius:10px}}
ul{{padding-left:32px}}ul li{{margin-bottom:9px}}
.enl{{display:grid;grid-template-columns:repeat(3,1fr);gap:22px;text-align:center}}.enlace{{display:flex;flex-direction:column;align-items:center;font-size:26px;line-height:1.3;min-width:0}}.enlace b{{font-size:28px;margin:12px 0 4px}}.enlace a{{color:#1b64be;overflow-wrap:anywhere;font-size:21px}}.qr{{width:150px;height:150px}}.qr svg{{width:100%;height:100%}}.vacio{{border:4px dashed #c9a227;border-radius:12px}}
.falta{{background:#fff1bf;color:#5c4700;padding:2px 12px;border-radius:8px;font-weight:600}}
footer{{padding:20px 80px 30px;font-size:24px;line-height:1.4;color:#44546a}}
</style><body>
<header><h1>¿Qué vendedores dejarán de vender en los próximos 90 días?</h1>
<p>Predicción de fuga en Olist con regresión logística, Random Forest y una red neuronal</p>
<div class="eq">{integrantes}</div>
<p style="font-size:30px;margin-top:12px">Proyecto integrador ACA N.º 1 · Aprendizaje Automático · Docente: Hamilton Rivera Flor · Especialización en Inteligencia Artificial · CUN</p></header>
<main>
<div class="f" style="grid-template-columns:1.15fr 1fr"><section><h2>Situación problema</h2><p>Olist reúne a comercios independientes que venden en marketplaces de Brasil. Cuando uno deja de vender, la plataforma pierde su catálogo y sus ingresos. De los vendedores activos el 1 de junio de 2018, el {f(100 * info["fugas_prueba"] / info["n_prueba"], 1)} % no registró pedidos en los 90 días siguientes.</p></section>
<section><h2>Objetivo</h2><p>Integrar los datos de ventas, catálogo, reseñas, pagos y logística para comparar tres modelos que anticipen qué vendedores dejarán de vender, y mostrar el resultado en una app que ayude a decidir a quién contactar primero.</p></section></div>
<section class="num"><div><b>{f(met.loc[N, "ROC-AUC"].max(), 2)}</b><span>ROC-AUC del mejor modelo, Random Forest, en la prueba</span></div><div><b>{int(rf["fugas encontradas"])} de {info["fugas_prueba"]}</b><span>fugas halladas al contactar al 20 % con más riesgo</span></div><div><b>{f(rf["veces mejor que al azar"], 1)} veces</b><span>más acierto que elegir vendedores al azar</span></div><div><b>{f(info["filas_crudas"] / 1e6, 2)} M</b><span>de filas en nueve tablas integradas</span></div></section>
<section><h2>Arquitectura de datos</h2><div class="arq"><div class="src">{fuentes}</div>
<div class="caja"><b>Limpieza e integración</b><span>112.650 ítems en una sola tabla. Se retiran 261.831 coordenadas duplicadas y 551 reseñas repetidas.</span></div>
<div class="caja"><b>Panel mensual</b><span>{mil(info["n_panel"])} observaciones de {mil(info["vendedores_panel"])} vendedores, con 28 variables de actividad, valor, servicio y logística.</span></div>
<div class="caja"><b>Modelos y app</b><span>Mediana para nulos, logaritmo, escalado y one-hot. La app carga los tres modelos ya entrenados.</span></div></div></section>
<section><h2>Diagrama de flujo</h2>{flujo}</section>
<div class="f" style="grid-template-columns:repeat(3,1fr)">
<section class="mod" style="--c:{COL[N[0]]}"><h2>Regresión logística</h2><p>Suma ponderada de las variables convertida en probabilidad. Es la referencia interpretable: cada peso indica cuánto influye una variable.</p><p>Clásico lineal · regularización L2, C = 0,03</p></section>
<section class="mod" style="--c:{COL[N[1]]}"><h2>Random Forest</h2><p>Promedia 400 árboles de decisión, cada uno con una muestra distinta. Capta relaciones no lineales sin escalar los datos.</p><p>Clásico de ensamble · profundidad 10, mínimo 20 casos por hoja</p></section>
<section class="mod" style="--c:{COL[N[2]]}"><h2>Red neuronal (MLP)</h2><p>Dos capas ocultas de 64 y 32 neuronas ReLU y una salida sigmoide. Aprende combinaciones no lineales de las variables.</p><p>Red neuronal · dropout 0,4, L2 y {info["epocas"]} épocas</p></section></div>
<div class="f" style="grid-template-columns:1.36fr 1fr"><section class="comp"><h2>Comparativa de los tres modelos</h2>{tabla}
<div><h3>ROC-AUC con intervalo del 95 %</h3>{g_auc}</div><div><h3>Fugas halladas al contactar a {k20} vendedores (20 %)</h3>{g_neg}</div>
<p class="nota">Los tres modelos superan a la regla de ordenar por días sin vender. Entre ellos hay un empate estadístico: los intervalos de sus diferencias incluyen el cero. En negrita, el valor más alto de los tres modelos.</p></section>
<div class="f" style="align-content:space-between"><section class="cap"><h2>App: simular un vendedor</h2><img src="{img("simulador.png")}"></section><section class="cap"><h2>App: priorizar la cartera</h2><img src="{img("cartera.png")}"></section></div></div>
<div class="f" style="grid-template-columns:1.35fr 1fr"><section><h2>Conclusiones</h2><ul><li><b>La fuga se puede anticipar</b> con datos que la plataforma ya registra.</li><li><b>La red neuronal no supera a los modelos clásicos</b> en estos datos tabulares.</li><li><b>Recomendación:</b> Random Forest para priorizar y regresión logística para explicar cada caso.</li><li><b>Límites:</b> los datos son una muestra de 2017 y 2018, y cerca de la mitad de las alertas son falsas. Sirve para priorizar contactos, no para decidir automáticamente.</li></ul></section>
<section><h2>Enlaces públicos</h2><div class="enl">{enlaces}</div></section></div>
</main>
<footer>Datos: Olist. (2018). <i>Brazilian E-Commerce Public Dataset by Olist</i>. Kaggle; copia oficial en github.com/olist/work-at-olist-data. Apoyo conceptual: Alpaydin, E. (2021). <i>Machine learning</i>. MIT Press. · Janiesch, C., Zschech, P., &amp; Heinrich, K. (2021). Machine learning and deep learning. <i>Electronic Markets, 31</i>(3), 685-695.</footer>
</body></html>"""

with sync_playwright() as p:
    b = p.chromium.launch(channel="chrome", args=["--no-sandbox"])
    g = b.new_page(viewport={"width": 2900, "height": 4104})
    g.set_content(html, wait_until="load")
    alto = g.evaluate("document.body.scrollHeight")
    assert alto <= 4105, f"el contenido desborda la página: {alto} px"
    g.pdf(path=str(R / "poster/Poster_ACA1_Fuga_Vendedores_Olist.pdf"), width="594mm", height="841mm", print_background=True, scale=2245 / 2900)
    b.close()
print("Póster generado")
