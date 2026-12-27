"""App de Streamlit: riesgo de fuga de vendedores de Olist con tres modelos en vivo."""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
RAIZ = Path(__file__).parent
sys.path.insert(0, str(RAIZ / "src"))

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from modelado import NOMBRES, cargar_red
from preprocesamiento import BASE, CATEGORICAS, REGIONES, derivar

st.set_page_config(page_title="Fuga de vendedores · Olist", page_icon="📉", layout="wide")

COLOR = dict(zip(NOMBRES, ["#257de0", "#f47230", "#00b894"]))
ESCALA = alt.Scale(domain=NOMBRES, range=list(COLOR.values()))
ETIQUETAS = {
    "recencia_dias": "Días desde la última venta", "antiguedad_dias": "Antigüedad (máx. 180 días)",
    "pedidos_30": "Pedidos, últimos 30 días", "pedidos_31_60": "Pedidos, hace 31 a 60 días",
    "pedidos_61_90": "Pedidos, hace 61 a 90 días", "pedidos_90": "Pedidos, 90 días", "pedidos_180": "Pedidos, 180 días",
    "ingresos_90": "Ingresos, 90 días (R$)", "dias_con_venta_90": "Días con venta", "productos_90": "Productos distintos",
    "categorias_90": "Categorías distintas", "precio_medio": "Precio medio (R$)", "razon_flete": "Flete / precio",
    "peso_medio_kg": "Peso medio (kg)", "fotos_medias": "Fotos por producto", "cuotas_medias": "Cuotas medias",
    "pct_tarjeta": "Pago con tarjeta", "estados_destino": "Estados de destino", "distancia_km": "Distancia al cliente (km)",
    "resenas_90": "Reseñas recibidas", "calificacion_media": "Calificación media", "pct_resenas_bajas": "Reseñas de 1 o 2 estrellas",
    "pct_entregas_tardias": "Entregas tardías", "dias_despacho": "Días hasta el despacho", "ticket_medio": "Ticket medio (R$)",
    "tendencia": "Tendencia de pedidos", "recencia_relativa": "Pausa frente a su ritmo habitual", "region": "Región",
}


@st.cache_resource(show_spinner="Cargando los tres modelos…")
def cargar_modelos():
    m = RAIZ / "modelos"
    return {NOMBRES[0]: joblib.load(m / "logistica.joblib"), NOMBRES[1]: joblib.load(m / "bosque.joblib"),
            NOMBRES[2]: cargar_red(str(m))}


@st.cache_data
def cargar_datos():
    r = RAIZ / "resultados"
    return (pd.read_csv(RAIZ / "datos/procesados/vendedores_prueba.csv"), json.loads((r / "info.json").read_text("utf-8")),
            pd.read_csv(r / "metricas.csv", index_col=0), pd.read_csv(r / "negocio.csv"), pd.read_csv(r / "importancia.csv", index_col=0))


def miles(n):
    return f"{n:,}".replace(",", ".")


def predecir(X):
    return pd.DataFrame({n: m.predict_proba(X)[:, 1] for n, m in modelos.items()}, index=X.index)


def explicar(x):
    """Aporte de cada variable al resultado de la regresión logística (coeficiente × valor estandarizado)."""
    tuberia = modelos[NOMBRES[0]]
    z = tuberia[0].transform(x)[0] * tuberia[-1].coef_[0]
    nombres = [n.split("__")[1] for n in tuberia[0].get_feature_names_out()]
    s = pd.Series(z, ["region" if n.startswith("region_") else n for n in nombres]).groupby(level=0).sum()
    s = s.reindex(s.abs().sort_values(ascending=False).index)[:7]
    return pd.DataFrame({"variable": [ETIQUETAS[i] for i in s.index], "aporte": s.values,
                         "efecto": np.where(s.values > 0, "Aumenta el riesgo", "Reduce el riesgo")})


modelos = cargar_modelos()
vendedores, info, met, negocio, importancia = cargar_datos()
UMBRAL = info["umbrales"]


@st.cache_data
def riesgos_cartera():
    return predecir(vendedores)


riesgos = riesgos_cartera()

st.title("¿Qué vendedores de Olist están por irse?")
st.caption("Probabilidad de que un vendedor activo no registre pedidos en los próximos 90 días, según tres modelos "
           "de aprendizaje automático. Datos: Brazilian E-Commerce Public Dataset by Olist, corte del 1 de junio de 2018.")

t_sim, t_cart, t_comp, t_csv, t_met = st.tabs(["Simular un vendedor", "Priorizar la cartera", "Comparar los modelos",
                                               "Predecir desde un CSV", "Método y límites"])

# ---------------------------------------------------------------- Simulador
with t_sim:
    izq, der = st.columns([1, 1.15], gap="large")
    with izq:
        orden = riesgos[NOMBRES[1]].sort_values(ascending=False).index
        pos = st.selectbox("Vendedor de partida", orden, index=len(orden) // 4,
                           format_func=lambda i: f"{vendedores.seller_id[i][:8]}… · {vendedores.estado[i]} · {int(vendedores.pedidos_90[i])} pedidos en 90 días",
                           help="Vendedores reales del conjunto de prueba, de mayor a menor riesgo.")
        v = vendedores.loc[pos]
        k = lambda n: f"{n}_{pos}"

        st.markdown("**Actividad**")
        a, b, c = st.columns(3)
        p30 = a.number_input("Pedidos, 0 a 30 días", 0, 400, int(v.pedidos_30), key=k("p30"))
        p60 = b.number_input("31 a 60 días", 0, 400, int(v.pedidos_31_60), key=k("p60"))
        p90 = c.number_input("61 a 90 días", 0, 400, int(v.pedidos_61_90), key=k("p90"))
        p180 = st.number_input("Pedidos entre 91 y 180 días atrás", 0, 800, int(v.pedidos_180 - v.pedidos_90), key=k("p180"))

        # La última venta debe caer en el tramo más reciente que tenga pedidos
        tramo = (0.0, 30.0) if p30 else (30.0, 60.0) if p60 else (60.0, 90.0)
        rec0 = float(np.clip(round(v.recencia_dias, 1), *tramo))
        rec = st.slider("Días desde la última venta", *tramo, rec0, 0.1, key=k(f"rec{tramo[0]}"))
        st.markdown("**Valor y servicio**")
        a, b = st.columns(2)
        ticket = a.number_input("Ingreso medio por pedido (R$)", 1.0, 15000.0, float(round(v.ticket_medio, 2)), key=k("ticket"))
        prod = b.number_input("Productos distintos vendidos", 1, 200, int(v.productos_90), key=k("prod"))
        sin_res = pd.isna(v.calificacion_media)
        cal = a.slider("Calificación media", 1.0, 5.0, 4.0 if sin_res else float(round(v.calificacion_media, 1)), 0.1,
                       key=k("cal"), disabled=sin_res, help="Este vendedor no tiene reseñas recientes." if sin_res else None)
        sin_ent = pd.isna(v.pct_entregas_tardias)
        tarde = b.slider("Entregas tardías (%)", 0, 100, 0 if sin_ent else int(round(v.pct_entregas_tardias * 100)),
                         key=k("tarde"), disabled=sin_ent)

    n90 = p30 + p60 + p90
    with der:
        if n90 == 0:
            st.warning("Con cero pedidos en 90 días el vendedor ya no está activo, y el modelo solo se aplica a vendedores activos. "
                       "Añade al menos un pedido.")
        else:
            x = v.to_frame().T.copy()
            cambio = lambda nuevo, original, dec: original if round(original, dec) == round(nuevo, dec) else nuevo
            x["recencia_dias"] = cambio(rec, v.recencia_dias, 1)
            x["pedidos_30"], x["pedidos_31_60"], x["pedidos_61_90"], x["pedidos_180"] = p30, p60, p90, n90 + p180
            x["ingresos_90"] = cambio(ticket, v.ticket_medio, 2) * n90
            x["productos_90"] = prod
            x["dias_con_venta_90"] = np.clip(round(v.dias_con_venta_90 * n90 / v.pedidos_90), 1, min(90, n90))
            if not sin_res:
                x["calificacion_media"] = cambio(cal, v.calificacion_media, 1)
            if not sin_ent:
                x["pct_entregas_tardias"] = cambio(tarde / 100, v.pct_entregas_tardias, 2)
            x = x.astype({c: float for c in BASE})
            x = derivar(x)
            p = predecir(x).iloc[0]

            st.markdown("**Probabilidad de fuga en 90 días**")
            for col, n in zip(st.columns(3), NOMBRES):
                delta = p[n] - riesgos.loc[pos, n]
                with col.container(border=True):
                    st.metric(n, f"{p[n]:.1%}".replace(".", ","), None if abs(delta) < 0.005 else f"{delta * 100:+.0f} puntos", delta_color="inverse")
                    st.markdown("🔴 **Alerta de fuga**" if p[n] >= UMBRAL[n] else "🟢 Sin alerta")
                    st.caption(f"Alerta desde {UMBRAL[n]:.0%}")
            st.caption("Al mover un control aparece el cambio frente a los valores reales del vendedor.")

            e = explicar(x)
            st.markdown("**Qué explica este resultado** (regresión logística)")
            st.altair_chart(
                alt.Chart(e).mark_bar(size=18, cornerRadiusEnd=4).encode(
                    x=alt.X("aporte:Q", title="Aporte frente al vendedor promedio"),
                    y=alt.Y("variable:N", sort=list(e.variable), title=None, axis=alt.Axis(labelLimit=260, labelOverlap=False)),
                    color=alt.Color("efecto:N", scale=alt.Scale(domain=["Aumenta el riesgo", "Reduce el riesgo"], range=["#ec4647", "#257de0"]),
                                    legend=alt.Legend(title=None, orient="top")),
                    tooltip=["variable", alt.Tooltip("aporte:Q", format="+.2f"), "efecto"]).properties(height=alt.Step(28)),
                width="stretch")
            with st.expander("¿Qué pasó en realidad con este vendedor?"):
                st.write("**Se fue:** no registró pedidos entre el 1 de junio y el 29 de agosto de 2018." if v.fuga else
                         "**Siguió activo:** registró al menos un pedido entre el 1 de junio y el 29 de agosto de 2018.")
            st.caption("Las variables que no aparecen en el formulario conservan los valores reales del vendedor.")

# ---------------------------------------------------------------- Cartera
with t_cart:
    a, b, c = st.columns([1.2, 1.2, 1.6])
    modelo = a.selectbox("Modelo", NOMBRES, index=1)
    region = b.multiselect("Región del vendedor", list(REGIONES), placeholder="Todas")
    sel = vendedores.region.isin(region) if region else pd.Series(True, vendedores.index)
    d = vendedores[sel].assign(riesgo=riesgos.loc[sel, modelo]).sort_values("riesgo", ascending=False)
    pct = c.slider("Porcentaje de vendedores que se puede contactar", 5, 100, 20, 5, format="%d%%")
    n = max(1, round(len(d) * pct / 100))
    lista = d.head(n)
    if d.fuga.sum() == 0:
        st.info("En esta selección no hubo fugas reales, así que no se puede medir el acierto.")
    else:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Vendedores a contactar", miles(n))
        m2.metric("Fugas reales encontradas", f"{int(lista.fuga.sum())} de {int(d.fuga.sum())}")
        m3.metric("Acierto de la lista", f"{lista.fuga.mean():.0%}")
        m4.metric("Frente a elegir al azar", f"{lista.fuga.mean() / d.fuga.mean():.1f} veces".replace(".", ","))
    tabla = lista[["seller_id", "estado", "riesgo", "recencia_dias", "pedidos_90", "ingresos_90", "calificacion_media", "fuga"]].copy()
    tabla["fuga"] = tabla.fuga.map({1: "Se fue", 0: "Siguió"})
    st.dataframe(tabla, hide_index=True, height=420, width="stretch", column_config={
        "seller_id": "Vendedor", "estado": "Estado",
        "riesgo": st.column_config.ProgressColumn("Riesgo", min_value=0, max_value=1, format="percent"),
        "recencia_dias": st.column_config.NumberColumn("Días sin vender", format="%.0f"),
        "pedidos_90": st.column_config.NumberColumn("Pedidos, 90 días", format="%d"),
        "ingresos_90": st.column_config.NumberColumn("Ingresos, 90 días (R$)", format="%.2f"),
        "calificacion_media": st.column_config.NumberColumn("Calificación", format="%.1f"), "fuga": "Resultado real"})
    st.download_button("Descargar la lista en CSV", tabla.to_csv(index=False).encode("utf-8-sig"), "vendedores_priorizados.csv", "text/csv")

# ---------------------------------------------------------------- Comparación
with t_comp:
    st.markdown(f"Prueba con **{miles(info['n_prueba'])}** vendedores en una fecha posterior al entrenamiento; **{info['fugas_prueba']}** se fueron.")
    cols = ["ROC-AUC", "PR-AUC", "F1", "Precisión", "Recall", "Exactitud", "Brier"]
    st.dataframe(met[cols].style.format("{:.3f}", na_rep="n/a"), width="stretch")
    a, b = st.columns(2, gap="large")
    ic = pd.DataFrame([{"modelo": n, "auc": met.loc[n, "ROC-AUC"], "bajo": info["ic_auc"][n][0], "alto": info["ic_auc"][n][1]} for n in met.index])
    base = alt.Chart(ic).encode(y=alt.Y("modelo:N", sort=None, title=None, axis=alt.Axis(labelLimit=200)))
    color = alt.Color("modelo:N", scale=alt.Scale(domain=list(met.index), range=list(COLOR.values()) + ["#777777"]), legend=None)
    a.markdown("**ROC-AUC con intervalo del 95 %**")
    a.altair_chart((base.mark_rule(strokeWidth=3).encode(x=alt.X("bajo:Q", scale=alt.Scale(domain=[0.72, 0.86]), title="ROC-AUC"), x2="alto:Q", color=color)
                    + base.mark_circle(size=140, opacity=1).encode(x="auc:Q", color=color, tooltip=["modelo", alt.Tooltip("auc:Q", format=".3f"),
                      alt.Tooltip("bajo:Q", format=".3f"), alt.Tooltip("alto:Q", format=".3f")])).properties(height=230), width="stretch")
    top = importancia.mean(axis=1).nlargest(6).index
    imp = importancia.loc[top].rename(index=ETIQUETAS).rename_axis("variable").reset_index().melt("variable", var_name="modelo", value_name="caída")
    b.markdown("**Variables más influyentes**")
    b.altair_chart(alt.Chart(imp).mark_bar(cornerRadiusEnd=3).encode(
        x=alt.X("caída:Q", title="Caída de ROC-AUC al desordenar la variable"), y=alt.Y("variable:N", sort=[ETIQUETAS[t] for t in top], title=None, axis=alt.Axis(labelLimit=220)),
        yOffset=alt.YOffset("modelo:N", sort=NOMBRES), color=alt.Color("modelo:N", scale=ESCALA, legend=alt.Legend(title=None, orient="top")),
        tooltip=["variable", "modelo", alt.Tooltip("caída:Q", format=".3f")]).properties(height=300), width="stretch")
    st.info("Los tres modelos superan a la regla de recencia. Entre ellos hay un empate estadístico: los intervalos de sus diferencias incluyen el cero.")

# ---------------------------------------------------------------- CSV
with t_csv:
    st.markdown("Sube un archivo con un vendedor por fila. La plantilla incluye las columnas necesarias y tres vendedores de ejemplo.")
    entrada = ["seller_id"] + BASE + CATEGORICAS
    st.download_button("Descargar la plantilla", vendedores[entrada].head(3).to_csv(index=False).encode("utf-8"), "plantilla.csv", "text/csv")
    f = st.file_uploader("Archivo CSV", type="csv")
    if f:
        try:
            nuevos = pd.read_csv(f)
            faltan = [c for c in BASE + CATEGORICAS if c not in nuevos]
            if faltan:
                st.error("Faltan columnas: " + ", ".join(faltan))
            elif nuevos.empty:
                st.error("El archivo no tiene filas.")
            else:
                nuevos[BASE] = nuevos[BASE].apply(pd.to_numeric, errors="raise").astype(float)
                nuevos = derivar(nuevos)
                activos = nuevos.pedidos_90 > 0
                if (~activos).any():
                    st.warning(f"Se omiten {int((~activos).sum())} filas sin pedidos en 90 días: el modelo solo se aplica a vendedores activos.")
                nuevos = nuevos[activos]
                if len(nuevos):
                    sal = pd.concat([nuevos[[c for c in ["seller_id"] if c in nuevos]], predecir(nuevos)], axis=1)
                    st.dataframe(sal, hide_index=True, width="stretch",
                                 column_config={n: st.column_config.ProgressColumn(n, min_value=0, max_value=1, format="percent") for n in NOMBRES})
                    st.download_button("Descargar las predicciones", sal.to_csv(index=False).encode("utf-8-sig"), "predicciones.csv", "text/csv")
        except (ValueError, pd.errors.ParserError) as err:
            st.error(f"No se pudo leer el archivo: {err}")

# ---------------------------------------------------------------- Método
with t_met:
    st.markdown(f"""
**Definiciones.** Un vendedor está *activo* si registró al menos un pedido en los 90 días previos a la fecha de corte.
Hay *fuga* si no registra ninguno en los 90 días siguientes.

**Datos.** Las nueve tablas del dataset ({miles(info['filas_crudas'])} filas) se integran en {miles(info['n_panel'])} observaciones mensuales de
{miles(info['vendedores_panel'])} vendedores. Cada variable usa solo información anterior a la fecha de corte.

**Modelos.** Regresión logística, Random Forest y una red neuronal multicapa. Se entrenan con cortes hasta marzo de 2018 y se prueban en junio de 2018.

**Límites**
- Olist publica una muestra de su operación: un vendedor "sin pedidos" pudo vender fuera de ella.
- Cerca de la mitad de las alertas corresponde a vendedores que habrían seguido activos. Sirven para priorizar contactos, no para decidir automáticamente.
- Mover un control muestra cómo responde el modelo, no el efecto causal de esa acción.
- Los datos son de 2017 y 2018. Un uso real exige reentrenar con datos recientes.
""")
