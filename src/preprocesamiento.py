"""Integración, limpieza e ingeniería de características (dataset Olist).

Unidad de análisis: un vendedor activo en una fecha de corte `t`.
  - Activo: registró al menos un pedido en los 90 días anteriores a `t`.
  - Fuga (y = 1): no registró ningún pedido entre `t` y `t` + 90 días.
Toda característica usa solo hechos con marca de tiempo anterior a `t`.
"""
from pathlib import Path

import numpy as np
import pandas as pd

VENTANA = 90      # días que definen "activo" y "fuga"
HISTORIA = 180    # días de historia que alimentan las características

ARCHIVOS = {
    "pedidos": "olist_orders_dataset.csv",
    "items": "olist_order_items_dataset.csv",
    "clientes": "olist_customers_dataset.csv",
    "resenas": "olist_order_reviews_dataset.csv",
    "pagos": "olist_order_payments_dataset.csv",
    "productos": "olist_products_dataset.csv",
    "vendedores": "olist_sellers_dataset.csv",
    "geolocalizacion": "olist_geolocation_dataset.csv",
    "traduccion": "product_category_name_translation.csv",
}

REGIONES = {
    "Sudeste": ["SP", "RJ", "MG", "ES"],
    "Sur": ["PR", "SC", "RS"],
    "Centro-Oeste": ["DF", "GO", "MT", "MS"],
    "Nordeste": ["BA", "PE", "CE", "MA", "PB", "RN", "AL", "SE", "PI"],
    "Norte": ["AM", "PA", "RO", "AC", "AP", "RR", "TO"],
}
ESTADO_A_REGION = {uf: r for r, ufs in REGIONES.items() for uf in ufs}

# Características medidas directamente sobre las tablas
BASE = [
    "recencia_dias", "antiguedad_dias", "pedidos_30", "pedidos_31_60", "pedidos_61_90",
    "pedidos_180", "ingresos_90", "dias_con_venta_90", "productos_90", "categorias_90",
    "precio_medio", "razon_flete", "peso_medio_kg", "fotos_medias", "cuotas_medias",
    "pct_tarjeta", "estados_destino", "distancia_km", "resenas_90", "calificacion_media",
    "pct_resenas_bajas", "pct_entregas_tardias", "dias_despacho",
]
# Características calculadas a partir de las anteriores
DERIVADAS = ["pedidos_90", "ticket_medio", "tendencia", "recencia_relativa"]
NUMERICAS = BASE + DERIVADAS
CATEGORICAS = ["region"]


def cargar(carpeta):
    """Lee las nueve tablas originales sin modificarlas."""
    return {n: pd.read_csv(Path(carpeta) / a) for n, a in ARCHIVOS.items()}


def _haversine(lat1, lon1, lat2, lon2):
    lat1, lon1, lat2, lon2 = (np.radians(x) for x in (lat1, lon1, lat2, lon2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def limpiar(tablas):
    """Corrige tipos, duplicados e incoherencias. Devuelve tablas limpias y un registro."""
    t = {k: v.copy() for k, v in tablas.items()}
    reg = []

    for tabla, cols in {
        "pedidos": ["order_purchase_timestamp", "order_approved_at", "order_delivered_carrier_date",
                    "order_delivered_customer_date", "order_estimated_delivery_date"],
        "resenas": ["review_creation_date", "review_answer_timestamp"],
    }.items():
        for c in cols:
            t[tabla][c] = pd.to_datetime(t[tabla][c])

    g = t["geolocalizacion"]
    n0 = len(g)
    g = g.drop_duplicates()
    reg.append(("geolocalizacion", "filas duplicadas eliminadas", n0 - len(g)))
    dentro = g.geolocation_lat.between(-34, 5.5) & g.geolocation_lng.between(-74, -34)
    reg.append(("geolocalizacion", "coordenadas fuera de Brasil eliminadas", int((~dentro).sum())))
    t["geolocalizacion"] = (
        g[dentro].groupby("geolocation_zip_code_prefix")[["geolocation_lat", "geolocation_lng"]].median()
        .set_axis(["lat", "lng"], axis=1)
    )

    r = t["resenas"].sort_values("review_answer_timestamp")
    n0 = len(r)
    t["resenas"] = r.drop_duplicates("order_id", keep="last")
    reg.append(("resenas", "reseñas repetidas del mismo pedido (queda la última)", n0 - len(t["resenas"])))

    p = t["productos"].merge(t["traduccion"], how="left", on="product_category_name")
    reg.append(("productos", "productos sin categoría → 'sin_categoria'", int(p.product_category_name.isna().sum())))
    p["categoria"] = p.product_category_name_english.fillna(p.product_category_name).fillna("sin_categoria")
    cero = p.product_weight_g.eq(0)
    reg.append(("productos", "peso igual a 0 → nulo", int(cero.sum())))
    p.loc[cero, "product_weight_g"] = np.nan
    t["productos"] = p

    pg = t["pagos"]
    malo = pg.payment_type.eq("not_defined")
    reg.append(("pagos", "pagos 'not_defined' eliminados", int(malo.sum())))
    pg = pg[~malo].copy()
    cero = pg.payment_installments.eq(0)
    reg.append(("pagos", "cuotas igual a 0 → 1", int(cero.sum())))
    pg.loc[cero, "payment_installments"] = 1
    t["pagos"] = pg

    o = t["pedidos"]
    o["dias_despacho"] = (o.order_delivered_carrier_date - o.order_approved_at).dt.total_seconds() / 86400
    neg = o.dias_despacho < 0
    reg.append(("pedidos", "despacho anterior a la aprobación → nulo", int(neg.sum())))
    o.loc[neg, "dias_despacho"] = np.nan
    reg.append(("pedidos", "pedidos sin ítems (no se asocian a un vendedor)",
                int((~o.order_id.isin(t["items"].order_id)).sum())))
    return t, pd.DataFrame(reg, columns=["tabla", "tratamiento", "filas"])


def integrar(t):
    """Une las nueve tablas en una sola, con una fila por ítem vendido."""
    pagos = t["pagos"].groupby("order_id").agg(
        cuotas=("payment_installments", "max"),
        tarjeta=("payment_type", lambda s: float((s == "credit_card").any())))
    df = (
        t["items"]
        .merge(t["pedidos"], on="order_id", how="inner", validate="m:1")
        .merge(t["clientes"], on="customer_id", how="left", validate="m:1")
        .merge(t["productos"], on="product_id", how="left", validate="m:1")
        .merge(t["vendedores"], on="seller_id", how="left", validate="m:1")
        .merge(pagos, on="order_id", how="left", validate="m:1")
        .merge(t["resenas"][["order_id", "review_score", "review_comment_message", "review_answer_timestamp"]],
               on="order_id", how="left", validate="m:1")
    )
    geo = t["geolocalizacion"]
    df = df.join(geo.add_prefix("cli_"), on="customer_zip_code_prefix")
    df = df.join(geo.add_prefix("ven_"), on="seller_zip_code_prefix")
    df["distancia_km"] = _haversine(df.cli_lat, df.cli_lng, df.ven_lat, df.ven_lng)
    df["fecha"] = df.order_purchase_timestamp
    df["region"] = df.seller_state.map(ESTADO_A_REGION)
    return df


def derivar(X):
    """Calcula las características derivadas (la usan el notebook y la app)."""
    X = X.copy()
    X["pedidos_90"] = X.pedidos_30 + X.pedidos_31_60 + X.pedidos_61_90
    X["ticket_medio"] = X.ingresos_90 / X.pedidos_90
    X["tendencia"] = (X.pedidos_30 - X.pedidos_61_90) / (X.pedidos_30 + X.pedidos_61_90 + 1)
    # Recencia comparada con el intervalo habitual entre pedidos del vendedor
    intervalo = X.antiguedad_dias.clip(lower=1) / X.pedidos_180.clip(lower=1)
    X["recencia_relativa"] = X.recencia_dias / intervalo.clip(lower=1)
    return X


def instantanea(df, t, con_etiqueta=True):
    """Características (y etiqueta) de los vendedores activos en la fecha de corte t."""
    t = pd.Timestamp(t)
    dias = lambda n: pd.Timedelta(days=n)
    previo = df[df.fecha < t]
    h180 = previo[previo.fecha >= t - dias(HISTORIA)]
    h90 = h180[h180.fecha >= t - dias(VENTANA)]
    g = h90.groupby("seller_id")

    X = pd.DataFrame({
        "recencia_dias": (t - g.fecha.max()).dt.total_seconds() / 86400,
        "ingresos_90": g.price.sum(),
        "dias_con_venta_90": h90.assign(d=h90.fecha.dt.date).groupby("seller_id").d.nunique(),
        "productos_90": g.product_id.nunique(),
        "categorias_90": g.categoria.nunique(),
        "precio_medio": g.price.mean(),
        "razon_flete": g.freight_value.sum() / g.price.sum(),
        "peso_medio_kg": g.product_weight_g.mean() / 1000,
        "fotos_medias": g.product_photos_qty.mean(),
        "cuotas_medias": g.cuotas.mean(),
        "pct_tarjeta": g.tarjeta.mean(),
        "estados_destino": g.customer_state.nunique(),
        "distancia_km": g.distancia_km.mean(),
        "region": g.region.first(),
        "estado": g.seller_state.first(),
    })
    # La antigüedad se limita a 180 días: es lo observable en todas las fechas de corte
    X["antiguedad_dias"] = ((t - previo.groupby("seller_id").fecha.min()).dt.total_seconds() / 86400
                            ).reindex(X.index).clip(upper=HISTORIA)
    for nombre, a, b in [("pedidos_30", 0, 30), ("pedidos_31_60", 30, 60), ("pedidos_61_90", 60, 90)]:
        v = h90[(h90.fecha < t - dias(a)) & (h90.fecha >= t - dias(b))]
        X[nombre] = v.groupby("seller_id").order_id.nunique().reindex(X.index).fillna(0)
    X["pedidos_180"] = h180.groupby("seller_id").order_id.nunique().reindex(X.index)

    ped = h180.drop_duplicates(["seller_id", "order_id"])
    # Reseñas: solo las respondidas antes de t
    res = ped[(ped.review_answer_timestamp < t) & (ped.review_answer_timestamp >= t - dias(VENTANA))]
    gr = res.groupby("seller_id").review_score
    X["resenas_90"] = gr.count().reindex(X.index).fillna(0)
    X["calificacion_media"] = gr.mean().reindex(X.index)
    X["pct_resenas_bajas"] = res.assign(b=res.review_score <= 2).groupby("seller_id").b.mean().reindex(X.index)
    # Entregas cuyo plazo prometido ya venció o que ya llegaron antes de t
    llego = ped.order_delivered_customer_date < t
    vencio = ped.order_estimated_delivery_date < t
    con = ped[llego | vencio].copy()
    con["tarde"] = ~(con.order_delivered_customer_date <= con.order_estimated_delivery_date)
    con.loc[(con.order_delivered_customer_date >= t), "tarde"] = True
    X["pct_entregas_tardias"] = con.groupby("seller_id").tarde.mean().reindex(X.index)
    des = ped[ped.order_delivered_carrier_date < t]
    X["dias_despacho"] = des.groupby("seller_id").dias_despacho.mean().reindex(X.index)

    X = derivar(X)
    X.insert(0, "corte", t)
    if con_etiqueta:
        futuro = df[(df.fecha >= t) & (df.fecha < t + dias(VENTANA))].seller_id.unique()
        X["fuga"] = (~X.index.isin(futuro)).astype(int)
    return X.reset_index()


def construir_panel(df, cortes):
    return pd.concat([instantanea(df, t) for t in cortes], ignore_index=True)


def comentarios(df, t):
    """Une los comentarios de cada vendedor respondidos en los 90 días previos a t."""
    t = pd.Timestamp(t)
    r = df[(df.review_answer_timestamp < t) & (df.review_answer_timestamp >= t - pd.Timedelta(days=VENTANA))]
    r = r.dropna(subset=["review_comment_message"]).drop_duplicates(["seller_id", "order_id"])
    return r.groupby("seller_id").review_comment_message.agg(" ".join)
