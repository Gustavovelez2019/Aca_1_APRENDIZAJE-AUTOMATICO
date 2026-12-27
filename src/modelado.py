"""Los tres modelos, su validación temporal y sus métricas."""
import os

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, brier_score_loss, f1_score,
                             precision_score, recall_score, roc_auc_score)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from preprocesamiento import CATEGORICAS, NUMERICAS

SEMILLA = 42
NOMBRES = ["Regresión logística", "Random Forest", "Red neuronal (MLP)"]

# Variables de cola larga: se les aplica log(1 + x) antes de estandarizar
SESGADAS = ["pedidos_30", "pedidos_31_60", "pedidos_61_90", "pedidos_90", "pedidos_180", "ingresos_90",
            "dias_con_venta_90", "productos_90", "categorias_90", "precio_medio", "ticket_medio", "razon_flete",
            "peso_medio_kg", "estados_destino", "distancia_km", "resenas_90", "dias_despacho",
            "recencia_dias", "recencia_relativa"]
OTRAS = [c for c in NUMERICAS if c not in SESGADAS]


def preprocesador(escalar=True):
    """Imputación por mediana y codificación one-hot; logaritmo y escalado si el modelo lo necesita."""
    if escalar:
        log = Pipeline([("imputar", SimpleImputer(strategy="median")),
                        ("log", FunctionTransformer(np.log1p, feature_names_out="one-to-one")),
                        ("escalar", StandardScaler())])
        num = Pipeline([("imputar", SimpleImputer(strategy="median")), ("escalar", StandardScaler())])
    else:
        log = num = SimpleImputer(strategy="median")
    return ColumnTransformer([
        ("log", log, SESGADAS), ("num", num, OTRAS),
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAS),
    ])


def crear_logistica(C=1.0):
    return Pipeline([("prep", preprocesador(True)), ("modelo", LogisticRegression(C=C, max_iter=5000))])


def crear_bosque(max_depth=None, min_samples_leaf=10, max_features="sqrt", n_estimators=400):
    return Pipeline([("prep", preprocesador(False)),
                     ("modelo", RandomForestClassifier(
                         n_estimators=n_estimators, max_depth=max_depth, min_samples_leaf=min_samples_leaf,
                         max_features=max_features, n_jobs=-1, random_state=SEMILLA))])


class RedMLP:
    """Perceptrón multicapa en Keras: capas ReLU con L2 y dropout, y salida sigmoide."""

    def __init__(self, capas=(64, 32), dropout=0.3, l2=1e-4, lr=1e-3, epocas=60, lote=128, semilla=SEMILLA):
        self.capas, self.dropout, self.l2, self.lr = tuple(capas), dropout, l2, lr
        self.epocas, self.lote, self.semilla = epocas, lote, semilla

    def fit(self, X, y, validacion=None, paciencia=8):
        import keras
        keras.utils.set_random_seed(self.semilla)
        self.prep = preprocesador(True).fit(X)
        Z = self.prep.transform(X).astype("float32")
        reg = keras.regularizers.l2(self.l2)
        self.red = keras.Sequential([keras.Input((Z.shape[1],))])
        for n in self.capas:
            self.red.add(keras.layers.Dense(n, activation="relu", kernel_regularizer=reg))
            self.red.add(keras.layers.Dropout(self.dropout))
        self.red.add(keras.layers.Dense(1, activation="sigmoid"))
        self.red.compile(optimizer=keras.optimizers.Adam(self.lr), loss="binary_crossentropy")
        extra = {}
        if validacion is not None:
            Xv, yv = validacion
            extra = dict(validation_data=(self.prep.transform(Xv).astype("float32"), np.asarray(yv, "float32")),
                         callbacks=[keras.callbacks.EarlyStopping(monitor="val_loss", patience=paciencia,
                                                                  restore_best_weights=True)])
        self.historia = self.red.fit(Z, np.asarray(y, "float32"), epochs=self.epocas, batch_size=self.lote,
                                     verbose=0, **extra).history
        if validacion is not None:
            self.mejor_epoca = int(np.argmin(self.historia["val_loss"])) + 1
        return self

    def predict_proba(self, X):
        p = np.asarray(self.red(self.prep.transform(X).astype("float32"), training=False)).ravel().astype(float)
        return np.column_stack([1 - p, p])


def guardar_red(modelo, carpeta):
    joblib.dump(modelo.prep, f"{carpeta}/mlp_preprocesador.joblib", compress=3)
    modelo.red.save(f"{carpeta}/mlp_red.keras")


def cargar_red(carpeta):
    import keras
    modelo = RedMLP()
    modelo.prep = joblib.load(f"{carpeta}/mlp_preprocesador.joblib")
    modelo.red = keras.saving.load_model(f"{carpeta}/mlp_red.keras")
    return modelo


def pliegues(panel):
    """Validación con origen móvil. El último corte de entrenamiento queda 3 meses antes del de validación,
    de modo que su ventana de etiqueta (90 días) ya terminó."""
    for entrena_hasta, valida in [("2017-06-01", "2017-09-01"), ("2017-09-01", "2017-12-01"),
                                  ("2017-12-01", "2018-03-01")]:
        yield panel[panel.corte <= entrena_hasta], panel[panel.corte == valida]


def metricas(y, p, umbral):
    d = (np.asarray(p) >= umbral).astype(int)
    return {"ROC-AUC": roc_auc_score(y, p), "PR-AUC": average_precision_score(y, p),
            "F1": f1_score(y, d), "Precisión": precision_score(y, d, zero_division=0),
            "Recall": recall_score(y, d), "Exactitud": accuracy_score(y, d), "Brier": brier_score_loss(y, p)}


def mejor_umbral(y, p):
    """Umbral que maximiza F1 sobre predicciones de validación (nunca de prueba)."""
    u = np.arange(0.05, 0.96, 0.01)
    return float(u[np.argmax([f1_score(y, np.asarray(p) >= k) for k in u])])


def bootstrap(y, probs, n=2000, semilla=SEMILLA):
    """Réplicas bootstrap de ROC-AUC y PR-AUC; todos los modelos usan las mismas réplicas."""
    rng, y, filas = np.random.default_rng(semilla), np.asarray(y), []
    for b in range(n):
        i = rng.integers(0, len(y), len(y))
        for m, p in probs.items():
            p = np.asarray(p)
            filas.append((b, m, roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])))
    return pd.DataFrame(filas, columns=["replica", "modelo", "ROC-AUC", "PR-AUC"])
