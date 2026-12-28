# Predicción de fuga de vendedores en Olist

**Autor:** Gustavo Velez Muñoz · **App:** https://aca1aprendizaje-automatico-9ypvkleifdegmhybcomoe6.streamlit.app/ · **Video:** https://youtu.be/sLxHdbK8nvg

Proyecto integrador ACA N.º 1 · Aprendizaje Automático · Especialización en Inteligencia Artificial · CUN

Predice qué vendedores activos de Olist no registrarán pedidos en los 90 días siguientes. Compara regresión logística, Random Forest y una red neuronal (MLP), y ofrece los resultados en una app de Streamlit.

| Modelo | ROC-AUC | PR-AUC | F1 | Precisión | Recall |
|---|---|---|---|---|---|
| Regresión logística | 0,813 | 0,556 | 0,572 | 0,482 | 0,704 |
| Random Forest | 0,819 | 0,572 | 0,578 | 0,480 | 0,726 |
| Red neuronal (MLP) | 0,817 | 0,563 | 0,581 | 0,472 | 0,758 |
| Regla: días sin vender | 0,773 | 0,484 | 0,551 | 0,443 | 0,728 |

Prueba: 1.568 vendedores activos el 1 de junio de 2018, de los que 372 se fueron.

## Ejecutar la app
Probado con Python 3.13.
```bash
pip install -r requirements.txt
streamlit run app.py
```
La app usa los modelos ya entrenados de `modelos/`, así que no necesita los datos originales.

## Reproducir el entrenamiento
```bash
pip install jupyter
jupyter notebook notebook/ACA1_fuga_vendedores_olist.ipynb
```
El notebook descarga los datos de Olist, entrena los modelos y vuelve a generar `modelos/`, `resultados/` y `datos/procesados/`. Tarda unos cuatro minutos.

## Publicar en Streamlit Community Cloud
1. Sube esta carpeta a un repositorio público de GitHub.
2. En https://share.streamlit.io elige el repositorio y el archivo `app.py`.
3. En las opciones avanzadas selecciona Python 3.13.

## Estructura
- `notebook/`: análisis completo, de los datos a la evaluación.
- `src/`: preprocesamiento y modelos, compartidos por el notebook y la app.
- `app.py`: aplicación interactiva.
- `modelos/`, `resultados/`: modelos entrenados, métricas y gráficos.
- `poster/`: póster en PDF y el script que lo genera.

## Datos
Olist. (2018). *Brazilian E-Commerce Public Dataset by Olist* [Conjunto de datos]. Kaggle. Se usa la copia que Olist publica con licencia MIT en https://github.com/olist/work-at-olist-data
