# %% [markdown]
# # ParkApp · Análisis de datos aplicado al proyecto (Tercer parcial)
# **Jorge Emanuel Frías Martín del Campo · 23310025 · Gabriel Alejandro Martínez Ascencio · 23310026 · 7° B · CETI**
#
# **Pregunta de análisis:** *¿Qué preocupa a los conductores cuando rentan un cajón en ParkApp, qué tipos de espacio
# publican los anfitriones y cuántas reservas habrá en la zona del Estadio Jalisco en las próximas semanas, para saber
# si los cajones publicados alcanzan?*
#
# **Sobre los datos.** ParkApp está en prueba beta (zona del Estadio Jalisco) y todavía no tiene usuarios reales. Como permite
# la actividad, trabajé con **datos simulados** de un primer año de operación (dic-2025 a nov-2026), generados con
# `src/generar_datos.py` a partir de las cifras de la tesis: aforos de los recintos, tarifas, zona beta, políticas de
# cancelación y riesgos identificados. Cada fuente simula un dato que la app generaría en producción:
#
# | Tipo | Fuente en ParkApp | Cantidad |
# |---|---|---|
# | Texto | Reseñas que deja el conductor al terminar la reserva | 320 |
# | Imágenes | Fotos que sube el anfitrión al publicar su espacio (paso 2 «Describir») | 120 (4 clases) |
# | Audio | Notas de voz/audio adjuntas a un reporte de incidente | 40 (4 clases) |
# | Serie de tiempo | Reservas diarias en la zona beta | 365 días |
#
# Todas las técnicas se implementan con numpy, scipy y scikit-learn (`src/parkapp_utils.py`), para que el notebook
# corra igual en una computadora sin librosa ni statsmodels. Al final de la Fase 3 hay una celda opcional que valida
# los resultados con statsmodels si está instalado (por ejemplo, en Google Colab).

# %%
import os, sys, glob, json, warnings
from datetime import date, timedelta
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt
from PIL import Image
from scipy.io import wavfile
from scipy.signal import spectrogram
from skimage.feature import hog
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA, NMF, FastICA
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold

sys.path.insert(0, os.path.abspath("../src"))
from parkapp_utils import (normalizar_audio, caracteristicas_audio, limpiar_texto, acf, pacf,
                           descomponer, adf, ljung_box, SARIMAX)

warnings.filterwarnings("ignore")
LAKE = os.path.abspath("../datalake")
RAW, PROC, CUR = (os.path.join(LAKE, z) for z in ("raw", "processed", "curated"))
os.makedirs(PROC, exist_ok=True); os.makedirs(CUR, exist_ok=True)
COLORES = ["#2a78d6", "#eb6834", "#1baf7a", "#6250d6"]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e5e0", "font.size": 9})
np.random.seed(23310025)
pd.set_option("display.width", 220); pd.set_option("display.max_columns", 20)
print("Data Lake:", os.path.relpath(LAKE, os.path.abspath("..")))

# %% [markdown]
# ---
# # Fase 1 · Datos no estructurados y Data Lake (tema 5)
# ## 5.1 Audio
# Los archivos crudos vienen como se grabarían en distintos celulares: **frecuencias de muestreo de 16, 22.05 y
# 44.1 kHz** y **duraciones de 1.4 a 3.2 s**. Primero los normalizo a 16 kHz, amplitud [−1, 1] y 2 s exactos
# (recorte centrado o relleno con ceros).

# %%
filas, senales = [], {}
for ruta in sorted(glob.glob(f"{RAW}/audio/*/*.wav")):
    sr, x = wavfile.read(ruta)
    clase = ruta.split(os.sep)[-2]
    xn = normalizar_audio(x, sr, 16000, 2.0)
    senales[os.path.basename(ruta)] = (clase, xn)
    filas.append({"archivo": os.path.basename(ruta), "clase": clase, "sr_original": sr,
                  "duracion_original_s": round(len(x) / sr, 2), **caracteristicas_audio(xn, 16000)})
audio = pd.DataFrame(filas)
print("Clips:", len(audio), "| por clase:", audio.clase.value_counts().to_dict())
print("Frecuencias originales:", sorted(audio.sr_original.unique()), "Hz → todas a 16000 Hz")
print("Duración original: %.2f a %.2f s → todas a 2.00 s" % (audio.duracion_original_s.min(), audio.duracion_original_s.max()))
display(audio.groupby("clase")[["mfcc_1", "mfcc_2", "rms", "zcr", "centroide_hz"]].mean().round(3))

# %% [markdown]
# Características extraídas por clip (16 en total): **13 MFCC** (promedio por trama de 25 ms con salto de 10 ms),
# **energía RMS**, **tasa de cruces por cero (ZCR)** y **centroide espectral**.

# %%
ejemplos = ["claxon_01.wav", "motor_01.wav"]
fig, ax = plt.subplots(2, 2, figsize=(10, 5.2))
for j, nombre in enumerate(ejemplos):
    clase, x = senales[nombre]
    t = np.arange(len(x)) / 16000
    ax[0, j].plot(t, x, lw=0.5, color=COLORES[j])
    ax[0, j].set_title(f"Forma de onda · {clase}"); ax[0, j].set_xlabel("s")
    f, tt, S = spectrogram(x, 16000, nperseg=512, noverlap=352)
    ax[1, j].pcolormesh(tt, f, 10 * np.log10(S + 1e-12), shading="auto", cmap="magma", vmin=-110, vmax=-30)
    ax[1, j].set_ylim(0, 4000); ax[1, j].set_title(f"Espectrograma · {clase}")
    ax[1, j].set_xlabel("s"); ax[1, j].set_ylabel("Hz"); ax[1, j].grid(False)
plt.tight_layout(); plt.show()
audio.to_csv(f"{PROC}/audio_caracteristicas.csv", index=False)

# %% [markdown]
# **Comentario.** El **claxon** aparece por pulsos (se ve el encendido y apagado en la forma de onda) y su espectrograma
# muestra **líneas horizontales** bien definidas (el tono base de ~400–500 Hz y sus armónicos hasta 4 kHz), porque es un tono
# casi constante. El **motor** es una señal continua, sin pausas ni líneas definidas. Su energía está repartida como
# ruido, más intensa en la parte baja del espectro (giro del motor y retumbe grave). Por eso el motor tiene el centroide
# espectral y el ZCR más bajos de las cuatro clases (~1.3 kHz y 0.05), contra ~2.8 kHz y 0.22 del claxon.

# %% [markdown]
# ## 5.2 Texto
# Limpieza de las 320 reseñas: minúsculas → quitar acentos, signos y números → quitar stopwords en español
# (lista propia, con palabras de dominio como «app» o «lugar») → **stemming** por reglas de sufijos.

# %%
resenas = pd.read_csv(f"{RAW}/texto/resenas.csv")
resenas["texto_limpio"] = resenas.texto.apply(limpiar_texto)
pd.set_option("display.max_colwidth", 120)
display(resenas[["texto", "texto_limpio"]].head(4))
print("Documentos:", len(resenas), "| palabras promedio por reseña antes/después: %.1f / %.1f" %
      (resenas.texto.str.split().str.len().mean(), resenas.texto_limpio.str.split().str.len().mean()))

# %%
vec = TfidfVectorizer(min_df=2, ngram_range=(1, 1))
Xtf = vec.fit_transform(resenas.texto_limpio)
vocab = np.array(vec.get_feature_names_out())
print("Matriz TF-IDF:", Xtf.shape, "(documentos × términos)")
peso = np.asarray(Xtf.sum(axis=0)).ravel()
top = pd.DataFrame({"termino": vocab, "peso_tfidf_total": peso}).sort_values("peso_tfidf_total", ascending=False).head(15)
display(top.reset_index(drop=True).round(2))
fig, ax = plt.subplots(figsize=(7, 3.6))
ax.barh(top.termino[::-1], top.peso_tfidf_total[::-1], color=COLORES[0], height=0.65)
ax.set_xlabel("Suma del peso TF-IDF en las 320 reseñas"); ax.set_title("15 términos con mayor peso"); ax.grid(axis="y", visible=False)
plt.tight_layout(); plt.show()
pd.DataFrame(Xtf.toarray(), columns=vocab).assign(id_resena=resenas.id_resena).to_csv(f"{PROC}/texto_tfidf.csv", index=False)
resenas.to_csv(f"{PROC}/resenas_limpias.csv", index=False)

# %% [markdown]
# **Opcional: sentimiento por aspecto.** Cada reseña simulada trae su calificación de 1 a 5. Se consideran negativas las de
# 1 o 2 estrellas.

# %%
sent = (resenas.assign(negativa=resenas.calificacion <= 2)
        .groupby("aspecto_principal").agg(resenas=("id_resena", "count"), pct_negativas=("negativa", "mean"),
                                          calificacion_prom=("calificacion", "mean"))
        .sort_values("pct_negativas", ascending=False))
sent["pct_negativas"] = (100 * sent.pct_negativas).round(1)
display(sent.round(2))

# %% [markdown]
# ## 5.3 Imágenes
# 120 fotos de espacios en 4 clases (30 c/u): cochera techada, lote descubierto, estacionamiento subterráneo y
# cajón frente a la calle. Vienen en tamaños distintos (128, 160 y 200 px). Las redimensiono a **64×64**, las paso a **escala de grises**
# y extraigo descriptores **HOG** (celdas de 8×8, bloques de 2×2, 9 orientaciones), además de un histograma de color de
# 8 bins por canal.

# %%
clases_img = ["cochera_techada", "lote_descubierto", "subterraneo", "frente_calle"]
X_hog, X_col, y_img, muestras = [], [], [], {c: [] for c in clases_img}
for c in clases_img:
    for ruta in sorted(glob.glob(f"{RAW}/imagenes/{c}/*.png")):
        im = Image.open(ruta).convert("RGB").resize((64, 64))
        gris = np.asarray(im.convert("L"), dtype=float) / 255
        X_hog.append(hog(gris, orientations=9, pixels_per_cell=(8, 8), cells_per_block=(2, 2)))
        a = np.asarray(im)
        X_col.append(np.concatenate([np.histogram(a[..., k], bins=8, range=(0, 255))[0] / a[..., k].size for k in range(3)]))
        y_img.append(c)
        if len(muestras[c]) < 4:
            muestras[c].append(gris)
X_hog, X_col, y_img = np.array(X_hog), np.array(X_col), np.array(y_img)
print("Matriz HOG:", X_hog.shape, "| histograma de color:", X_col.shape)
fig, ax = plt.subplots(4, 4, figsize=(7, 7))
for i, c in enumerate(clases_img):
    for j in range(4):
        ax[i, j].imshow(muestras[c][j], cmap="gray"); ax[i, j].axis("off")
    ax[i, 0].set_title(c, loc="left", fontsize=9)
plt.suptitle("Muestra por clase (64×64, escala de grises)"); plt.tight_layout(); plt.show()
pd.DataFrame(X_hog, columns=[f"hog_{i}" for i in range(X_hog.shape[1])]).assign(clase=y_img).to_csv(f"{PROC}/imagenes_hog.csv", index=False)

# %% [markdown]
# ## 5.4 Data Lake
# Estructura en carpetas locales con las tres zonas que pide la actividad. En producción, la misma estructura vive en
# un bucket de **Google Cloud Storage**, que ParkApp ya usa para las fotos de los espacios (lámina 11 de la tesis).
#
# | Zona | Contenido en ParkApp | Formato |
# |---|---|---|
# | `raw/` (bronce) | .wav, .png, reseñas y reservas tal como llegan | Original |
# | `processed/` (plata) | Texto limpio, TF-IDF, MFCC, HOG, serie limpia | CSV |
# | `curated/` (oro) | Temas NMF, componentes, pronóstico y alertas de capacidad | CSV / JSON |
#
# El catálogo se genera automáticamente recorriendo el lago. Uso CSV en lugar de Parquet para que los archivos se
# puedan abrir sin pyarrow; el formato está permitido en la actividad.

# %%
DESCR = {
    "raw/texto": ("Reseñas de conductores (simuladas)", "Texto", "App móvil · pantalla de calificación"),
    "raw/imagenes": ("Fotos de espacios publicadas por anfitriones (simuladas)", "Imagen", "App móvil · paso Describir"),
    "raw/audio": ("Audios adjuntos a reportes de incidente (simulados)", "Audio", "App móvil · reporte de incidente"),
    "raw/series": ("Reservas diarias zona beta Estadio Jalisco (simuladas)", "Serie de tiempo", "MongoDB · colección reservas"),
    "processed": ("Datos limpios y matrices de características", "Tabular", "Notebook de análisis"),
    "curated": ("Resultados listos para el producto", "Tabular / JSON", "Notebook de análisis"),
}
def catalogo():
    filas = []
    for raiz, _, archivos in os.walk(LAKE):
        rel = os.path.relpath(raiz, LAKE)
        if rel == "." or not archivos:
            continue
        clave = next((k for k in DESCR if rel.startswith(k)), None)
        if clave is None:
            continue
        desc, tipo, origen = DESCR[clave]
        ext = sorted({os.path.splitext(a)[1] for a in archivos})
        tam = sum(os.path.getsize(os.path.join(raiz, a)) for a in archivos)
        if rel.startswith("raw/") and rel.count("/") >= 2:   # subcarpetas de clase → una fila por carpeta
            nombre = rel
        else:
            for a in sorted(archivos):
                filas.append({"nombre": a, "ruta": f"{rel}/{a}", "zona": rel.split("/")[0], "origen": origen, "tipo": tipo,
                              "formato": os.path.splitext(a)[1], "num_archivos": 1, "tamano_kb": round(os.path.getsize(os.path.join(raiz, a)) / 1024, 1),
                              "fecha": date.today().isoformat(), "responsable": "Jorge Emanuel Frías", "descripcion": desc})
            continue
        filas.append({"nombre": rel.split("/")[-1], "ruta": rel + "/", "zona": "raw", "origen": origen, "tipo": tipo,
                      "formato": ",".join(ext), "num_archivos": len(archivos), "tamano_kb": round(tam / 1024, 1),
                      "fecha": date.today().isoformat(), "responsable": "Jorge Emanuel Frías", "descripcion": desc})
    return pd.DataFrame(filas).sort_values(["zona", "ruta"]).reset_index(drop=True)
cat = catalogo()
display(cat[["zona", "ruta", "tipo", "formato", "num_archivos", "tamano_kb", "origen"]])

# %%
diag = os.path.abspath("../docs/diagrama_datalake.png")
if os.path.exists(diag):
    fig, ax = plt.subplots(figsize=(10, 6.2)); ax.imshow(Image.open(diag)); ax.axis("off")
    ax.set_title("Integración de ParkApp con el Data Lake"); plt.tight_layout(); plt.show()

# %% [markdown]
# ---
# # Fase 2 · Reducción de dimensión (tema 6)
# ## 6. PCA (características de audio)
# Estandarizo las 16 características (media 0, desviación 1) porque tienen escalas muy distintas: el centroide está
# en miles de Hz y el ZCR entre 0 y 1. Sin estandarizar, el centroide dominaría la varianza.

# %%
cols_audio = [c for c in audio.columns if c.startswith("mfcc_")] + ["rms", "zcr", "centroide_hz"]
Za = StandardScaler().fit_transform(audio[cols_audio])
pca_a = PCA().fit(Za)
acum = np.cumsum(pca_a.explained_variance_ratio_)
n90 = int(np.argmax(acum >= 0.90) + 1)
print(f"Componentes para ≥ 90 % de varianza: {n90} de {len(cols_audio)} (acumulada = {acum[n90-1]:.3f})")
P = pca_a.transform(Za)
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
ax[0].plot(range(1, len(acum) + 1), acum, marker="o", color=COLORES[0], ms=4)
ax[0].axhline(0.9, color="#52514e", ls=":", lw=1); ax[0].axvline(n90, color="#52514e", ls=":", lw=1)
ax[0].set_xlabel("Número de componentes"); ax[0].set_ylabel("Varianza explicada acumulada"); ax[0].set_title("PCA · audio")
for k, c in enumerate(sorted(audio.clase.unique())):
    m = audio.clase.values == c
    ax[1].scatter(P[m, 0], P[m, 1], s=28, color=COLORES[k], label=c, edgecolor="white", lw=0.6)
ax[1].set_xlabel(f"PC1 ({pca_a.explained_variance_ratio_[0]:.0%})"); ax[1].set_ylabel(f"PC2 ({pca_a.explained_variance_ratio_[1]:.0%})")
ax[1].legend(frameon=False, fontsize=8); ax[1].set_title("Proyección PC1 vs PC2")
plt.tight_layout(); plt.show()
cargas = pd.DataFrame(pca_a.components_[:2].T, index=cols_audio, columns=["PC1", "PC2"])
display(cargas.reindex(cargas.PC1.abs().sort_values(ascending=False).index).head(8).round(3))

# %% [markdown]
# **Interpretación de las cargas.** **PC1 (53 % de la varianza)** tiene cargas positivas en los MFCC 2 a 8 y negativas en
# los MFCC 10–12, el **centroide espectral** y el **ZCR**. Es un eje de «brillo»: en el extremo positivo está el **motor**
# (energía en frecuencias bajas) y en el negativo el **claxon** (tonos agudos con armónicos). **PC2 (23 %)** tiene su carga
# más fuerte, negativa, en la **energía RMS** y separa a la **alarma**, que es el sonido más fuerte y continuo, del resto.
# Con 4 componentes se conserva el 93 % de la información de las 16 características.

# %% [markdown]
# ## 6.1 NMF sobre la matriz TF-IDF (temas de las reseñas)
# La matriz TF-IDF solo tiene valores no negativos, así que NMF la factoriza como **X ≈ W·H**: W indica cuánto pesa cada
# tema en cada reseña y H cuánto pesa cada término en cada tema. Probé de 3 a 8 componentes y me quedé con **6**:
# con 5, «precio» y «espacio» salían mezclados con la salida del evento, y con 7 u 8 aparecían temas repetidos.

# %%
errores = {k: NMF(n_components=k, init="nndsvda", random_state=0, max_iter=600).fit(Xtf).reconstruction_err_ for k in range(3, 9)}
print("Error de reconstrucción por k:", {k: round(v, 3) for k, v in errores.items()})
nmf = NMF(n_components=6, init="nndsvda", random_state=0, max_iter=600)
W = nmf.fit_transform(Xtf); H = nmf.components_
temas = pd.DataFrame({f"Tema {k+1}": vocab[np.argsort(H[k])[::-1][:10]] for k in range(6)})
display(temas)

# %%
# Nombres asignados por mí después de leer las 10 palabras principales de cada tema:
NOMBRES_TEMA = {0: "Atención del anfitrión", 1: "Confianza al dejar el coche", 2: "Salida y cobros",
                3: "Encontrar el lugar", 4: "Seguridad de la cochera", 5: "Precio y tamaño del espacio"}
tema_dom = W.argmax(axis=1)
resenas["tema_nmf"] = [NOMBRES_TEMA[k] for k in tema_dom]
print({f"Tema {k+1}": v for k, v in NOMBRES_TEMA.items()})
tab = pd.crosstab(resenas.tema_nmf, resenas.aspecto_principal)
display(tab)
pureza = tab.max(axis=1).sum() / tab.values.sum()
print(f"Pureza respecto al aspecto principal etiquetado: {pureza:.1%} (baja a propósito: casi la mitad de las reseñas mezcla dos aspectos)")
neg = resenas.assign(neg=resenas.calificacion <= 2).groupby("tema_nmf").neg.mean().sort_values(ascending=False)
print("\n% de reseñas negativas por tema:"); print((100 * neg).round(1).to_string())
json.dump({"temas": {NOMBRES_TEMA[k]: list(vocab[np.argsort(H[k])[::-1][:10]]) for k in range(6)},
           "pct_negativas": (100 * neg).round(1).to_dict()}, open(f"{CUR}/temas_resenas_nmf.json", "w"), ensure_ascii=False, indent=2)

# %% [markdown]
# ## 6.2 ICA · separar sonidos mezclados
# Caso de uso: un anfitrión manda un audio de un incidente grabado en la calle, donde se oyen a la vez un claxon,
# una alarma y un motor. Mezclo artificialmente 3 clips con una matriz A (como si fueran 3 micrófonos) y uso
# **FastICA** para recuperar las fuentes. Para comparar, aplico **PCA** a la misma mezcla.

# %%
fuentes = np.vstack([senales["claxon_03.wav"][1], senales["alarma_auto_03.wav"][1], senales["motor_03.wav"][1]])
nombres_f = ["claxon", "alarma", "motor"]
A = np.array([[1.0, 0.6, 0.4], [0.5, 1.0, 0.7], [0.3, 0.5, 1.0]])
mezclas = A @ fuentes + 0.01 * np.random.randn(*fuentes.shape)
ica = FastICA(n_components=3, random_state=0, whiten="unit-variance", max_iter=1000)
S_ica = ica.fit_transform(mezclas.T).T
S_pca = PCA(n_components=3).fit_transform(mezclas.T).T
def emparejar(S):
    C = np.abs(np.corrcoef(np.vstack([fuentes, S]))[:3, 3:])
    orden = C.argmax(axis=1)
    return orden, C[np.arange(3), orden]
o_ica, r_ica = emparejar(S_ica); o_pca, r_pca = emparejar(S_pca)
display(pd.DataFrame({"fuente": nombres_f, "|r| con ICA": r_ica.round(3), "|r| con PCA": r_pca.round(3)}))
fig, ax = plt.subplots(3, 3, figsize=(11, 5.5), sharex=True)
t = np.arange(fuentes.shape[1]) / 16000
for i in range(3):
    ax[i, 0].plot(t, fuentes[i], lw=0.4, color=COLORES[i]); ax[i, 0].set_ylabel(nombres_f[i])
    ax[i, 1].plot(t, mezclas[i], lw=0.4, color="#52514e")
    s = S_ica[o_ica[i]]; s = s * np.sign(np.corrcoef(s, fuentes[i])[0, 1])
    ax[i, 2].plot(t, s / np.abs(s).max(), lw=0.4, color=COLORES[i])
ax[0, 0].set_title("Originales"); ax[0, 1].set_title("Mezclas (micrófonos)"); ax[0, 2].set_title("Recuperadas con ICA")
for a in ax[-1]: a.set_xlabel("s")
plt.tight_layout(); plt.show()

# %% [markdown]
# **ICA vs PCA.** PCA busca direcciones **no correlacionadas** de máxima varianza, así que sus componentes siguen siendo
# mezclas de las fuentes. ICA busca componentes **estadísticamente independientes** (maximiza la no gaussianidad),
# que es justo la propiedad que tienen fuentes físicas distintas. Por eso ICA recupera cada sonido con una correlación
# cercana a 1 y PCA no. ICA no recupera la escala ni el signo originales, por eso normalizo antes de graficar.

# %% [markdown]
# ## 6.3 LDA · fotos de espacios por clase
# LDA es **supervisada**: usa la clase para buscar las direcciones que **maximizan la separación entre clases**
# respecto a la dispersión dentro de cada clase. Con 4 clases genera como máximo 3 componentes. La comparo con PCA
# en 2D sobre la matriz HOG (1,764 dimensiones).

# %%
Zh = StandardScaler().fit_transform(X_hog)
P2 = PCA(n_components=2).fit_transform(Zh)
L2 = LinearDiscriminantAnalysis(n_components=2).fit_transform(Zh, y_img)
fig, ax = plt.subplots(1, 2, figsize=(10, 4))
for k, c in enumerate(clases_img):
    m = y_img == c
    ax[0].scatter(P2[m, 0], P2[m, 1], s=24, color=COLORES[k], label=c, edgecolor="white", lw=0.6)
    ax[1].scatter(L2[m, 0], L2[m, 1], s=24, color=COLORES[k], label=c, edgecolor="white", lw=0.6)
ax[0].set_title("PCA (no supervisada)"); ax[1].set_title("LDA (supervisada)")
ax[0].set_xlabel("PC1"); ax[0].set_ylabel("PC2"); ax[1].set_xlabel("LD1"); ax[1].set_ylabel("LD2")
ax[1].legend(frameon=False, fontsize=8); plt.tight_layout(); plt.show()

# %% [markdown]
# **Clasificador simple** (regresión logística) evaluado con validación cruzada estratificada de 5 particiones. PCA y
# LDA se ajustan **dentro** de cada partición (pipeline), para que la información del conjunto de prueba no se filtre
# al entrenamiento.

# %%
pca_h = PCA().fit(Zh)
n90_h = int(np.argmax(np.cumsum(pca_h.explained_variance_ratio_) >= 0.90) + 1)
cv = StratifiedKFold(5, shuffle=True, random_state=0)
modelos = {
    f"Original HOG ({X_hog.shape[1]} dim)": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
    f"PCA 2 dim": make_pipeline(StandardScaler(), PCA(2), LogisticRegression(max_iter=3000)),
    f"PCA {n90_h} dim (90 % var.)": make_pipeline(StandardScaler(), PCA(n90_h), LogisticRegression(max_iter=3000)),
    "LDA 3 dim": make_pipeline(StandardScaler(), LinearDiscriminantAnalysis(n_components=3), LogisticRegression(max_iter=3000)),
}
res_clf = pd.DataFrame([{"representación": k, "exactitud_media": s.mean(), "desv": s.std()}
                        for k, s in ((k, cross_val_score(m, X_hog, y_img, cv=cv)) for k, m in modelos.items())])
display(res_clf.round(3))
print(f"PCA sobre HOG: {n90_h} componentes explican el 90 % de la varianza")

# %% [markdown]
# **Lectura.** Con las 1,764 dimensiones HOG el clasificador acierta ~86 %. Con PCA reducido a 2 dimensiones baja a ~74 %,
# porque PCA conserva la dirección de mayor varianza, que aquí es sobre todo **iluminación y encuadre** y no el tipo de espacio.
# LDA, con solo 3 dimensiones, se queda en ~82 % porque usa la etiqueta para buscar justamente las direcciones que separan
# las clases. En la gráfica se ve igual: en PCA las clases se enciman y en LDA forman grupos. El subterráneo es la clase más
# fácil (oscuro con lámparas) y la cochera techada y el frente a la calle son las que más se confunden.

# %% [markdown]
# ## Tabla comparativa de técnicas

# %%
comp = pd.DataFrame([
    ["PCA", "Audio (16 caract.)", 16, n90, "No", f"{n90} componentes guardan el 90 %; PC1 = «brillo» del sonido, separa graves de agudos"],
    ["NMF", "Texto (TF-IDF)", Xtf.shape[1], 6, "No", f"6 temas interpretables; el de más quejas es «{neg.index[0]}» ({neg.iloc[0]:.0%} negativas)"],
    ["ICA", "Audio mezclado (3 señales)", 3, 3, "No", f"Recupera claxon, alarma y motor con |r| ≥ {r_ica.min():.3f}; PCA se queda en |r| ≤ {r_pca.max():.2f}"],
    ["LDA", "Imágenes (HOG)", X_hog.shape[1], 3, "Sí",
     f"Exactitud {res_clf.exactitud_media.iloc[3]:.1%} con 3 dim vs {res_clf.exactitud_media.iloc[0]:.1%} con {X_hog.shape[1]}"],
], columns=["Técnica", "Dato", "Dim. antes", "Dim. después", "Supervisada", "Hallazgo para ParkApp"])
display(comp)
comp.to_csv(f"{CUR}/comparativa_reduccion.csv", index=False)

# %% [markdown]
# ---
# # Fase 3 · Modelo autorregresivo y ARIMA (tema 7)
# ## 7.1 Definición
# Un modelo **AR(p)** dice que el valor de hoy se puede explicar como una combinación lineal de los **p valores
# anteriores** de la misma serie, más una constante y un error aleatorio que no se puede predecir:
#
# $$X_t = c + \phi_1 X_{t-1} + \phi_2 X_{t-2} + \dots + \phi_p X_{t-p} + \varepsilon_t$$
#
# Cada $\phi_i$ mide cuánto influye el valor de hace *i* periodos. $\varepsilon_t$ es ruido blanco (media 0, varianza
# constante, sin autocorrelación). ARIMA(p, d, q) extiende la idea: diferencia la serie *d* veces para volverla
# estacionaria y agrega *q* términos de media móvil sobre los errores pasados. SARIMA agrega la misma estructura en
# el periodo estacional *s*, que aquí es la semana (s = 7).
#
# ## 7.2 Ejemplos en ParkApp
# 1. **Reservas diarias en la zona de un recinto** (la serie que modelo abajo). Si ayer hubo muchas reservas, hoy
#    probablemente también, y el sábado se parece al sábado anterior. Sirve para saber si los cajones publicados alcanzan.
# 2. **Peticiones por hora al endpoint de búsqueda geolocalizada** (`/spaces?bbox=`). Antes de un partido las búsquedas suben
#    durante varias horas seguidas. Un AR sobre esa serie permite escalar Cloud Run antes del pico en lugar de reaccionar
#    cuando ya hay latencia.

# %% [markdown]
# ## 7.3 Serie, ACF y PACF

# %%
serie = pd.read_csv(f"{RAW}/series/reservas_diarias.csv", parse_dates=["fecha"])
print(f"Observaciones: {len(serie)} días ({serie.fecha.min().date()} a {serie.fecha.max().date()}) | eventos: {serie.evento.sum()}")
serie["tipo_evento"] = serie.tipo_evento.fillna("ninguno")   # día sin evento: no es un dato faltante
print("Valores faltantes:", serie.isna().sum().sum(), "| reservas negativas:", (serie.reservas < 0).sum())
serie.to_csv(f"{PROC}/serie_reservas_limpia.csv", index=False)
y = serie.reservas.values.astype(float)
fig, ax = plt.subplots(figsize=(10, 3.2))
ax.plot(serie.fecha, y, lw=1, color=COLORES[0], label="reservas")
ev = serie.evento == 1
ax.scatter(serie.fecha[ev], y[ev], s=14, color=COLORES[1], zorder=3, label="día con evento")
ax.plot(serie.fecha, serie.cajones_publicados, color="#52514e", lw=1, ls="--", label="cajones publicados")
ax.set_ylabel("reservas por día"); ax.legend(frameon=False, ncol=3); ax.set_title("Reservas diarias · zona beta Estadio Jalisco")
plt.tight_layout(); plt.show()

# %%
def graf_acf_pacf(z, titulo, nl=35):
    lim = 1.96 / np.sqrt(len(z))
    fig, ax = plt.subplots(1, 2, figsize=(10, 2.8))
    for a, val, nom in ((ax[0], acf(z, nl), "ACF"), (ax[1], pacf(z, nl), "PACF")):
        a.vlines(range(nl + 1), 0, val, color=COLORES[0]); a.scatter(range(nl + 1), val, s=10, color=COLORES[0])
        a.axhspan(-lim, lim, color="#d9d9d9", alpha=0.6); a.axhline(0, color="black", lw=0.6)
        a.set_title(f"{nom} · {titulo}"); a.set_xlabel("rezago (días)")
    plt.tight_layout(); plt.show()
graf_acf_pacf(y, "serie original")
pa = pacf(y, 35)
sig = [k for k in range(1, 15) if abs(pa[k]) > 1.96 / np.sqrt(len(y))]
print("Rezagos con PACF significativa (1–14):", sig)

# %% [markdown]
# La ACF decae muy lento (efecto de la tendencia por la adopción de la app) y tiene picos en **7, 14, 21…**
# (estacionalidad semanal). En la PACF los rezagos **1 y 2** son los más fuertes y después aparece el bloque de 5 a 8 y
# de 13 a 14, que corresponde al ciclo semanal. Por eso propongo **p = 2** para la parte regular y dejo el ciclo
# semanal para el término estacional de la sección 7.5. Ajusto el AR(2):

# %%
ar2 = SARIMAX((2, 0, 0)).ajustar(y)
print(f"AR(2):  X_t = {ar2.prm[0]:.2f} + {ar2.prm[1]:.3f}·X(t-1) + {ar2.prm[2]:.3f}·X(t-2) + ε_t    (σ² = {ar2.sigma2:.1f}, AIC = {ar2.aic:.1f})")

# %% [markdown]
# ## 7.4 Estacionalidad y estacionariedad

# %%
tend, est, res = descomponer(y, 7)
fig, ax = plt.subplots(4, 1, figsize=(10, 6.4), sharex=True)
for a, z, nom in zip(ax, [y, tend, est, res], ["serie", "tendencia (media móvil 7 días)", "estacionalidad semanal", "residuo"]):
    a.plot(serie.fecha, z, lw=0.9, color=COLORES[0]); a.set_ylabel(nom, fontsize=8)
plt.tight_layout(); plt.show()
dias = ["lun", "mar", "mié", "jue", "vie", "sáb", "dom"]
print("Efecto estacional por día:", {dias[(serie.fecha.iloc[0].weekday() + i) % 7]: round(float(est[i]), 1) for i in range(7)})

# %%
def reporte_adf(z, nombre):
    r = adf(z)
    concl = "ESTACIONARIA (se rechaza H0)" if r["estadistico"] < r["criticos"]["5%"] else "NO estacionaria (no se rechaza H0)"
    print(f"{nombre:<38} ADF = {r['estadistico']:7.3f}  p = {r['p_valor']:.4f}  crítico 5 % = {r['criticos']['5%']:.3f}  rezagos = {r['rezagos']:2d}  → {concl}")
    return r
r0 = reporte_adf(y, "Serie original")
r1 = reporte_adf(np.diff(y), "1ª diferencia (1−B)")
r7 = reporte_adf(y[7:] - y[:-7], "Diferencia estacional (1−B^7)")
graf_acf_pacf(y[7:] - y[:-7], "diferencia estacional (1−B^7)")

# %% [markdown]
# La serie original **no es estacionaria** porque tiene tendencia: la media sube conforme se suman usuarios. Con una
# diferencia regular o una estacional semanal sí lo es. Como la estacionalidad semanal es fuerte, la diferencia
# estacional (D = 1, s = 7) es la más natural.

# %% [markdown]
# ## 7.5 Modelos ARIMA / SARIMA
# Separo los datos en **80 % entrenamiento (292 días) y 20 % prueba (73 días)** respetando el orden temporal. Comparo con AIC
# dentro de cada familia, porque el AIC solo es comparable entre modelos con la misma diferenciación. Después evalúo
# todos en prueba con MAE y RMSE, pronosticando los 73 días de una sola vez (multi-paso), como se usaría en la realidad.
#
# El tercer modelo agrega como variable exógena el **calendario de eventos** del estadio (1 = hay partido o concierto).
# Esa variable se conoce con semanas de anticipación porque los calendarios se publican antes.

# %%
corte = int(len(y) * 0.8)
ytr, yte = y[:corte], y[corte:]
Xev = serie.evento.values.reshape(-1, 1).astype(float)
candidatos = [((1, 1, 1), (0, 0, 0, 0), False), ((2, 1, 1), (0, 0, 0, 0), False), ((2, 1, 2), (0, 0, 0, 0), False),
              ((1, 0, 1), (0, 1, 1, 7), False), ((2, 0, 0), (0, 1, 1, 7), False), ((1, 0, 1), (1, 1, 1, 7), False),
              ((1, 0, 1), (0, 1, 1, 7), True), ((1, 0, 1), (1, 1, 1, 7), True)]
filas, ajustados = [], {}
for orden, est_o, ex in candidatos:
    m = SARIMAX(orden, est_o, ex).ajustar(ytr, Xev[:corte] if ex else None)
    f, lo, hi = m.pronosticar(len(yte), Xev[corte:] if ex else None)
    lb = ljung_box(m.resid, 14, m.gl_arma)
    ajustados[m.nombre()] = (m, f, lo, hi)
    filas.append({"modelo": m.nombre(), "familia": "d=1" if orden[1] == 1 else ("D=1, s=7" + (" + X" if ex else "")),
                  "AIC": m.aic, "MAE_prueba": np.mean(np.abs(f - yte)), "RMSE_prueba": np.sqrt(np.mean((f - yte) ** 2)),
                  "Ljung-Box p (14)": lb["p_valor"]})
tabla_arima = pd.DataFrame(filas)
display(tabla_arima.round(3))

# %%
mejor_d1 = tabla_arima[tabla_arima.familia == "d=1"].sort_values("AIC").iloc[0].modelo
mejor_s = tabla_arima[tabla_arima.familia == "D=1, s=7"].sort_values("AIC").iloc[0].modelo
mejor_x = tabla_arima[tabla_arima.familia.str.contains("X")].sort_values("AIC").iloc[0].modelo
print("Mejor por AIC (d=1):", mejor_d1, "| mejor por AIC (estacional):", mejor_s, "| con eventos:", mejor_x)
fig, ax = plt.subplots(figsize=(10, 3.6))
fechas_te = serie.fecha.iloc[corte:]
ax.plot(serie.fecha.iloc[corte - 60:corte], ytr[-60:], color="#52514e", lw=1, label="entrenamiento")
ax.plot(fechas_te, yte, color="black", lw=1.2, label="real (prueba)")
for nom, col in ((mejor_d1, COLORES[3]), (mejor_s, COLORES[1]), (mejor_x, COLORES[0])):
    m, f, lo, hi = ajustados[nom]
    ax.plot(fechas_te, f, color=col, lw=1.4, label=nom)
m, f, lo, hi = ajustados[mejor_x]
ax.fill_between(fechas_te, lo, hi, color=COLORES[0], alpha=0.15, label="IC 95 % (con eventos)")
ax.set_ylabel("reservas por día"); ax.legend(frameon=False, fontsize=7, ncol=2); ax.set_title("Pronóstico multi-paso sobre el periodo de prueba")
plt.tight_layout(); plt.show()

# %%
m_best = ajustados[mejor_x][0]
lb = ljung_box(m_best.resid, 14, m_best.gl_arma)
print(f"Ljung-Box {mejor_x}: Q = {lb['Q']:.2f}, gl = {lb['gl']}, p = {lb['p_valor']:.3f} → "
      + ("residuos compatibles con ruido blanco" if lb["p_valor"] > 0.05 else "queda autocorrelación en los residuos"))
for nom in (mejor_d1, mejor_s):
    l2 = ljung_box(ajustados[nom][0].resid, 14, ajustados[nom][0].gl_arma)
    print(f"Ljung-Box {nom}: p = {l2['p_valor']:.4f}")
graf_acf_pacf(m_best.resid, f"residuos {mejor_x}", 28)

# %% [markdown]
# ### Pronóstico del siguiente periodo (1 al 14 de diciembre de 2026)
# Reajusto el mejor modelo con los 365 días y pronostico 14 días. **Supuesto:** el 12 de diciembre (sábado) hay un
# concierto programado en el Estadio Jalisco. Es un supuesto del escenario, no un evento real confirmado. La capacidad es
# el número de cajones publicados al cierre (último valor de la serie).

# %%
mb = ajustados[mejor_x][0]
m_full = SARIMAX((mb.p, mb.d, mb.q), (mb.P, mb.D, mb.Q, mb.s), True).ajustar(y, Xev)
fut = pd.date_range(serie.fecha.iloc[-1] + pd.Timedelta(days=1), periods=14)
Xfut = np.array([[1.0 if d.date() == date(2026, 12, 12) else 0.0] for d in fut])
f, lo, hi = m_full.pronosticar(14, Xfut)
capacidad = int(serie.cajones_publicados.iloc[-1])
pron = pd.DataFrame({"fecha": fut.date, "dia": [dias[d.weekday()] for d in fut], "evento": Xfut[:, 0].astype(int),
                     "pronostico": np.round(f, 1), "ic95_inf": np.round(np.maximum(lo, 0), 1), "ic95_sup": np.round(hi, 1),
                     "capacidad_cajones": capacidad})
pron["alerta"] = np.where(pron.ic95_sup > capacidad, "RIESGO: demanda puede superar cajones",
                          np.where(pron.ic95_sup > 0.8 * capacidad, "Vigilar (>80 % de capacidad)", "OK"))
display(pron)
fig, ax = plt.subplots(figsize=(10, 3.4))
ax.plot(serie.fecha.iloc[-42:], y[-42:], color="black", lw=1.1, label="histórico")
ax.plot(fut, f, color=COLORES[0], lw=1.6, marker="o", ms=3, label="pronóstico")
ax.fill_between(fut, np.maximum(lo, 0), hi, color=COLORES[0], alpha=0.18, label="IC 95 %")
ax.axhline(capacidad, color=COLORES[1], ls="--", lw=1.2, label=f"capacidad ({capacidad} cajones)")
ax.set_ylabel("reservas por día"); ax.legend(frameon=False, fontsize=8, ncol=4); ax.set_title("Pronóstico 1–14 dic 2026 · zona Estadio Jalisco")
plt.tight_layout(); plt.show()
pron.to_csv(f"{CUR}/pronostico_reservas_dic2026.csv", index=False)
json.dump({"modelo": m_full.nombre(), "aic": round(m_full.aic, 2), "capacidad": capacidad,
           "dias_en_riesgo": pron.loc[pron.alerta.str.startswith("RIESGO"), "fecha"].astype(str).tolist(),
           "regla": "alerta si el límite superior del IC 95 % supera los cajones publicados"},
          open(f"{CUR}/alertas_capacidad.json", "w"), ensure_ascii=False, indent=2)

# %% [markdown]
# **Decisión.** Entre semana el pronóstico puntual va de ~38 a ~70 reservas (como máximo 60 % de los 119 cajones). El sábado
# sin evento el límite superior del intervalo llega a ~106 (89 % de la capacidad). El sábado 12 con concierto, **incluso el
# pronóstico puntual (~174) supera los cajones publicados**. Con este pronóstico el equipo decide: (1) **activar
# una campaña de captación de anfitriones** en un radio de 3 km del estadio la semana previa al evento, (2) **mandar una
# alerta al administrador** cuando el pronóstico supere la capacidad y (3) **programar el mantenimiento** y los despliegues
# de la API en los días de menor demanda (lunes a miércoles).

# %% [markdown]
# ### Validación cruzada opcional con statsmodels
# Si statsmodels está instalado (Colab lo trae), esta celda reproduce el ADF y el SARIMAX con la librería estándar para
# comparar con la implementación propia. Si no está instalado, la celda se omite.

# %%
try:
    from statsmodels.tsa.stattools import adfuller
    from statsmodels.tsa.statespace.sarimax import SARIMAX as SM_SARIMAX
    print("ADF statsmodels serie original: stat = %.3f, p = %.4f" % adfuller(y, autolag="AIC")[:2])
    sm = SM_SARIMAX(ytr, exog=Xev[:corte], order=(1, 0, 1), seasonal_order=(0, 1, 1, 7), trend="c").fit(disp=False)
    fs = sm.forecast(len(yte), exog=Xev[corte:])
    print("statsmodels SARIMAX + evento → AIC = %.1f, MAE prueba = %.2f" % (sm.aic, np.mean(np.abs(fs - yte))))
except ImportError:
    print("statsmodels no está instalado en este entorno: se usan solo las implementaciones propias de src/parkapp_utils.py")

# %% [markdown]
# ---
# # Respuesta a la pregunta de análisis

# %%
peor_tema = neg.index[0]
resumen = {
    "Qué preocupa a los conductores": f"«{peor_tema}» es el tema con más reseñas negativas ({neg.iloc[0]:.0%}).",
    "Qué publican los anfitriones": f"Las 4 clases de espacio se distinguen con {res_clf.exactitud_media.iloc[3]:.0%} de exactitud usando solo 3 dimensiones LDA → se puede autoetiquetar la foto al publicar.",
    "Cuántas reservas habrá": f"{m_full.nombre()} pronostica {f.mean():.0f} reservas/día en promedio; el día del evento el IC 95 % llega a {hi.max():.0f} contra {capacidad} cajones.",
}
for k, v in resumen.items():
    print(f"• {k}: {v}")
json.dump(resumen, open(f"{CUR}/respuesta_pregunta.json", "w"), ensure_ascii=False, indent=2)
cat = catalogo(); cat.to_csv(f"{LAKE}/catalogo_datos.csv", index=False)
print(f"\nCatálogo actualizado: {len(cat)} entradas → datalake/catalogo_datos.csv")
