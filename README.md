# ParkApp · Análisis de datos aplicado al proyecto (3er parcial)

Jorge Emanuel Frías Martín del Campo (23310025) · 
Gabriel Alejandro Martínez Ascencio (23310026) · 7° B · CETI

Pregunta: *¿Qué preocupa a los conductores cuando rentan un cajón, qué tipos de espacio publican los anfitriones y cuántas
reservas habrá en la zona del Estadio Jalisco, para saber si los cajones publicados alcanzan?*

## Estructura

```
datalake/
  raw/         bronce: audio (.wav), imágenes (.png), reseñas y reservas (.csv) originales
  processed/   plata: texto limpio, TF-IDF, MFCC, HOG, serie limpia (CSV)
  curated/     oro: temas NMF, comparativa, pronóstico y alertas de capacidad (CSV/JSON)
  catalogo_datos.csv
notebooks/
  ParkApp_3P_analisis.ipynb   notebook ejecutado (fases 5.1 a 7.5)
  ParkApp_3P_analisis.py      mismo notebook en formato texto (percent)
src/
  generar_datos.py            simula los datos crudos (semilla fija)
  parkapp_utils.py            MFCC, stemming, ACF/PACF, ADF, Ljung-Box y SARIMAX propios
  ejecutar_notebook.py        ejecuta el .py y genera el .ipynb con salidas
docs/
  23310025.7B.3P.Proyecto.pdf reporte técnico
  diagrama_datalake.mmd/.png  diagrama de integración con ParkApp
  figuras/                    figuras exportadas del notebook
```

## Cómo reproducir

```bash
pip install -r requirements.txt
python src/generar_datos.py                       # 1. datos crudos (zona raw)
jupyter notebook notebooks/ParkApp_3P_analisis.ipynb   # 2. ejecutar todas las celdas
# sin jupyter: python src/ejecutar_notebook.py notebooks/ParkApp_3P_analisis.py notebooks/ParkApp_3P_analisis.ipynb
```

No necesita librosa ni statsmodels. Si statsmodels está instalado (por ejemplo, en Google Colab), una celda opcional
compara el ADF y el SARIMAX propios con los de la librería.

## Sobre los datos

ParkApp está en prueba beta y aún no tiene usuarios reales, así que los datos son **simulados**. Se calibraron con las
cifras de la tesis (aforos, tarifas, zona beta del Estadio Jalisco, política de cancelación y riesgos). Cuando la beta
genere datos reales, se colocan en `datalake/raw/` con la misma estructura y el notebook corre igual.
