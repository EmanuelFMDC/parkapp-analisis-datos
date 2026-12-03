const fs = require("fs");
const {
  Document, Packer, Paragraph, TextRun, ImageRun, Table, TableRow, TableCell, AlignmentType, HeadingLevel,
  WidthType, ShadingType, BorderStyle, Header, Footer, PageNumber, LevelFormat, PageBreak, VerticalAlign,
} = require("docx");
const { imageSize } = require("./img_size");

const FIG = __dirname + "/figuras/";
const FONT = "Arial";
const W = 9360;

function runs(text, base = {}) {
  const out = []; const re = /(\*\*[^*]+\*\*|\*[^*]+\*)/g; let last = 0, m;
  while ((m = re.exec(text)) !== null) {
    if (m.index > last) out.push(new TextRun({ text: text.slice(last, m.index), ...base }));
    const t = m[0];
    out.push(t.startsWith("**") ? new TextRun({ text: t.slice(2, -2), bold: true, ...base })
      : new TextRun({ text: t.slice(1, -1), italics: true, ...base }));
    last = m.index + t.length;
  }
  if (last < text.length) out.push(new TextRun({ text: text.slice(last), ...base }));
  return out;
}
const P = (t, o = {}) => new Paragraph({ children: runs(t), spacing: { after: 100, line: 360 }, alignment: AlignmentType.JUSTIFIED, ...o });
const H1 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_1, children: [new TextRun(t)] });
const H2 = (t) => new Paragraph({ heading: HeadingLevel.HEADING_2, children: [new TextRun(t)] });
const B = (t, ref = "bul") => new Paragraph({ numbering: { reference: ref, level: 0 }, children: runs(t),
  spacing: { after: 60, line: 360 }, alignment: AlignmentType.JUSTIFIED });
const EQ = (t) => new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 60, after: 100 },
  children: [new TextRun({ text: t, font: "Cambria Math", size: 23 })] });
let figN = 0, tabN = 0;
function FIGURE(file, widthIn, caption) {
  figN++;
  const data = fs.readFileSync(FIG + file);
  const { width, height } = imageSize(data);
  const wPx = Math.round(widthIn * 96), hPx = Math.round(wPx * height / width);
  return [
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { before: 80, after: 20 }, keepNext: true,
      children: [new ImageRun({ type: "png", data, transformation: { width: wPx, height: hPx },
        altText: { title: caption, description: caption, name: file } })] }),
    new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 140 },
      children: [new TextRun({ text: `Figura ${figN}. `, bold: true, size: 19 }), new TextRun({ text: caption, size: 19 })] }),
  ];
}
const bd = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
const borders = { top: bd, bottom: bd, left: bd, right: bd };
function TABLE(caption, header, rows, widths, numeric = false) {
  tabN++;
  const mk = (cells, head) => new TableRow({ tableHeader: head, cantSplit: true, children: cells.map((c, i) => new TableCell({
    borders, width: { size: widths[i], type: WidthType.DXA }, verticalAlign: VerticalAlign.CENTER,
    shading: head ? { fill: "D9D9D9", type: ShadingType.CLEAR, color: "auto" } : undefined,
    margins: { top: 40, bottom: 40, left: 80, right: 80 },
    children: [new Paragraph({ alignment: numeric && i > 0 ? AlignmentType.CENTER : AlignmentType.LEFT,
      children: runs(String(c), { size: 17, bold: head || undefined }) })],
  })) });
  return [
    new Paragraph({ spacing: { before: 120, after: 60 }, keepNext: true,
      children: [new TextRun({ text: `Tabla ${tabN}. `, bold: true, size: 19 }), new TextRun({ text: caption, size: 19 })] }),
    new Table({ width: { size: widths.reduce((a, b) => a + b, 0), type: WidthType.DXA }, columnWidths: widths,
      rows: [mk(header, true), ...rows.map((r) => mk(r, false))] }),
    new Paragraph({ spacing: { after: 80 }, children: [] }),
  ];
}

const c = [];
// ---------------- PORTADA
c.push(new Paragraph({ spacing: { before: 1600 }, alignment: AlignmentType.CENTER,
  children: [new TextRun({ text: "CENTRO DE ENSEÑANZA TÉCNICA INDUSTRIAL", bold: true, size: 28 })] }));
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 900 },
  children: [new TextRun({ text: "Ingeniería en Desarrollo de Software - Análisis de Datos", size: 22 })] }));
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 240, line: 360 },
  children: [new TextRun({ text: "ParkApp: análisis de reseñas, fotos de espacios, audios de incidentes y pronóstico de reservas", bold: true, size: 34 })] }));
c.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 1200 },
  children: [new TextRun({ text: "Actividad integradora del tercer parcial - Reporte técnico", size: 24 })] }));
const portada = [["Alumnos", "Jorge Emanuel Frías Martín del Campo · 23310025"], ["", "Gabriel Alejandro Martínez Ascencio · 23310026"], ["Grupo", "7° B"],
  ["Profesor", "Cesar Octavio Villaseñor Martínez"], ["Proyecto", "ParkApp (proyecto de séptimo semestre)"], ["Fecha", "5 de diciembre de 2026"]];
const nb = { style: BorderStyle.NONE };
c.push(new Table({ width: { size: 7200, type: WidthType.DXA }, columnWidths: [1600, 5600], alignment: AlignmentType.CENTER,
  rows: portada.map(([a, b]) => new TableRow({ children: [
    new TableCell({ width: { size: 1600, type: WidthType.DXA }, borders: { top: nb, bottom: nb, left: nb, right: nb },
      children: [new Paragraph({ children: [new TextRun({ text: a, bold: true })] })] }),
    new TableCell({ width: { size: 5600, type: WidthType.DXA }, borders: { top: nb, bottom: nb, left: nb, right: nb },
      children: [new Paragraph({ children: [new TextRun(b)] })] }),
  ] })) }));
c.push(new Paragraph({ children: [new PageBreak()] }));

// ---------------- 1
c.push(H1("1. Pregunta de análisis"));
c.push(P("ParkApp es la plataforma P2P que desarrollamos para rentar cajones privados cerca de recintos de eventos en la Zona Metropolitana de Guadalajara. En los estadios hay muchos menos cajones que autos: en el Estadio Akron, por ejemplo, el déficit estimado es de 7,670 vehículos por evento. La app conecta a conductores con vecinos que tienen una cochera libre por horas. Para que eso funcione se necesitan tres cosas: que el conductor confíe, que los espacios publicados estén bien descritos y que haya suficientes cajones cuando hay evento. De ahí sale la pregunta que guía este trabajo:"));
c.push(P("*¿Qué preocupa a los conductores cuando rentan un cajón, qué tipos de espacio publican los anfitriones y cuántas reservas habrá en la zona del Estadio Jalisco en las próximas semanas, para saber si los cajones publicados alcanzan?*", { alignment: AlignmentType.CENTER, indent: { left: 400, right: 400 } }));

// ---------------- 2
c.push(H1("2. Datos y Data Lake"));
c.push(P("ParkApp está en prueba beta en la zona del Estadio Jalisco y todavía no genera datos de usuarios. Como permite la actividad, simulé un primer año de operación (diciembre de 2025 a noviembre de 2026) con un script reproducible (semilla fija) calibrado con datos de la tesis: aforos de los recintos, tarifas por zona, la política de cancelación (2 h / 20 %) y los riesgos que identificamos, como daño, fraude o espacios que no coinciden con las fotos. Cada fuente representa un dato que la app real generaría:"));
c.push(...TABLE("Fuentes de datos (simuladas) y punto de la app donde se generan.",
  ["Tipo", "Origen en ParkApp", "Volumen", "Variación incluida"],
  [["Texto", "Reseña del conductor al cerrar la reserva", "320 reseñas", "5 aspectos, positivas/negativas, 4 recintos"],
   ["Imagen", "Fotos del paso «Describir» del anfitrión", "120 fotos, 4 clases", "Tamaño, encuadre, luz, desenfoque y objetos que tapan la escena"],
   ["Audio", "Audio adjunto a un reporte de incidente", "40 clips, 4 clases", "16/22.05/44.1 kHz, 1.4–3.2 s, volumen distinto"],
   ["Serie", "Reservas diarias en la zona beta (MongoDB)", "365 días", "Adopción, ciclo semanal, 33 eventos"]],
  [1100, 3300, 1800, 3160]));
c.push(P("El Data Lake tiene tres zonas: **raw** (archivos originales), **processed** (texto limpio, TF-IDF, MFCC, HOG y serie limpia en CSV) y **curated** (temas NMF, pronóstico y alertas de capacidad en CSV/JSON). Uso CSV en lugar de Parquet para no depender de pyarrow. El catálogo catalogo_datos.csv se genera automáticamente con 20 entradas y registra nombre, ruta, zona, origen, tipo, formato, tamaño, fecha, responsable y descripción. En producción, el lago vive en el mismo bucket de Google Cloud Storage que ya usamos para las fotos. Un job diario lee de MongoDB y escribe en raw, el notebook procesa y la API FastAPI lee de curated para el panel del administrador (Figura 1)."));
c.push(...FIGURE("09_diagrama_1.png", 5.6, "Integración de ParkApp con el Data Lake."));

// ---------------- 3
c.push(H1("3. Métodos"));
c.push(P("Todo está implementado en Python con numpy, scipy y scikit-learn. MFCC, stemming, ACF/PACF, la prueba ADF, Ljung-Box y el estimador SARIMAX los programé en src/parkapp_utils.py, para que el notebook corra sin librosa ni statsmodels. El notebook trae una celda opcional que repite el ADF y el SARIMAX con statsmodels cuando la librería está disponible (por ejemplo, en Colab)."));
c.push(B("**Audio (5.1):** remuestreo a 16 kHz, amplitud [−1, 1] y 2 s exactos. Por clip extraigo 13 MFCC (tramas de 25 ms, banco de 26 filtros Mel y DCT), energía RMS, ZCR y centroide espectral: 16 características."));
c.push(B("**Texto (5.2):** minúsculas, sin acentos ni signos, stopwords en español (más nombres de recintos y frases de cierre genéricas) y stemming por sufijos. TF-IDF con términos que aparecen en al menos 2 reseñas."));
c.push(B("**Imágenes (5.3):** 64×64 en escala de grises, descriptor HOG (celdas de 8×8, bloques de 2×2, 9 orientaciones = 1,764 valores) y un histograma de color."));
c.push(B("**Reducción de dimensión (6):** PCA sobre las 16 características de audio estandarizadas, NMF con 3 a 8 temas sobre TF-IDF, FastICA sobre una mezcla de 3 audios y LDA sobre HOG. La regresión logística se evalúa con validación cruzada estratificada de 5 particiones, con PCA y LDA dentro del pipeline."));
c.push(P("**Series de tiempo (7).** Un modelo AR(p) explica el valor de hoy con los p valores anteriores de la misma serie:"));
c.push(EQ("Xₜ = c + φ₁Xₜ₋₁ + φ₂Xₜ₋₂ + … + φₚXₜ₋ₚ + εₜ"));
c.push(P("SARIMA(p,d,q)(P,D,Q)ₛ agrega diferencias regulares (d) y estacionales (D), media móvil sobre errores pasados y la misma estructura en el periodo s = 7 días. La versión con variable exógena (SARIMAX) agrega el calendario de eventos, que se conoce con semanas de anticipación. Los dos ejemplos que plantee para ParkApp son las **reservas diarias por recinto** y las **peticiones por hora al endpoint de búsqueda geolocalizada**, que sirven para escalar Cloud Run antes de un partido. Se modela el primero."));

// ---------------- 4
c.push(H1("4. Resultados"));
c.push(H2("4.1 Fase 1: datos no estructurados"));
c.push(P("Los 40 audios quedaron en 16 kHz y 2 s. En la Figura 2, el claxon se ve por pulsos y con líneas armónicas definidas, mientras que el motor es continuo, sin líneas y con más energía en frecuencias bajas. Eso se refleja en las características: el motor tiene el centroide más bajo (~1.3 kHz) y el ZCR más bajo (0.05), contra ~2.8 kHz y 0.22 del claxon. En texto, la limpieza bajó de 21.8 a 5.4 palabras por reseña y la matriz TF-IDF quedó de **320 × 141**. Los términos con más peso son *anfitrión, calle, entrada, encontrar, salida, precio y portón*, todos ligados a llegar, entrar y salir del lugar. La matriz HOG de las fotos es de 120 × 1,764."));
c.push(...FIGURE("03_audio_onda_espectro_1.png", 5.6, "Forma de onda y espectrograma de un claxon y un motor."));
c.push(H2("4.2 Fase 2: reducción de dimensión"));
c.push(P("**PCA.** Con 4 de 16 componentes se explica el 93 % de la varianza del audio. PC1 (53 %) es un eje de brillo: tiene carga positiva en los MFCC 2 a 8 y negativa en el centroide y el ZCR, y separa al motor del claxon. PC2 (23 %) depende sobre todo de la energía RMS y aísla a la alarma, el sonido más fuerte. **NMF** con 6 temas dio grupos claros, que nombré a partir de sus 10 palabras principales (Tabla 2). **ICA** recuperó el claxon, la alarma y el motor desde 3 mezclas con |r| ≥ 0.998. PCA aplicado a la misma mezcla se queda en |r| ≤ 0.82, porque solo descorrelaciona y no separa fuentes independientes."));
c.push(...TABLE("Temas encontrados con NMF y porcentaje de reseñas negativas de cada uno.",
  ["Tema (nombre asignado)", "Palabras principales (raíces)", "% negativas"],
  [["Encontrar el lugar", "encontr, entr, vuelta, varia, facil, esper, minuto, veint", "60.0"],
   ["Salida y cobros", "call, salid, rapid, altern, cobran, carr, pagu", "41.4"],
   ["Seguridad de la cochera", "senti, cocher, segur, camar, porton, llav, cerr", "30.6"],
   ["Precio y tamaño del espacio", "preci, cercani, just, franelero, espaci, cabe, ampli, camionet", "24.5"],
   ["Confianza al dejar el coche", "deje, confianz, vigilanci, coch, cuadra, camin", "20.0"],
   ["Atención del anfitrión", "anfitrion, abri, llegu, despu, cuid, porton, tiemp", "15.6"]],
  [2800, 5160, 1400], true));
c.push(P("**LDA.** Con las fotos de espacios, LDA reduce 1,764 dimensiones a 3 y la regresión logística conserva **81.7 %** de exactitud, contra 85.8 % con todas las dimensiones y 74.2 % con PCA en 2D (Figura 3). PCA conserva la variación de luz y encuadre, que no sirve para distinguir el tipo de espacio; LDA usa la etiqueta y busca las direcciones que separan las clases."));
c.push(...FIGURE("14_lda_vs_pca_1.png", 5.6, "Fotos de espacios proyectadas en 2D con PCA y con LDA."));
c.push(...TABLE("Comparación de las cuatro técnicas.",
  ["Técnica", "Dato", "Dim. antes → después", "Supervisada", "Hallazgo para ParkApp"],
  [["PCA", "Audio (16 caract.)", "16 → 4", "No", "93 % de la información en 4 ejes; PC1 separa sonidos graves de agudos"],
   ["NMF", "Texto TF-IDF", "141 → 6", "No", "6 temas; «Encontrar el lugar» concentra las quejas (60 %)"],
   ["ICA", "3 audios mezclados", "3 → 3", "No", "Separa claxon, alarma y motor (|r| ≥ 0.998)"],
   ["LDA", "Fotos (HOG)", "1,764 → 3", "Sí", "81.7 % de exactitud con 3 dimensiones"]],
  [900, 1700, 1700, 1200, 3860]));
c.push(H2("4.3 Fase 3: AR y ARIMA"));
c.push(P("La serie (Figura 4) crece por la adopción de la app, tiene un ciclo semanal (el sábado suma +33.7 reservas respecto al promedio y el martes −11.1) y picos en los 33 días con partido o concierto. La PACF de la serie original destaca los rezagos 1 y 2 y luego el bloque semanal (5–8 y 13–14). Por eso propuse p = 2: el AR(2) ajustado es Xₜ = 20.9 + 0.305·Xₜ₋₁ + 0.131·Xₜ₋₂ + εₜ. La prueba ADF no rechaza la raíz unitaria en la serie original (estadístico −1.00, p = 0.75). Después de una diferencia regular (−13.71) o estacional (−8.33), la serie ya es estacionaria (p < 0.001)."));
c.push(...FIGURE("17_serie_1.png", 6.0, "Reservas diarias simuladas en la zona beta, días con evento y cajones publicados."));
c.push(P("Separé 292 días para entrenamiento y 73 para prueba, respetando el orden temporal, y pronostiqué los 73 días de una sola vez. El AIC solo se compara entre modelos con la misma diferenciación:"));
c.push(...TABLE("Modelos ajustados: AIC en entrenamiento, error en prueba y Ljung-Box de los residuos (14 rezagos).",
  ["Modelo", "AIC", "MAE", "RMSE", "Ljung-Box p"],
  [["ARIMA(1,1,1)", "2661.6", "32.1", "46.9", "0.000"], ["ARIMA(2,1,2)  (mejor AIC con d = 1)", "2636.3", "34.4", "47.4", "0.000"],
   ["SARIMA(1,0,1)(0,1,1)₇", "2468.3", "26.8", "40.3", "0.000"], ["SARIMA(1,0,1)(1,1,1)₇  (mejor AIC estacional)", "2440.8", "25.7", "39.1", "0.159"],
   ["SARIMA(1,0,1)(0,1,1)₇ + evento", "2187.9", "17.6", "24.1", "0.000"], ["**SARIMA(1,0,1)(1,1,1)₇ + evento**", "**2158.8**", "**16.2**", "**22.7**", "**0.533**"]],
  [4360, 1250, 1250, 1250, 1250], true));
c.push(P("Los ARIMA sin término estacional dejan autocorrelación en los residuos y no siguen el ciclo semanal. Agregar el calendario de eventos baja el MAE de 25.7 a **16.2 reservas por día (−37 %)**. Además, sus residuos se comportan como ruido blanco (Ljung-Box p = 0.53). Con ese modelo, reajustado con los 365 días, pronostiqué del 1 al 14 de diciembre de 2026, suponiendo un concierto el sábado 12 (Figura 5)."));
c.push(...FIGURE("25_pronostico_dic_1.png", 6.0, "Pronóstico con intervalo de confianza del 95 % contra los 119 cajones publicados."));
c.push(P("Entre semana el pronóstico va de ~38 a ~70 reservas, es decir, como máximo el 60 % de los cajones. El sábado 5 sin evento el límite superior llega a 106 (89 %). El sábado 12 con concierto **el pronóstico puntual es de 174 reservas y el intervalo llega a 202, contra 119 cajones**. **Decisión:** la semana previa a cada evento se lanza una campaña de captación de anfitriones en un radio de 3 km del recinto. Los despliegues y el mantenimiento de la API se programan de lunes a miércoles, que son los días de menor demanda."));

// ---------------- 5
c.push(H1("5. Conclusiones"));
c.push(P("**Qué preocupa a los conductores.** La mayor parte de las quejas está en *encontrar el lugar* (60 % de las reseñas de ese tema son negativas), seguida de *salida y cobros* (41 %). La seguridad, que en la tesis veíamos como el riesgo principal, genera menos quejas cuando la cochera tiene portón o cámara. **Qué publican los anfitriones.** Las cuatro clases de espacio se reconocen con 82 % de exactitud usando solo 3 dimensiones, así que la clasificación automática de la foto es viable como sugerencia, aunque todavía no como decisión final. **Cuántas reservas habrá.** La demanda es predecible por su ciclo semanal y por el calendario de eventos. En días de evento supera la oferta actual de la zona beta en ~55 cajones. La principal limitación es que los datos son simulados: los parámetros se deben volver a estimar en cuanto la beta genere reservas y reseñas reales, y el pipeline ya está listo para recibirlas en la zona raw."));

// ---------------- 6
c.push(H1("6. Propuesta de mejora: historias de usuario"));
c.push(B("**HU-1. Alerta de capacidad.** *Como administrador, quiero recibir una alerta cuando el límite superior del pronóstico de reservas supere los cajones publicados en la zona de un recinto, para activar a tiempo la captación de anfitriones.* Justificación: el día de evento la demanda pronosticada (174, IC hasta 202) supera los 119 cajones. Criterio: alerta con 7 días de anticipación, leída de curated/alertas_capacidad.json.", "num"));
c.push(B("**HU-2. Punto de entrada verificado.** *Como conductor, quiero ver una foto de la entrada y un pin exacto del portón, para llegar sin dar vueltas.* Justificación: «Encontrar el lugar» es el tema con más quejas (60 % negativas). Criterio: el formulario de publicación pide la foto de la entrada, y el campo sigue dentro del límite de 15 campos de la tesis.", "num"));
c.push(B("**HU-3. Clasificación automática de la foto.** *Como anfitrión, quiero que la app sugiera el tipo de espacio a partir de mi foto, para publicar más rápido y con datos comparables.* Justificación: LDA + regresión logística acierta 81.7 % con 3 dimensiones. Criterio: la sugerencia se puede corregir manualmente y cada corrección se guarda en raw como nueva etiqueta para reentrenar.", "num"));
c.push(B("**HU-4. Desglose del cobro antes de pagar.** *Como conductor, quiero ver tarifa, horas, recargo de zona, comisión e IVA antes de confirmar, para no llevarme sorpresas.* Justificación: el tema «Salida y cobros» es el segundo con más quejas (41 %).", "num"));
c.push(P("**Referencias:** T. Hastie, R. Tibshirani y J. Friedman, *The Elements of Statistical Learning*, 2.ª ed., Springer, 2009; G. E. P. Box, G. M. Jenkins, G. C. Reinsel y G. M. Ljung, *Time Series Analysis: Forecasting and Control*, 5.ª ed., Wiley, 2015; D. D. Lee y H. S. Seung, «Learning the parts of objects by non-negative matrix factorization», *Nature*, vol. 401, pp. 788–791, 1999; A. Hyvärinen y E. Oja, «Independent component analysis: algorithms and applications», *Neural Networks*, vol. 13, pp. 411–430, 2000; F. Pedregosa et al., «Scikit-learn: Machine learning in Python», *JMLR*, vol. 12, pp. 2825–2830, 2011.", { spacing: { before: 160, after: 80, line: 276 } }));

const doc = new Document({
  creator: "Jorge Emanuel Frías Martín del Campo; Gabriel Alejandro Martínez Ascencio", title: "ParkApp - Análisis de datos aplicado al proyecto",
  styles: {
    default: { document: { run: { font: FONT, size: 22 } } },
    paragraphStyles: [
      { id: "Heading1", name: "Heading 1", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 26, bold: true, font: FONT, color: "000000" }, paragraph: { spacing: { before: 240, after: 100 }, outlineLevel: 0, keepNext: true } },
      { id: "Heading2", name: "Heading 2", basedOn: "Normal", next: "Normal", quickFormat: true,
        run: { size: 23, bold: true, font: FONT, color: "000000" }, paragraph: { spacing: { before: 160, after: 80 }, outlineLevel: 1, keepNext: true } },
    ],
  },
  numbering: { config: [
    { reference: "bul", levels: [{ level: 0, format: LevelFormat.BULLET, text: "•", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 460, hanging: 260 } } } }] },
    { reference: "num", levels: [{ level: 0, format: LevelFormat.DECIMAL, text: "%1.", alignment: AlignmentType.LEFT, style: { paragraph: { indent: { left: 460, hanging: 300 } } } }] },
  ] },
  sections: [{
    properties: { page: { size: { width: 12240, height: 15840 }, margin: { top: 1300, right: 1440, bottom: 1300, left: 1440 } }, titlePage: true },
    headers: { default: new Header({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "ParkApp - Análisis de datos - 23310025 / 23310026", size: 16 })] })] }) },
    footers: { default: new Footer({ children: [new Paragraph({ alignment: AlignmentType.RIGHT,
      children: [new TextRun({ text: "Página ", size: 16 }), new TextRun({ children: [PageNumber.CURRENT], size: 16 })] })] }) },
    children: c,
  }],
});
Packer.toBuffer(doc).then((b) => { fs.writeFileSync(__dirname + "/23310025.7B.3P.Proyecto.docx", b); console.log("ok"); });
