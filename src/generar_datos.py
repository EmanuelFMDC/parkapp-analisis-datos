"""
Genera los datos crudos (zona raw / bronce) del Data Lake de ParkApp.

ParkApp todavía es un prototipo (prueba beta en la zona del Estadio Jalisco), así que no
tiene usuarios reales. Este script simula un primer año de operación usando las cifras
de la tesis (recintos, aforos, tarifas, zona beta, políticas de cancelación). Todos los
datos son SIMULADOS y reproducibles (semilla fija).

Salida:
  datalake/raw/texto/resenas.csv          320 reseñas de conductores
  datalake/raw/imagenes/<clase>/*.png     120 fotos de espacios (4 clases)
  datalake/raw/audio/<clase>/*.wav        40 notas de audio de incidentes (4 clases)
  datalake/raw/series/reservas_diarias.csv 365 días de reservas en la zona beta
"""
import os
import csv
import math
import random
from datetime import date, timedelta

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.io import wavfile
from scipy.signal import lfilter

SEED = 23310025
BASE = os.path.join(os.path.dirname(__file__), "..", "datalake", "raw")
rng = np.random.default_rng(SEED)
random.seed(SEED)

RECINTOS = {  # aforo de la tesis (lámina 3)
    "Estadio Jalisco": 46355, "Estadio Akron": 55020,
    "Estadio 3 de Marzo": 18779, "Auditorio Telmex": 11500,
}
EVENTOS = {
    "Estadio Jalisco": ["el partido del Atlas", "el clásico tapatío", "el concierto en el Jalisco", "la final"],
    "Estadio Akron": ["el partido de Chivas", "el concierto en el Akron", "el partido del Mundial"],
    "Estadio 3 de Marzo": ["el partido de los Tecos", "el juego en el 3 de Marzo"],
    "Auditorio Telmex": ["el concierto en el Telmex", "el show en el Auditorio Telmex"],
}


# ---------------------------------------------------------------- 1. TEXTO
FRASES = {
    "seguridad": {
        "neg": ["me dio desconfianza dejar el carro ahí", "la calle estaba muy oscura y no había nadie vigilando",
                "a mi coche le rayaron la puerta mientras estaba en el concierto", "la zona se sentía insegura de noche",
                "no había cámaras ni portón, cualquiera podía entrar", "al regresar encontré el espejo roto",
                "un franelero se acercó a pedir dinero aunque ya había pagado"],
        "pos": ["se sentía seguro, la cochera tiene portón y cámara", "el anfitrión estuvo cuidando los carros todo el partido",
                "nadie se acercó al carro, muy tranquilo", "la cochera estaba cerrada con llave y me sentí seguro",
                "dejé el coche con confianza porque el lugar tenía vigilancia"],
    },
    "acceso": {
        "neg": ["no encontré la entrada y di varias vueltas", "la ubicación del mapa estaba mal por una cuadra",
                "el portón no abría y tuve que llamar al anfitrión", "esperé al anfitrión casi veinte minutos para entrar",
                "la calle estaba cerrada por el operativo y no pude llegar", "las indicaciones para entrar no eran claras"],
        "pos": ["llegué directo con la navegación de la app", "fue muy fácil encontrar el lugar",
                "el anfitrión abrió el portón justo a tiempo", "las indicaciones para llegar estaban muy claras",
                "entré sin problema aunque había mucho tráfico"],
    },
    "precio": {
        "neg": ["está muy caro para lo que ofrece", "me cobraron la tarifa de zona de recinto aunque estaba lejos",
                "la penalización por cancelar me pareció excesiva", "el cobro por hora extra no estaba claro",
                "con la comisión y el IVA salió más caro de lo que pensaba", "cobran más que el estacionamiento del estadio"],
        "pos": ["buen precio comparado con los franeleros", "más barato que el estacionamiento oficial del estadio",
                "el precio fue justo por la cercanía", "pagué menos de lo que cobran en la calle",
                "vale la pena pagar un poco más por tener el lugar asegurado"],
    },
    "espacio": {
        "neg": ["el cajón estaba muy angosto", "mi camioneta no cabía bien en el lugar",
                "las fotos no coincidían con el espacio real", "había charcos y basura en el cajón",
                "el espacio era más pequeño de lo que decía la publicación", "tuve que sacar el carro para que saliera otro"],
        "pos": ["el espacio es amplio y cabe una camioneta", "las fotos eran iguales al lugar",
                "el cajón estaba limpio y techado", "había espacio de sobra para estacionarse",
                "el lugar está tal cual lo describen"],
    },
    "salida": {
        "neg": ["a la salida del partido no podía sacar el carro", "otros carros bloquearon la salida",
                "tardé casi una hora en salir por el tráfico", "el anfitrión no estaba para abrir al final del evento",
                "me cobraron tiempo extra porque el evento terminó tarde"],
        "pos": ["salí rapidísimo después del concierto", "estaba a dos cuadras del estadio y caminé muy poco",
                "a la salida no hubo nada de tráfico en esa calle", "el anfitrión abrió en cuanto llegué después del partido",
                "la salida fue muy rápida por una calle alterna"],
    },
}
INICIOS = ["Fui a {ev} y", "Reservé para {ev};", "Usé ParkApp para {ev} y", "Para {ev}", "Primera vez que uso la app:",
           "Lo usé en {ev}.", "Rentamos el lugar para {ev} y", ""]
CIERRES = {"neg": ["No lo vuelvo a usar.", "Deberían revisar esto.", "Mala experiencia.", "Espero que lo mejoren.", ""],
           "pos": ["Lo recomiendo.", "Sí lo volvería a usar.", "Excelente servicio.", "Muy buena opción.", ""]}


def generar_resenas(n=320):
    filas = []
    inicio = date(2025, 12, 1)
    aspectos = list(FRASES)
    pesos = [0.27, 0.21, 0.20, 0.17, 0.15]  # seguridad pesa más: es el riesgo nº 1 de la tesis
    for i in range(n):
        recinto = random.choices(list(RECINTOS), weights=[0.45, 0.25, 0.15, 0.15])[0]
        asp = random.choices(aspectos, weights=pesos)[0]
        sent = "neg" if random.random() < (0.55 if asp in ("seguridad", "acceso") else 0.42) else "pos"
        partes = [random.choice(FRASES[asp][sent])]
        if random.random() < 0.45:  # aspecto secundario
            asp2 = random.choice([a for a in aspectos if a != asp])
            s2 = sent if random.random() < 0.7 else ("pos" if sent == "neg" else "neg")
            conector = random.choice([", además ", " y ", ". También ", ", pero "]) if s2 == sent else random.choice([", aunque ", ", pero ", ". Eso sí, "])
            partes.append(conector + random.choice(FRASES[asp2][s2]))
        ev = random.choice(EVENTOS[recinto])
        ini = random.choice(INICIOS).format(ev=ev)
        cuerpo = "".join(partes)
        texto = (ini + " " + cuerpo).strip().replace(" a el ", " al ").replace("Fui a el", "Fui al")
        texto = ". ".join(p[:1].upper() + p[1:] for p in texto.split(". "))
        if not texto.endswith("."):
            texto += "."
        texto = (texto + " " + random.choice(CIERRES[sent])).strip()
        if sent == "neg":
            cal = random.choices([1, 2, 3], weights=[0.45, 0.4, 0.15])[0]
        else:
            cal = random.choices([3, 4, 5], weights=[0.1, 0.35, 0.55])[0]
        fecha = inicio + timedelta(days=int(rng.integers(0, 365)))
        filas.append({"id_resena": f"R{i+1:04d}", "fecha": fecha.isoformat(), "recinto": recinto,
                      "aspecto_principal": asp, "sentimiento": sent, "calificacion": cal, "texto": texto})
    ruta = os.path.join(BASE, "texto", "resenas.csv")
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    return ruta


# ---------------------------------------------------------------- 2. IMÁGENES
def _ruido(img, s=10):
    """Simula fotos reales de celular: encuadre recortado, espejo, desenfoque, sombras, luz y ruido variables."""
    W, H = img.size
    esc = rng.uniform(0.55, 1.0)                       # recorte/zoom aleatorio
    w, h = int(W * esc), int(H * esc)
    x0, y0 = int(rng.integers(0, W - w + 1)), int(rng.integers(0, H - h + 1))
    img = img.crop((x0, y0, x0 + w, y0 + h)).resize((W, H))
    if random.random() < 0.5:
        img = img.transpose(Image.FLIP_LEFT_RIGHT)
    img = img.filter(ImageFilter.GaussianBlur(float(rng.uniform(0, 1.8))))
    d = ImageDraw.Draw(img)
    for _ in range(int(rng.integers(0, 4))):          # objetos/sombras que tapan parte de la escena
        x, y = int(rng.integers(0, W)), int(rng.integers(0, H))
        r = int(rng.integers(W // 10, W // 3))
        g = int(rng.integers(0, 140))
        d.ellipse([x - r, y - r, x + r, y + r], fill=(g, g, g))
    a = np.asarray(img).astype(np.float64)
    a = a * rng.uniform(0.45, 1.35) + rng.uniform(-30, 30, 3)   # exposición y balance de blancos
    a = a + rng.normal(0, s * rng.uniform(1, 3.5), a.shape)
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def _color_auto():
    return random.choice([(200, 30, 30), (240, 240, 240), (30, 30, 30), (40, 70, 160), (150, 150, 155), (120, 20, 30), (230, 200, 60)])


def _auto(d, x, y, w, h):
    d.rounded_rectangle([x, y, x + w, y + h], radius=max(2, w // 6), fill=_color_auto(), outline=(20, 20, 20))


def img_techada(S=128):
    pared = tuple(int(v) for v in rng.integers([200, 180, 150], [245, 225, 200]))
    im = Image.new("RGB", (S, S), pared)
    d = ImageDraw.Draw(im)
    d.rectangle([0, 0, S, int(S * rng.uniform(0.12, 0.22))], fill=(110, 90, 80))  # techo / losa
    y0 = int(S * 0.72)
    d.rectangle([0, y0, S, S], fill=(150, 150, 150))  # piso de concreto
    if random.random() < 0.6:  # portón de lámina con franjas
        x0, x1 = int(S * rng.uniform(0.05, 0.2)), int(S * rng.uniform(0.8, 0.95))
        for k, yy in enumerate(range(int(S * 0.25), y0, 6)):
            d.rectangle([x0, yy, x1, yy + 4], fill=(90, 90, 95) if k % 2 else (120, 120, 125))
    else:
        _auto(d, int(S * 0.2), int(S * 0.45), int(S * 0.6), int(S * 0.3))
    d.rectangle([int(S * 0.02), int(S * 0.2), int(S * 0.06), y0], fill=(90, 80, 70))  # columna
    return im


def img_descubierto(S=128):
    asf = int(rng.integers(55, 85))
    im = Image.new("RGB", (S, S), (asf, asf, asf + 3))
    d = ImageDraw.Draw(im)
    paso = int(rng.integers(18, 26))
    for x in range(-paso, S + paso, paso):  # líneas blancas vista aérea
        d.line([x, int(S * 0.1), x + int(rng.integers(-6, 7)), int(S * 0.45)], fill=(235, 235, 235), width=2)
        d.line([x, int(S * 0.55), x + int(rng.integers(-6, 7)), int(S * 0.9)], fill=(235, 235, 235), width=2)
    for x in range(2, S - paso, paso):
        if random.random() < 0.55:
            _auto(d, x + 3, int(S * 0.14), paso - 7, int(S * 0.27))
        if random.random() < 0.55:
            _auto(d, x + 3, int(S * 0.59), paso - 7, int(S * 0.27))
    if random.random() < 0.5:
        d.rectangle([0, int(S * 0.46), S, int(S * 0.54)], fill=(asf + 15,) * 3)
    return im


def img_subterraneo(S=128):
    g = int(rng.integers(25, 45))
    im = Image.new("RGB", (S, S), (g, g, g + 5))
    d = ImageDraw.Draw(im)
    for k in range(int(rng.integers(2, 4))):  # lámparas
        cx = int(S * (0.2 + 0.3 * k)) + int(rng.integers(-8, 8))
        d.ellipse([cx - 10, 4, cx + 10, 14], fill=(250, 245, 200))
    for x in [int(S * 0.15), int(S * 0.55), int(S * 0.9)]:  # columnas con franja amarilla
        xx = x + int(rng.integers(-6, 6))
        d.rectangle([xx, int(S * 0.15), xx + 10, int(S * 0.85)], fill=(115, 115, 110))
        d.rectangle([xx, int(S * 0.72), xx + 10, int(S * 0.78)], fill=(230, 190, 30))
    d.polygon([(0, S), (S, S), (int(S * 0.7), int(S * 0.75)), (int(S * 0.3), int(S * 0.75))], fill=(g + 30, g + 30, g + 30))
    if random.random() < 0.6:
        _auto(d, int(S * 0.3), int(S * 0.6), int(S * 0.22), int(S * 0.18))
    return im.filter(ImageFilter.GaussianBlur(0.6))


def img_calle(S=128):
    im = Image.new("RGB", (S, S), (135, 190, 235))  # cielo
    d = ImageDraw.Draw(im)
    x = 0
    while x < S:  # fachadas de colores
        w = int(rng.integers(25, 50))
        col = random.choice([(220, 120, 60), (240, 210, 90), (90, 160, 120), (200, 80, 90), (230, 230, 220), (120, 140, 200)])
        top = int(S * rng.uniform(0.12, 0.3))
        d.rectangle([x, top, x + w, int(S * 0.62)], fill=col)
        d.rectangle([x + w // 3, int(S * 0.42), x + 2 * w // 3, int(S * 0.62)], fill=(70, 50, 40))
        x += w
    if random.random() < 0.6:  # árbol
        tx = int(rng.integers(10, S - 20))
        d.ellipse([tx - 14, int(S * 0.15), tx + 14, int(S * 0.45)], fill=(50, 130, 50))
    d.rectangle([0, int(S * 0.62), S, int(S * 0.7)], fill=(190, 190, 185))  # banqueta
    d.rectangle([0, int(S * 0.7), S, S], fill=(70, 70, 72))  # calle
    d.line([0, int(S * 0.7), S, int(S * 0.7)], fill=(220, 200, 60), width=2)  # guarnición
    if random.random() < 0.8:
        _auto(d, int(rng.integers(5, S // 2)), int(S * 0.72), int(S * 0.45), int(S * 0.16))
    return im


def generar_imagenes(n_por_clase=30):
    fns = {"cochera_techada": img_techada, "lote_descubierto": img_descubierto,
           "subterraneo": img_subterraneo, "frente_calle": img_calle}
    for clase, fn in fns.items():
        carpeta = os.path.join(BASE, "imagenes", clase)
        os.makedirs(carpeta, exist_ok=True)
        for i in range(n_por_clase):
            S = int(random.choice([128, 160, 200]))  # tamaños distintos, como fotos reales
            im = _ruido(fn(S), s=8).rotate(float(rng.uniform(-6, 6)), fillcolor=(0, 0, 0))
            im.save(os.path.join(carpeta, f"{clase}_{i+1:03d}.png"))


# ---------------------------------------------------------------- 3. AUDIO
def _env(n, a=0.02, r=0.1, sr=16000):
    e = np.ones(n)
    na, nr = int(a * sr), int(r * sr)
    e[:na] = np.linspace(0, 1, na)
    e[-nr:] = np.linspace(1, 0, nr)
    return e


def audio_claxon(sr, dur):
    t = np.arange(int(sr * dur)) / sr
    f0 = rng.uniform(380, 480)
    s = sum((0.6 / k) * np.sign(np.sin(2 * np.pi * f0 * k * t)) for k in (1, 1.26))  # dos tonos tipo claxon
    patron = np.zeros_like(t)
    p = 0.0
    while p < dur:
        L = rng.uniform(0.15, 0.6)
        patron[(t >= p) & (t < p + L)] = 1
        p += L + rng.uniform(0.1, 0.35)
    return s * patron + rng.normal(0, 0.03, t.size)


def audio_alarma(sr, dur):
    t = np.arange(int(sr * dur)) / sr
    vel = rng.uniform(1.5, 4)
    f = 900 + 500 * np.sin(2 * np.pi * vel * t)  # sirena que sube y baja
    fase = 2 * np.pi * np.cumsum(f) / sr
    return 0.7 * np.sin(fase) + 0.2 * np.sin(2 * fase) + rng.normal(0, 0.03, t.size)


def audio_motor(sr, dur):
    t = np.arange(int(sr * dur)) / sr
    rpm_hz = rng.uniform(25, 45)
    s = sum((1 / k) * np.sin(2 * np.pi * rpm_hz * k * t + rng.uniform(0, 6)) for k in range(1, 7))
    s *= 1 + 0.4 * np.sin(2 * np.pi * rng.uniform(4, 9) * t)
    ruido = lfilter([1], [1, -0.97], rng.normal(0, 0.05, t.size))  # rumble grave
    return 0.4 * s + ruido


def audio_multitud(sr, dur):
    n = int(sr * dur)
    blanco = rng.normal(0, 1, n)
    rosa = lfilter([0.049922, -0.095993, 0.050613, -0.004408], [1, -2.494956, 2.017265, -0.522189], blanco)
    t = np.arange(n) / sr
    gritos = 1 + 0.8 * np.clip(np.sin(2 * np.pi * rng.uniform(0.3, 1.0) * t), 0, None)
    voz = 0.15 * np.sin(2 * np.pi * (rng.uniform(180, 320) + 40 * np.sin(2 * np.pi * 3 * t)) * t)
    return rosa * gritos * 3 + voz


def generar_audios(n_por_clase=10):
    fns = {"claxon": audio_claxon, "alarma_auto": audio_alarma, "motor": audio_motor, "multitud_evento": audio_multitud}
    for clase, fn in fns.items():
        carpeta = os.path.join(BASE, "audio", clase)
        os.makedirs(carpeta, exist_ok=True)
        for i in range(n_por_clase):
            sr = int(random.choice([16000, 22050, 44100]))  # celulares graban a distintas frecuencias
            dur = float(rng.uniform(1.4, 3.2))
            x = fn(sr, dur) * _env(int(sr * dur), sr=sr)
            x = x / (np.abs(x).max() + 1e-9) * rng.uniform(0.3, 0.95)  # volumen distinto
            wavfile.write(os.path.join(carpeta, f"{clase}_{i+1:02d}.wav"), sr, (x * 32767).astype(np.int16))


# ---------------------------------------------------------------- 4. SERIE DE TIEMPO
def generar_serie():
    """Reservas diarias en la zona beta (Estadio Jalisco, lámina 13), 1-dic-2025 a 30-nov-2026."""
    inicio = date(2025, 12, 1)
    dias = [inicio + timedelta(days=i) for i in range(365)]
    # Calendario de eventos en el Estadio Jalisco: Atlas de local cada ~2 semanas en temporada
    # (Clausura ene-may, Apertura jul-nov) + conciertos ~1 por mes.
    eventos = {}
    d = date(2026, 1, 10)
    while d <= date(2026, 11, 30):
        if d.month in (1, 2, 3, 4, 5, 7, 8, 9, 10, 11):
            eventos[d] = "partido"
        d += timedelta(days=14)
    for m in range(1, 12):
        dd = date(2026, m, int(rng.integers(5, 26)))
        while dd in eventos:
            dd += timedelta(days=1)
        if m != 6:
            eventos[dd] = "concierto"
    eventos[date(2025, 12, 13)] = "concierto"
    filas = []
    ruido_ar = 0.0
    for i, dia in enumerate(dias):
        adopcion = 6 + 40 / (1 + math.exp(-(i - 160) / 45))           # crecimiento de usuarios (logístico)
        semana = {0: 0.85, 1: 0.8, 2: 0.85, 3: 0.95, 4: 1.2, 5: 1.45, 6: 1.3}[dia.weekday()]
        ev = eventos.get(dia, "")
        extra = 0
        if ev == "partido":
            extra = rng.uniform(1.8, 2.6) * adopcion
        elif ev == "concierto":
            extra = rng.uniform(2.5, 3.5) * adopcion
        ruido_ar = 0.55 * ruido_ar + rng.normal(0, 2.2)                # inercia día a día (AR(1))
        mu = max(adopcion * semana + extra + ruido_ar, 0.5)
        reservas = int(rng.poisson(mu))
        cajones = int(round(25 + 95 / (1 + math.exp(-(i - 140) / 50)))) # anfitriones que se suman a la zona
        filas.append({"fecha": dia.isoformat(), "reservas": reservas, "cajones_publicados": cajones,
                      "evento": 1 if ev else 0, "tipo_evento": ev, "dia_semana": dia.weekday()})
    ruta = os.path.join(BASE, "series", "reservas_diarias.csv")
    with open(ruta, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)
    return ruta


if __name__ == "__main__":
    print(generar_resenas())
    generar_imagenes()
    generar_audios()
    print(generar_serie())
    print("Datos crudos generados en", os.path.abspath(BASE))
