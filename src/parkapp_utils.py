"""
Utilidades del análisis de ParkApp, implementadas solo con numpy / scipy / scikit-learn
para que el notebook corra en cualquier equipo (incluido uno sin librosa ni statsmodels).
Cada función indica la fórmula o el método que implementa.
"""
import re
import unicodedata

import numpy as np
from scipy import optimize, stats
from scipy.fft import rfft, dct
from scipy.signal import resample_poly
from math import gcd


# =========================================================== AUDIO (tema 5.1)
def normalizar_audio(x, sr, sr_obj=16000, dur_obj=2.0):
    """Remuestrea a sr_obj Hz, normaliza amplitud a [-1, 1] y recorta/rellena a dur_obj s."""
    x = x.astype(np.float64)
    if x.ndim > 1:
        x = x.mean(axis=1)
    if sr != sr_obj:
        g = gcd(sr, sr_obj)
        x = resample_poly(x, sr_obj // g, sr // g)
    x = x / (np.abs(x).max() + 1e-12)
    n = int(sr_obj * dur_obj)
    if len(x) >= n:
        ini = (len(x) - n) // 2
        x = x[ini:ini + n]
    else:
        x = np.pad(x, (0, n - len(x)))
    return x


def tramas(x, sr, win=0.025, hop=0.010):
    n, h = int(win * sr), int(hop * sr)
    num = 1 + (len(x) - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(num)[:, None]
    return x[idx] * np.hamming(n)


def espectro_potencia(x, sr, nfft=512):
    T = tramas(x, sr)
    return np.abs(rfft(T, n=nfft)) ** 2 / nfft  # (tramas, nfft/2+1)


def banco_mel(sr, nfft=512, nmel=26, fmin=0, fmax=None):
    fmax = fmax or sr / 2
    mel = lambda f: 2595 * np.log10(1 + f / 700)
    imel = lambda m: 700 * (10 ** (m / 2595) - 1)
    puntos = imel(np.linspace(mel(fmin), mel(fmax), nmel + 2))
    bins = np.floor((nfft + 1) * puntos / sr).astype(int)
    B = np.zeros((nmel, nfft // 2 + 1))
    for m in range(1, nmel + 1):
        a, b, c = bins[m - 1], bins[m], bins[m + 1]
        for k in range(a, b):
            B[m - 1, k] = (k - a) / max(b - a, 1)
        for k in range(b, c):
            B[m - 1, k] = (c - k) / max(c - b, 1)
    return B


def mfcc(x, sr, n_mfcc=13, nfft=512, nmel=26):
    """MFCC = DCT( log( banco_mel · |FFT(trama)|² ) ), se conservan 13 coeficientes."""
    P = espectro_potencia(x, sr, nfft)
    E = np.log(P @ banco_mel(sr, nfft, nmel).T + 1e-10)
    return dct(E, type=2, axis=1, norm="ortho")[:, :n_mfcc]  # (tramas, 13)


def rms(x, sr):
    return np.sqrt((tramas(x, sr) ** 2).mean(axis=1))


def zcr(x, sr, win=0.025, hop=0.010):
    n, h = int(win * sr), int(hop * sr)
    num = 1 + (len(x) - n) // h
    idx = np.arange(n)[None, :] + h * np.arange(num)[:, None]
    s = np.sign(x[idx])
    return (np.abs(np.diff(s, axis=1)) > 0).mean(axis=1)


def centroide(x, sr, nfft=512):
    """Centroide espectral = Σ f·|X(f)| / Σ |X(f)| (en Hz)."""
    P = np.sqrt(espectro_potencia(x, sr, nfft))
    f = np.linspace(0, sr / 2, P.shape[1])
    return (P * f).sum(axis=1) / (P.sum(axis=1) + 1e-12)


def caracteristicas_audio(x, sr):
    m = mfcc(x, sr)
    fila = {f"mfcc_{i+1}": float(m[:, i].mean()) for i in range(13)}
    fila["rms"] = float(rms(x, sr).mean())
    fila["zcr"] = float(zcr(x, sr).mean())
    fila["centroide_hz"] = float(centroide(x, sr).mean())
    return fila


# =========================================================== TEXTO (tema 5.2)
STOPWORDS_ES = set("""
a al algo algunas algunos ante antes como con contra cual cuando de del desde donde durante e el ella ellas ellos
en entre era es esa esas ese eso esos esta estaba estado estas este esto estos fue fueron ha había han hasta hay la
las le les lo los me mi mis mucho muy más nada ni no nos o os otra otro para pero poco por porque que quien se ser
si sin sobre su sus también te tenía tiene todo tu tus un una uno unos y ya yo él lugar app parkapp
tuve hubo usé uso fui vez primera reservé rentamos cada casi ahí eso sí así tal cual dos
estadio jalisco akron telmex auditorio marzo partido concierto show final clásico tapatío chivas atlas tecos
mundial juego recomiendo excelente servicio opción buena mala experiencia mejoren espero deberían revisar
vuelvo volvería usar aunque además eran igual tal
""".split())  # nombres de recintos/eventos y frases de cierre genéricas: no describen el problema


def quitar_acentos(t):
    return "".join(c for c in unicodedata.normalize("NFD", t) if unicodedata.category(c) != "Mn")


SUFIJOS = ["amientos", "imientos", "aciones", "uciones", "amiento", "imiento", "mente", "acion", "ucion", "idades",
           "idad", "ando", "iendo", "ados", "idos", "adas", "idas", "ador", "edor", "ido", "ado", "ida", "ada",
           "osos", "osas", "oso", "osa", "ces", "es", "s", "ar", "er", "ir", "a", "o", "e"]


def stem_es(palabra):
    """Stemming ligero por reglas: quita el sufijo más largo de la lista si deja una raíz de 4+ letras."""
    for suf in SUFIJOS:
        if palabra.endswith(suf) and len(palabra) - len(suf) >= 4:
            return palabra[: -len(suf)]
    return palabra


def limpiar_texto(t, stem=True):
    """minúsculas → sin acentos → sin signos ni números → sin stopwords → stemming."""
    t = quitar_acentos(t.lower())
    t = re.sub(r"[^a-zñ\s]", " ", t)
    toks = [w for w in t.split() if w not in {quitar_acentos(s) for s in STOPWORDS_ES} and len(w) > 2]
    if stem:
        toks = [stem_es(w) for w in toks]
    return " ".join(toks)


# =========================================================== SERIES (tema 7)
def acf(x, nlags=40):
    x = np.asarray(x, float) - np.mean(x)
    d = (x ** 2).sum()
    return np.array([1.0] + [(x[:-k] * x[k:]).sum() / d for k in range(1, nlags + 1)])


def pacf(x, nlags=40):
    """PACF por la recursión de Durbin-Levinson a partir de la ACF."""
    r = acf(x, nlags)
    phi = np.zeros((nlags + 1, nlags + 1))
    out = [1.0]
    phi[1, 1] = r[1]
    out.append(r[1])
    for k in range(2, nlags + 1):
        num = r[k] - (phi[k - 1, 1:k] * r[1:k][::-1]).sum()
        den = 1 - (phi[k - 1, 1:k] * r[1:k]).sum()
        phi[k, k] = num / den
        phi[k, 1:k] = phi[k - 1, 1:k] - phi[k, k] * phi[k - 1, 1:k][::-1]
        out.append(phi[k, k])
    return np.array(out)


def descomponer(y, periodo=7):
    """Descomposición clásica aditiva: tendencia = media móvil centrada; estacional = promedio por posición."""
    y = np.asarray(y, float)
    k = periodo // 2
    tend = np.full_like(y, np.nan)
    for t in range(k, len(y) - k):
        tend[t] = y[t - k:t + k + 1].mean()
    det = y - tend
    est_p = np.array([np.nanmean(det[i::periodo]) for i in range(periodo)])
    est_p -= est_p.mean()
    est = np.resize(est_p, len(y))
    return tend, est, y - tend - est


def _mackinnon_p(tau):
    """p-valor aproximado de MacKinnon (1994) para ADF con constante (mismos coeficientes que statsmodels)."""
    if tau > 2.74:
        return 1.0
    if tau < -18.83:
        return 0.0
    if tau <= -1.61:
        c = [2.1659, 1.4412, 0.038269]
    else:
        c = [1.7339, 0.93202, -0.12745, -0.010368]
    return float(stats.norm.cdf(np.polyval(c[::-1], tau)))


def adf(y, max_lag=None):
    """
    Dickey-Fuller aumentada con constante:  Δy_t = α + β·y_{t-1} + Σ γ_i·Δy_{t-i} + ε_t
    H0: β = 0 (raíz unitaria, no estacionaria). Rezagos elegidos por AIC. Valores críticos MacKinnon (2010).
    """
    y = np.asarray(y, float)
    n = len(y)
    max_lag = max_lag if max_lag is not None else int(12 * (n / 100) ** 0.25)
    dy = np.diff(y)
    mejor = None
    for L in range(0, max_lag + 1):
        Y = dy[max_lag:]
        X = [np.ones_like(Y), y[max_lag:-1]]
        for i in range(1, L + 1):
            X.append(dy[max_lag - i:-i])
        X = np.column_stack(X)
        b, *_ = np.linalg.lstsq(X, Y, rcond=None)
        e = Y - X @ b
        s2 = e @ e / (len(Y) - X.shape[1])
        aic = len(Y) * np.log(e @ e / len(Y)) + 2 * X.shape[1]
        se = np.sqrt(s2 * np.linalg.inv(X.T @ X)[1, 1])
        if mejor is None or aic < mejor[0]:
            mejor = (aic, b[1] / se, L, len(Y))
    _, tau, L, T = mejor
    crit = {"1%": -3.43035 - 6.5393 / T - 16.786 / T ** 2 - 79.433 / T ** 3,
            "5%": -2.86154 - 2.8903 / T - 4.234 / T ** 2 - 40.040 / T ** 3,
            "10%": -2.56677 - 1.5384 / T - 2.809 / T ** 2}
    return {"estadistico": tau, "p_valor": _mackinnon_p(tau), "rezagos": L, "n_obs": T, "criticos": crit}


def ljung_box(resid, lags=14, gl_modelo=0):
    """Q = n(n+2) Σ_{k=1..h} r_k² / (n−k) ~ χ²(h − p − q)."""
    r = acf(resid, lags)[1:]
    n = len(resid)
    Q = n * (n + 2) * np.sum(r ** 2 / (n - np.arange(1, lags + 1)))
    gl = max(lags - gl_modelo, 1)
    return {"Q": float(Q), "gl": gl, "p_valor": float(1 - stats.chi2.cdf(Q, gl))}


class SARIMAX:
    """
    SARIMAX(p,d,q)(P,D,Q)_s con variables exógenas, estimado por suma condicional de cuadrados (CSS).
      φ(B)·Φ(B^s)·(1−B)^d·(1−B^s)^D·(y_t − x_t·β) = c + θ(B)·Θ(B^s)·ε_t
    Implementación propia (numpy/scipy) para no depender de statsmodels.
    """

    def __init__(self, orden=(1, 0, 0), estacional=(0, 0, 0, 0), exog=False):
        self.p, self.d, self.q = orden
        self.P, self.D, self.Q, self.s = estacional
        self.exog = exog

    # ---- polinomios
    def _poli(self, prm):
        i = 0
        c = prm[i]; i += 1
        phi = prm[i:i + self.p]; i += self.p
        Phi = prm[i:i + self.P]; i += self.P
        th = prm[i:i + self.q]; i += self.q
        Th = prm[i:i + self.Q]; i += self.Q
        beta = prm[i:]
        a = np.r_[1, -phi]
        A = np.zeros(self.P * self.s + 1); A[0] = 1
        for k in range(self.P):
            A[(k + 1) * self.s] = -Phi[k]
        m = np.r_[1, th]
        M = np.zeros(self.Q * self.s + 1); M[0] = 1
        for k in range(self.Q):
            M[(k + 1) * self.s] = Th[k]
        return c, np.convolve(a, A), np.convolve(m, M), beta

    def _dif(self, z):
        for _ in range(self.d):
            z = z[1:] - z[:-1]
        for _ in range(self.D):
            z = z[self.s:] - z[:-self.s]
        return z

    def _resid(self, prm, w, X):
        c, ar, ma, beta = self._poli(prm)
        u = w - (X @ beta if X is not None else 0)
        e = np.zeros_like(u)
        ini = max(len(ar), len(ma)) - 1
        for t in range(ini, len(u)):
            e[t] = u[t] - c + ar[1:] @ u[t - 1::-1][:len(ar) - 1] - ma[1:] @ e[t - 1::-1][:len(ma) - 1]
        return e[ini:]

    def ajustar(self, y, X=None):
        self.y = np.asarray(y, float)
        self.Xraw = None if X is None else np.asarray(X, float).reshape(len(y), -1)
        self.w = self._dif(self.y)
        self.Xw = None if X is None else np.column_stack([self._dif(self.Xraw[:, j]) for j in range(self.Xraw.shape[1])])
        k = 1 + self.p + self.P + self.q + self.Q + (0 if self.Xw is None else self.Xw.shape[1])
        x0 = np.zeros(k); x0[0] = self.w.mean()
        f = lambda prm: np.sum(self._resid(prm, self.w, self.Xw) ** 2)
        res = optimize.minimize(f, x0, method="L-BFGS-B", bounds=[(None, None)] + [(-0.99, 0.99)] * (k - 1 - (0 if self.Xw is None else self.Xw.shape[1])) + [(None, None)] * (0 if self.Xw is None else self.Xw.shape[1]))
        self.prm = res.x
        self.resid = self._resid(self.prm, self.w, self.Xw)
        n = len(self.resid)
        self.sigma2 = float(self.resid @ self.resid / n)
        self.loglik = -n / 2 * (np.log(2 * np.pi * self.sigma2) + 1)
        self.k = k + 1
        self.aic = -2 * self.loglik + 2 * self.k
        self.gl_arma = self.p + self.q + self.P + self.Q
        return self

    def pronosticar(self, h, Xfut=None, nivel=0.95):
        c, ar, ma, beta = self._poli(self.prm)
        u_hist = self.w - (self.Xw @ beta if self.Xw is not None else 0)
        e_hist = np.r_[np.zeros(len(u_hist) - len(self.resid)), self.resid]
        u = list(u_hist); e = list(e_hist)
        for _ in range(h):
            val = c - sum(ar[i] * u[-i] for i in range(1, len(ar))) + sum(ma[j] * e[-j] for j in range(1, len(ma)))
            u.append(val); e.append(0.0)
        uf = np.array(u[len(u_hist):])
        # regresa a la escala original: añade x·β y deshace las diferencias
        if self.Xraw is not None:
            Xall = np.vstack([self.Xraw, np.asarray(Xfut, float).reshape(h, -1)])
            wf = uf + (np.column_stack([self._dif(Xall[:, j]) for j in range(Xall.shape[1])])[-h:] @ beta)
        else:
            wf = uf
        serie = list(self.y)
        # niveles de diferenciación: reconstrucción iterativa
        hist = [np.asarray(self.y, float)]
        z = hist[0]
        for _ in range(self.d):
            z = z[1:] - z[:-1]; hist.append(z)
        for _ in range(self.D):
            z = z[self.s:] - z[:-self.s]; hist.append(z)
        lags = [1] * self.d + [self.s] * self.D
        f = wf
        for nivel_i in range(len(lags) - 1, -1, -1):
            base = list(hist[nivel_i]); L = lags[nivel_i]; out = []
            for v in f:
                base.append(v + base[-L]); out.append(base[-1])
            f = np.array(out)
        # varianza con pesos ψ del modelo completo
        arfull = ar.copy()
        for _ in range(self.d):
            arfull = np.convolve(arfull, [1, -1])
        for _ in range(self.D):
            sd = np.zeros(self.s + 1); sd[0] = 1; sd[-1] = -1
            arfull = np.convolve(arfull, sd)
        psi = np.zeros(h); psi[0] = 1
        for j in range(1, h):
            psi[j] = (ma[j] if j < len(ma) else 0) - sum(arfull[i] * psi[j - i] for i in range(1, min(j, len(arfull) - 1) + 1))
        se = np.sqrt(self.sigma2 * np.cumsum(psi ** 2))
        z = stats.norm.ppf(0.5 + nivel / 2)
        return f, f - z * se, f + z * se

    def nombre(self):
        b = f"ARIMA({self.p},{self.d},{self.q})"
        if self.P or self.D or self.Q:
            b = f"SARIMA({self.p},{self.d},{self.q})({self.P},{self.D},{self.Q})_{self.s}"
        return b + (" + evento (X)" if self.exog else "")
