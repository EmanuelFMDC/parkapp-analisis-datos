"""
Convierte un script en formato 'percent' (# %% / # %% [markdown]) a un .ipynb,
ejecutando cada celda y guardando sus salidas (texto, tablas y figuras).
Sirve para entregar el notebook ya ejecutado sin necesitar jupyter instalado.
Uso: python ejecutar_notebook.py notebooks/ParkApp_3P_analisis.py notebooks/ParkApp_3P_analisis.ipynb
"""
import base64, contextlib, io, json, os, sys, traceback

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def leer_celdas(ruta):
    celdas, tipo, buf = [], None, []
    for linea in open(ruta, encoding="utf-8").read().splitlines():
        if linea.startswith("# %%"):
            if tipo is not None:
                celdas.append((tipo, buf))
            tipo, buf = ("markdown" if "[markdown]" in linea else "code"), []
            continue
        buf.append(linea)
    celdas.append((tipo, buf))
    out = []
    for t, b in celdas:
        while b and not b[-1].strip():
            b.pop()
        while b and not b[0].strip():
            b.pop(0)
        if t == "markdown":
            b = [l[2:] if l.startswith("# ") else l.lstrip("#") for l in b]
        out.append((t, b))
    return out


def main(src, dst):
    os.chdir(os.path.dirname(os.path.abspath(src)))
    ns, cells, n = {"__name__": "__main__"}, [], 0
    salidas = []

    def display(obj):
        datos = {"text/plain": str(obj)}
        if hasattr(obj, "to_html"):
            datos["text/html"] = obj.to_html()
        salidas.append({"output_type": "display_data", "data": datos, "metadata": {}})
    ns["display"] = display

    for tipo, lineas in leer_celdas(src):
        fuente = [l + "\n" for l in lineas]
        if fuente:
            fuente[-1] = fuente[-1].rstrip("\n")
        if tipo == "markdown":
            cells.append({"cell_type": "markdown", "metadata": {}, "source": fuente})
            continue
        n += 1
        salidas.clear()
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(compile("\n".join(lineas), f"<celda {n}>", "exec"), ns)
        except Exception:
            print(f"ERROR en celda {n}", file=sys.stderr)
            traceback.print_exc()
            sys.exit(1)
        outs = []
        if buf.getvalue():
            outs.append({"output_type": "stream", "name": "stdout", "text": buf.getvalue()})
        outs.extend(json.loads(json.dumps(salidas)))
        for num in plt.get_fignums():
            fig = plt.figure(num)
            b = io.BytesIO()
            fig.savefig(b, format="png", bbox_inches="tight", dpi=100)
            outs.append({"output_type": "display_data", "metadata": {},
                         "data": {"image/png": base64.b64encode(b.getvalue()).decode(), "text/plain": "<Figure>"}})
        plt.close("all")
        cells.append({"cell_type": "code", "execution_count": n, "metadata": {}, "outputs": outs, "source": fuente})
        print(f"celda {n} OK", file=sys.stderr)

    nb = {"cells": cells, "metadata": {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
                                       "language_info": {"name": "python", "version": sys.version.split()[0]}},
          "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, open(dst, "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    main(os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2]))
