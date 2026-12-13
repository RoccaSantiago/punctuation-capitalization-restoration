# Matrices de confusion del poster: los tres sistemas finales (Random Forest, RNN unidireccional y
# RNN bidireccional) en control, una matriz por tarea. Cada fila suma 100%: de las palabras de esa
# clase, que porcentaje se predijo como cada clase.
#
# Lee las matrices que guardan configuraciones/evaluar.py (metricas_control.json de cada RNN) y
# clasico/tp2_clasico.py (resultado_clasico.json).
#
# Uso (desde la raiz del repo):
#   python graficos/matrices_confusion.py
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import numpy as np

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configuraciones"))
from config import CARPETA_FINAL, CARPETA_CLASICO, CARPETA_GRAFICOS

TAREAS = [("ini", "Puntuación inicial", ["nada", "¿"]), ("fin", "Puntuación final", ["nada", ",", ".", "?"]),
          ("cap", "Capitalización", ["0", "1", "2", "3"])]
AZULES = LinearSegmentedColormap.from_list("azules", ["#eef3fb", "#2a78d6", "#0f3a6e"])


def metricas_rnn(direccion):
    with open(os.path.join(CARPETA_FINAL, direccion, "metricas_control.json"), encoding = "utf-8") as f:
        return json.load(f)


def metricas_clasico():
    with open(os.path.join(CARPETA_CLASICO, "resultado_clasico.json"), encoding = "utf-8") as f:
        control = json.load(f)["control"]
    for modelo in control:
        if modelo["modelo"] == "Embeddings - Classifier Chain":
            # "sin_calibrar" es el nombre que tenia en la corrida de la fase formal
            return modelo.get("metricas", modelo.get("sin_calibrar"))


def dibujar_matriz(ax, cuentas, clases, titulo):
    m = np.array(cuentas, dtype = float)
    porcentaje = 100 * m / m.sum(axis = 1, keepdims = True)
    ax.imshow(porcentaje, cmap = AZULES, vmin = 0, vmax = 100)
    for i in range(len(clases)):
        for j in range(len(clases)):
            if porcentaje[i, j] > 55:
                color = "white"
            else:
                color = "#1a2230"
            ax.text(j, i, f"{porcentaje[i, j]:.0f}%", ha = "center", va = "center", fontsize = 11,
                    color = color, fontweight = "bold" if i == j else "normal")
    ax.set_xticks(range(len(clases)))
    ax.set_yticks(range(len(clases)))
    ax.set_xticklabels(clases, fontsize = 11)
    ax.set_yticklabels(clases, fontsize = 11)
    ax.set_title(titulo, fontsize = 12)
    ax.tick_params(length = 0)
    for lado in ax.spines.values():
        lado.set_visible(False)


sistemas = [("Random Forest", metricas_clasico()), ("RNN unidireccional", metricas_rnn("uni")), ("RNN bidireccional", metricas_rnn("bi"))]

fig, ejes = plt.subplots(3, 3, figsize = (12, 12), gridspec_kw = {"width_ratios": [2, 4, 4]})
for fila, (nombre, m) in enumerate(sistemas):
    for col, (tarea, titulo, clases) in enumerate(TAREAS):
        f1 = f"{m['f1_' + tarea]:.3f}".replace(".", ",")
        dibujar_matriz(ejes[fila][col], m["confusion_" + tarea], clases, f"{nombre}\n{titulo} · F1 {f1}")
fig.supxlabel("predicha", fontsize = 12)
fig.supylabel("real", fontsize = 12)
fig.tight_layout()

os.makedirs(CARPETA_GRAFICOS, exist_ok = True)
fig.savefig(os.path.join(CARPETA_GRAFICOS, "matrices_confusion.pdf"))
fig.savefig(os.path.join(CARPETA_GRAFICOS, "matrices_confusion.png"), dpi = 200)
print("->", os.path.join(CARPETA_GRAFICOS, "matrices_confusion.pdf"))
