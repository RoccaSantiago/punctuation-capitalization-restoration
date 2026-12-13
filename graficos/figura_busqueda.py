# Figura 1 del poster: F1 promedio en val de las 30 corridas de la busqueda, segun el tipo de celda
# y el tamanio de la capa. Lee los resultado.json que deja configuraciones/grid.py.
#
# Uso (desde la raiz del repo):
#   python graficos/figura_busqueda.py
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "configuraciones"))
from config import CARPETA_BUSQUEDA, CARPETA_GRAFICOS

COLOR = {"LSTM": "#2a78d6", "GRU": "#eb6834", "RNN": "#1fae7a"}
TAMANIOS = [64, 128, 256, 512, 1024]


def f1_promedio(direccion, celda, tamanio, desfasaje):
    nombre = f"{direccion}_TRI_{celda}{tamanio}_d{desfasaje}_do0.2_ORACION"
    with open(os.path.join(CARPETA_BUSQUEDA, nombre, "resultado.json")) as f:
        return json.load(f)["metricas_val"]["f1_promedio"]


fig, ejes = plt.subplots(1, 2, figsize = (13, 5.2), sharey = True)
paneles = [("uni", 4, "Unidireccional (desfasaje 4)", "upper right"), ("bi", 0, "Bidireccional", "lower left")]
for ax, (direccion, desfasaje, titulo, lugar_leyenda) in zip(ejes, paneles):
    for celda in ["LSTM", "GRU", "RNN"]:
        y = [f1_promedio(direccion, celda, t, desfasaje) for t in TAMANIOS]
        ax.plot(range(len(TAMANIOS)), y, color = COLOR[celda], marker = "o", linewidth = 2.5, markersize = 8, label = celda)
        # el valor arriba de cada punto
        for i, v in enumerate(y):
            ax.annotate(f"{v:.3f}", (i, v), textcoords = "offset points", xytext = (0, 8), ha = "center", fontsize = 10)
    ax.set_title(titulo, fontsize = 14)
    ax.set_xticks(range(len(TAMANIOS)))
    ax.set_xticklabels(TAMANIOS, fontsize = 12)
    ax.set_xlabel("unidades de la capa", fontsize = 12)
    ax.legend(loc = lugar_leyenda, fontsize = 12)
    ax.grid(True, color = "#e6e6e6", linewidth = 0.8)
    ax.set_axisbelow(True)
    for lado in ["top", "right"]:
        ax.spines[lado].set_visible(False)
ejes[0].set_ylabel("F1 promedio (val)", fontsize = 12)
ejes[0].tick_params(axis = "y", labelsize = 12)
fig.tight_layout()

os.makedirs(CARPETA_GRAFICOS, exist_ok = True)
fig.savefig(os.path.join(CARPETA_GRAFICOS, "figura_busqueda.pdf"))
fig.savefig(os.path.join(CARPETA_GRAFICOS, "figura_busqueda.png"), dpi = 200)
print("->", os.path.join(CARPETA_GRAFICOS, "figura_busqueda.pdf"))
