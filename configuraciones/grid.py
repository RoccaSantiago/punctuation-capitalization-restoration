# Busqueda de hiperparametros: entrena todas las combinaciones de GRID (config.py) con el train
# de busqueda (50.000 instancias) y las evalua en val.
#
# Uso (se puede repartir en tres procesos a la vez, uno por tipo de celda):
#   python grid.py --capa LSTM
#   python grid.py --capa GRU
#   python grid.py --capa RNN
import argparse
import itertools
import json
import os
import torch

from config import FIJOS, GRID, PARTICIONES, EMBEDDINGS, CARPETA_BUSQUEDA
from entrenar import entrenar


def combinaciones(grid):
    todas = []
    for g in grid:
        nombres = list(g)
        for valores in itertools.product(*[g[n] for n in nombres]):
            config = dict(FIJOS)
            for nombre, valor in zip(nombres, valores):
                config[nombre] = valor
            todas.append(config)
    return todas


def nombre_corrida(config):
    if config["bidireccional"]:
        direccion = "bi"
    else:
        direccion = "uni"
    capas = "-".join(tipo + str(size) for tipo, size in config["capas"])
    return f"{direccion}_TRI_{capas}_d{config['desfasaje']}_do{config['dropout']}_ORACION"


def resumen(carpeta_corridas):
    """Imprime todas las corridas terminadas, ordenadas por F1 promedio en val."""
    filas = []
    for nombre in os.listdir(carpeta_corridas):
        path = os.path.join(carpeta_corridas, nombre, "resultado.json")
        if os.path.exists(path):
            with open(path) as f:
                r = json.load(f)
            filas.append((r["metricas_val"], len(r["historia"]), nombre))
    filas.sort(key = lambda fila: fila[0]["f1_promedio"], reverse = True)

    print()
    print("F1 prom   F1 ¿    F1 ,.?   F1 cap   corrida")
    for m, epocas, nombre in filas:
        print(f'{m["f1_promedio"]:.3f}     {m["f1_ini"]:.3f}   {m["f1_fin"]:.3f}    {m["f1_cap"]:.3f}    {nombre}  ({epocas} epocas)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--capa", help="correr solo las que tienen ese tipo de capa (LSTM, GRU, RNN)")
    args = ap.parse_args()

    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    pesos_bert = torch.load(EMBEDDINGS)

    todas = combinaciones(GRID)
    if args.capa is not None:
        todas = [c for c in todas if c["capas"][0][0] == args.capa]
    print(len(todas), "combinaciones")

    for i, config in enumerate(todas):
        nombre = nombre_corrida(config)
        carpeta = os.path.join(CARPETA_BUSQUEDA, nombre)
        if os.path.exists(os.path.join(carpeta, "resultado.json")):
            print(f"[{i + 1}/{len(todas)}] {nombre}: ya estaba, la salteo")
            continue
        print(f"[{i + 1}/{len(todas)}] {nombre}")
        entrenar(config, PARTICIONES["train"], PARTICIONES["val"], pesos_bert, carpeta, dispositivo)
        torch.cuda.empty_cache()  # libera la memoria de la GPU antes del siguiente modelo

    resumen(CARPETA_BUSQUEDA)


if __name__ == "__main__":
    main()
