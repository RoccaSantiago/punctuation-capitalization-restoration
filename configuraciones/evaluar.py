# Evalua las dos RNN finales en control (o en cualquier particion) y escribe el CSV de predicciones
# con el formato del TP: instancia_id, token_id, token, punt_inicial, punt_final, capitalización.
#
# Se decide con argmax (para el ¿, sigmoide > 0,5). En el CSV, como en las etiquetas: el ¿ va en el
# primer token de la palabra, , . ? en el ultimo, y la capitalizacion de la palabra en todos sus tokens.
#
# Uso:
#   python evaluar.py                      (control, las dos RNN)
#   python evaluar.py S:/formal/datos/val.jsonl.gz
import csv
import json
import os
import sys

import torch
from transformers import BertTokenizerFast

from config import PARTICIONES, EMBEDDINGS, CARPETA_FINAL
from cargar_instancias import cargar_instancias, armar_batch, batches
from metricas import agregar, matrices_vacias, resumir
from RNN import RNN

PUNT_INICIAL = ["", "¿"]
PUNT_FINAL = ["", ",", ".", "?"]


def cargar_modelo(carpeta, dispositivo):
    with open(os.path.join(carpeta, "resultado.json")) as f:
        config = json.load(f)["config"]
    modelo = RNN(torch.load(EMBEDDINGS), config["capas"], desfasaje = config["desfasaje"],
                 dropout = config["dropout"], bidireccional = config["bidireccional"]).to(dispositivo)
    modelo.load_state_dict(torch.load(os.path.join(carpeta, "mejor.pt"), map_location = dispositivo), strict = False)
    modelo.eval()
    return modelo


def evaluar_y_escribir(modelo, todo, path_csv, tokenizador, dispositivo):
    confusion = matrices_vacias()
    f = open(path_csv, "w", encoding = "utf-8", newline = "")
    w = csv.writer(f)
    w.writerow(["instancia_id", "token_id", "token", "punt_inicial", "punt_final", "capitalización"])
    instancia_id = 1

    for b in batches(todo, 512, dispositivo): # sin rng: en el orden del archivo
        with torch.no_grad():
            z_ini, z_fin, z_cap = modelo(b["token_ids"], b["largos"])
        ini = (z_ini > 0).long() # sigmoide > 0.5
        fin = z_fin.argmax(-1)
        cap = z_cap.argmax(-1)

        primeros = b["mascara"] & b["es_primero"]
        ultimos = b["mascara"] & b["es_ultimo"]
        agregar(confusion["ini"], b["y_ini"][primeros], ini[primeros])
        agregar(confusion["fin"], b["y_fin"][ultimos], fin[ultimos])
        agregar(confusion["cap"], b["y_cap"][primeros], cap[primeros])

        # el CSV, instancia por instancia
        token_ids = b["token_ids"].cpu().numpy()
        ini, fin, cap = ini.cpu().numpy(), fin.cpu().numpy(), cap.cpu().numpy()
        primeros, ultimos = primeros.cpu().numpy(), ultimos.cpu().numpy()
        for i in range(len(b["largos"])):
            n = int(b["largos"][i])
            tokens = tokenizador.convert_ids_to_tokens(token_ids[i, :n].tolist())
            cap_palabra = 0
            for t in range(n):
                if primeros[i, t]:
                    cap_palabra = cap[i, t] # la capitalizacion de la palabra sale de su primer token
                ini_t = PUNT_INICIAL[ini[i, t]] if primeros[i, t] else ""
                fin_t = PUNT_FINAL[fin[i, t]] if ultimos[i, t] else ""
                w.writerow([instancia_id, token_ids[i, t], tokens[t], ini_t, fin_t, cap_palabra])
            instancia_id += 1
    f.close()
    return resumir(confusion)


def main():
    path = PARTICIONES["control"]
    if len(sys.argv) > 1:
        path = sys.argv[1]
    nombre = os.path.basename(path).replace(".jsonl.gz", "")
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    tokenizador = BertTokenizerFast.from_pretrained("bert-base-multilingual-cased")
    todo = armar_batch(cargar_instancias(path), dispositivo)

    for direccion in ["uni", "bi"]:
        carpeta = os.path.join(CARPETA_FINAL, direccion)
        modelo = cargar_modelo(carpeta, dispositivo)
        path_csv = os.path.join(carpeta, f"predicciones_{nombre}.csv")
        m = evaluar_y_escribir(modelo, todo, path_csv, tokenizador, dispositivo)
        with open(os.path.join(carpeta, f"metricas_{nombre}.json"), "w", encoding = "utf-8") as f:
            json.dump(m, f, indent = 2, ensure_ascii = False)
        print(f"{direccion} {nombre}: F1 prom {m['f1_promedio']:.3f}  ¿ {m['f1_ini']:.3f}  , . ? {m['f1_fin']:.3f}  cap {m['f1_cap']:.3f}", flush = True)
        print("  predicciones ->", path_csv, flush = True)


if __name__ == "__main__":
    main()
