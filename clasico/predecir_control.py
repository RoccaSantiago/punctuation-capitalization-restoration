# Predicciones del modelo clasico final (Random Forest, embeddings + Classifier Chain) en control,
# con el modelo que guardo tp2_clasico.py. Escribe el CSV con el formato del TP e informa el F1.
#
# Las palabras y los atributos se arman igual que en tp2_clasico.py: los tokens que empiezan con ##
# siguen la palabra anterior, y cada palabra es el promedio de los embeddings de sus tokens, junto
# con el de la palabra anterior y el de la siguiente.
#
# Uso:
#   python clasico/predecir_control.py S:/formal/datos_csv/control.csv S:/formal/clasico S:/corridas_bert/pesos_BERT_rioplatense.pt
import csv
import sys

import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from transformers import AutoTokenizer

ruta_control, carpeta, ruta_embeddings = sys.argv[1], sys.argv[2], sys.argv[3]

matriz_embeddings = torch.load(ruta_embeddings).float().numpy()
modelo = joblib.load(carpeta + "/busqueda_rf_classifier_chain/mejor_modelo_classifier_chain.joblib")
tokenizer = AutoTokenizer.from_pretrained("bert-base-multilingual-cased")

datos = pd.read_csv(ruta_control)
# los tokens que pandas lee como vacios (por ejemplo "nan") se recuperan del token_id
faltantes = datos["token"].isna()
datos.loc[faltantes, "token"] = datos.loc[faltantes, "token_id"].astype(int).map(tokenizer.convert_ids_to_tokens)
datos["punt_inicial"] = datos["punt_inicial"].fillna("")
datos["punt_final"] = datos["punt_final"].fillna("")

MAPA_FINAL = {"": 0, ",": 1, ".": 2, "?": 3}
PUNT_INICIAL = ["", "¿"]
PUNT_FINAL = ["", ",", ".", "?"]
INSTANCIAS_POR_TANDA = 2000 # se predice de a tandas: de a una instancia es muy lento


def palabras_de(tokens):
    """Las palabras de una instancia, como (primer token, ultimo token + 1)."""
    palabras = []
    inicio = 0
    while inicio < len(tokens):
        fin = inicio + 1
        while fin < len(tokens) and tokens[fin].startswith("##"):
            fin += 1
        palabras.append((inicio, fin))
        inicio = fin
    return palabras


def ventanas(ids, palabras):
    """Cada palabra: [anterior, actual, siguiente], con ceros en los bordes."""
    embeddings = [matriz_embeddings[ids[a:b]].mean(axis = 0) for a, b in palabras]
    cero = np.zeros(768, dtype = np.float32)
    X = []
    for i in range(len(embeddings)):
        anterior = embeddings[i - 1] if i > 0 else cero
        siguiente = embeddings[i + 1] if i < len(embeddings) - 1 else cero
        X.append(np.concatenate([anterior, embeddings[i], siguiente]))
    return X


reales = {"ini": [], "fin": [], "cap": []}
predichas = {"ini": [], "fin": [], "cap": []}
salida = open(carpeta + "/predicciones_control.csv", "w", encoding = "utf-8", newline = "")
w = csv.writer(salida)
w.writerow(["instancia_id", "token_id", "token", "punt_inicial", "punt_final", "capitalización"])

instancias = list(datos.groupby("instancia_id", sort = False))
for desde in range(0, len(instancias), INSTANCIAS_POR_TANDA):
    tanda = []
    X = []
    for instancia_id, instancia in instancias[desde:desde + INSTANCIAS_POR_TANDA]:
        tokens = instancia["token"].astype(str).tolist()
        ids = instancia["token_id"].astype(int).tolist()
        palabras = palabras_de(tokens)
        X += ventanas(ids, palabras)
        tanda.append((instancia_id, instancia, tokens, ids, palabras))

    pred = modelo.predict(np.array(X, dtype = np.float32)).astype(int)
    # el Classifier Chain esta ordenado final -> inicial -> capitalizacion
    pred_fin, pred_ini, pred_cap = pred[:, 0], pred[:, 1], pred[:, 2]

    k = 0 # la palabra que toca, contando desde el principio de la tanda
    for instancia_id, instancia, tokens, ids, palabras in tanda:
        for a, b in palabras:
            reales["ini"].append(1 if instancia["punt_inicial"].iloc[a] == "¿" else 0)
            reales["fin"].append(MAPA_FINAL[instancia["punt_final"].iloc[b - 1]])
            reales["cap"].append(int(instancia["capitalización"].iloc[a]))
            predichas["ini"].append(pred_ini[k])
            predichas["fin"].append(pred_fin[k])
            predichas["cap"].append(pred_cap[k])
            # en el CSV, como en las etiquetas: ¿ en el primer token, , . ? en el ultimo, cap en todos
            for t in range(a, b):
                ini = PUNT_INICIAL[pred_ini[k]] if t == a else ""
                fin = PUNT_FINAL[pred_fin[k]] if t == b - 1 else ""
                w.writerow([instancia_id, ids[t], tokens[t], ini, fin, pred_cap[k]])
            k += 1
    print(f"  {min(desde + INSTANCIAS_POR_TANDA, len(instancias))}/{len(instancias)} instancias", flush = True)

salida.close()
f1 = {}
for tarea, n in [("ini", 2), ("fin", 4), ("cap", 4)]:
    f1[tarea] = f1_score(reales[tarea], predichas[tarea], average = "macro", labels = list(range(n)), zero_division = 0)
print(f"clasico control F1 prom {np.mean(list(f1.values())):.4f}  ¿ {f1['ini']:.4f}  , . ? {f1['fin']:.4f}  cap {f1['cap']:.4f}")
print("predicciones ->", carpeta + "/predicciones_control.csv")
