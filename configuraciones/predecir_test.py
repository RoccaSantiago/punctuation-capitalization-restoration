# Predicciones del TP con la RNN bidireccional final sobre el CSV de test que dan los docentes
# (instancia_id, token_id, token y las columnas a predecir vacias).
#
# Escribe el mismo CSV con punt_inicial, punt_final y capitalización completas. Como en evaluar.py:
# el ¿ va en el primer token de la palabra, , . ? en el ultimo, y la capitalizacion de la palabra
# en todos sus tokens. Una palabra empieza en cada token que no arranca con "##".
#
# Uso:
#   python predecir_test.py datos_test.csv predicciones_test.csv
import csv
import os
import sys

import torch

from config import CARPETA_FINAL
from evaluar import cargar_modelo, PUNT_INICIAL, PUNT_FINAL


def leer_instancias(path):
    """Las instancias en el orden del archivo, cada una con sus filas (token_id, token)."""
    instancias = []
    actual = None
    with open(path, encoding = "utf-8-sig", newline = "") as f:
        for fila in csv.DictReader(f):
            if actual is None or fila["instancia_id"] != actual["id"]:
                actual = {"id": fila["instancia_id"], "token_ids": [], "tokens": []}
                instancias.append(actual)
            actual["token_ids"].append(int(fila["token_id"]))
            actual["tokens"].append(fila["token"])
    return instancias


def predecir(modelo, instancias, dispositivo, tam_batch = 256):
    for inicio in range(0, len(instancias), tam_batch):
        grupo = instancias[inicio:inicio + tam_batch]
        largos = torch.tensor([len(i["token_ids"]) for i in grupo])
        token_ids = torch.zeros(len(grupo), int(largos.max()), dtype = torch.long)
        for b, instancia in enumerate(grupo):
            token_ids[b, :len(instancia["token_ids"])] = torch.tensor(instancia["token_ids"])

        with torch.no_grad():
            z_ini, z_fin, z_cap = modelo(token_ids.to(dispositivo), largos)
        ini = (z_ini > 0).long().cpu().numpy() # sigmoide > 0.5
        fin = z_fin.argmax(-1).cpu().numpy()
        cap = z_cap.argmax(-1).cpu().numpy()

        for b, instancia in enumerate(grupo):
            n = len(instancia["tokens"])
            instancia["ini"] = ini[b, :n]
            instancia["fin"] = fin[b, :n]
            instancia["cap"] = cap[b, :n]


def escribir(instancias, path):
    with open(path, "w", encoding = "utf-8", newline = "") as f:
        w = csv.writer(f) # la coma queda entre comillas sola
        w.writerow(["instancia_id", "token_id", "token", "punt_inicial", "punt_final", "capitalización"])
        for instancia in instancias:
            tokens = instancia["tokens"]
            n = len(tokens)
            cap_palabra = 0
            for t in range(n):
                es_primero = not tokens[t].startswith("##")
                es_ultimo = t == n - 1 or not tokens[t + 1].startswith("##")
                if es_primero:
                    cap_palabra = instancia["cap"][t] # la capitalizacion de la palabra sale de su primer token
                ini_t = PUNT_INICIAL[instancia["ini"][t]] if es_primero else ""
                fin_t = PUNT_FINAL[instancia["fin"][t]] if es_ultimo else ""
                w.writerow([instancia["id"], instancia["token_ids"][t], tokens[t], ini_t, fin_t, cap_palabra])


def main():
    entrada = sys.argv[1]
    salida = sys.argv[2]
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"

    instancias = leer_instancias(entrada)
    print(f"{len(instancias)} instancias, {sum(len(i['tokens']) for i in instancias)} tokens", flush = True)

    modelo = cargar_modelo(os.path.join(CARPETA_FINAL, "bi"), dispositivo)
    predecir(modelo, instancias, dispositivo)
    escribir(instancias, salida)
    print("predicciones ->", salida, flush = True)


if __name__ == "__main__":
    main()
