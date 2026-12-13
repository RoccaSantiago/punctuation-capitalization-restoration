# Pasa las particiones de la fase formal (instancias en .jsonl.gz) al CSV del TP, que es lo que
# lee el modelo clasico: instancia_id, token_id, token, punt_inicial, punt_final, capitalización.
#
#   python exportar_csv.py S:/formal/datos S:/formal/datos_csv train val control
import gzip
import json
import os
import sys

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import BertTokenizerFast

from corpus.segmentar import exportar_csv


def instancias(path):
    for linea in gzip.open(path, "rt", encoding="utf-8"):
        yield json.loads(linea)


def main():
    entrada, salida, splits = sys.argv[1], sys.argv[2], sys.argv[3:]
    os.makedirs(salida, exist_ok=True)
    tok = BertTokenizerFast.from_pretrained("bert-base-multilingual-cased")
    for split in splits:
        destino = os.path.join(salida, split + ".csv")
        n = exportar_csv(instancias(os.path.join(entrada, split + ".jsonl.gz")), destino + ".tmp.csv", tok)
        os.replace(destino + ".tmp.csv", destino)
        print(split, n, "instancias ->", destino, flush=True)


if __name__ == "__main__":
    main()
