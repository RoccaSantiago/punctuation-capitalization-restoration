# Reparte train en bloques al azar, de a documentos enteros, para el entrenamiento final.
# Train completo son ~2.150 M de tokens y no entra en la RAM: configuraciones/formal_final.py lo recorre de a un bloque.
# En el archivo los documentos pueden venir agrupados por fuente; repartiendolos al azar cada
# bloque queda con la misma mezcla de fuentes que el total, y entrenar bloque por bloque es
# como entrenar con todo train mezclado.
#
# No hace falta leer el json: cada linea es un documento y se copia tal cual a un bloque.
#
# Uso (86 bloques de ~25 M de tokens):
#   python -m corpus.bloques --entrada S:/Corpus_completo/train.jsonl.gz --salida S:/Corpus_bloques --bloques 86
import argparse
import gzip
import json
import os
import random


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--entrada", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--bloques", type=int, required=True)
    ap.add_argument("--semilla", type=int, default=0)
    args = ap.parse_args()

    os.makedirs(args.salida, exist_ok=True)
    rng = random.Random(args.semilla)

    # se escribe a .tmp y se renombra al final, asi un bloque cortado no cuenta como hecho
    nombres = [os.path.join(args.salida, f"bloque_{i:03d}.jsonl.gz") for i in range(args.bloques)]
    salidas = [gzip.open(n + ".tmp", "wt", encoding="utf-8", compresslevel=1) for n in nombres]
    documentos = [0] * args.bloques
    caracteres = [0] * args.bloques

    for i, linea in enumerate(gzip.open(args.entrada, "rt", encoding="utf-8")):
        b = rng.randrange(args.bloques)
        salidas[b].write(linea)
        documentos[b] += 1
        caracteres[b] += len(linea)
        if i % 200000 == 0 and i > 0:
            print(f"  {i} documentos", flush=True)

    for f in salidas:
        f.close()
    for n in nombres:
        os.replace(n + ".tmp", n)

    with open(os.path.join(args.salida, "listo.json"), "w") as f:
        json.dump({"entrada": args.entrada, "bloques": args.bloques, "semilla": args.semilla,
                   "documentos": documentos, "caracteres": caracteres}, f, indent=2)
    print(sum(documentos), "documentos en", args.bloques, "bloques ->", args.salida, flush=True)


if __name__ == "__main__":
    main()
