# Arma las particiones de la fase formal: una cantidad fija de instancias ya cortadas, elegidas al
# azar de un split del dataset. Las instancias quedan cortadas de una vez, una oracion por
# instancia: todas las epocas ven las mismas.
#
#   - Estratificado por tipo de fuente: cada tipo de texto aporta la misma fraccion de instancias
#     que la fraccion de tokens que tiene en el split.
#   - Etiquetas corregidas: los puntos seguidos de minuscula pasan a coma (ver corpus/corregir.py).
#
# Cada linea del archivo es una instancia, con las mismas listas que un documento (token_ids,
# palabra, y_ini, y_fin, y_cap) y la metadata del documento del que sale (fuente, tipo, etc.).
#
# Uso (train y val para la busqueda; calibracion y control aparte, en otro proceso):
#   python -m corpus.desarrollo --datos S:/Corpus_completo --salida S:/formal/datos --splits train:50000,val:25000
#   python -m corpus.desarrollo --datos S:/Corpus_completo --salida S:/formal/datos --splits calibracion:50000,control:50000 --manifiesto manifiesto_cal_control.json
import argparse
import gzip
import json
import os
import random
import re

from corpus.corregir import corrector
from corpus.segmentar import instancias_de_doc

# en el json cada token ocupa unos 20 caracteres (el id, la palabra y las tres etiquetas), y una
# instancia tiene ~28 tokens
CARACTERES_POR_INSTANCIA = 20 * 28
# para estimar cuantas instancias tiene un tipo de texto a partir de sus tokens. Es una estimacion
# gruesa: si salen menos instancias de las pedidas se vuelve a recorrer con un p mas grande
TOKENS_POR_INSTANCIA = 68

# una oracion por instancia
SEGMENTACION = "oracion"

# para saber el tipo de un documento sin leer todo el json (es lento y la mayoria se descarta)
TIPO = re.compile(r'"tipo": "([^"]*)"')


def cuotas_estratificadas(datos, split):
    """Cada tipo de texto con la fraccion de tokens que tiene en el split (lo que dice el manifiesto
    del dataset). Devuelve tipo -> (fraccion, tokens)."""
    with open(os.path.join(datos, "manifiesto.json"), encoding="utf-8") as f:
        conteos = json.load(f)["conteos"][split]
    total = sum(stats["tokens"] for stats in conteos.values())
    return {tipo: (stats["tokens"] / total, stats["tokens"]) for tipo, stats in conteos.items()}


def recorrer(datos, split, p, rng, corregir):
    """Una pasada por el split: cada instancia queda con la probabilidad p de su tipo de texto
    (los tipos que no estan en p se saltean).

    Cortar todos los documentos es lento (son millones), asi que primero se decide al azar si
    un documento se lee (q, mas alto cuanto mas largo es) y despues cada instancia del documento
    se queda con probabilidad p / q. Asi cada instancia queda con probabilidad p, sea cual sea
    su documento."""
    rng_corte = random.Random(rng.random()) # el corte con su propio generador
    elegidas = []
    for i, linea in enumerate(gzip.open(os.path.join(datos, split + ".jsonl.gz"), "rt", encoding="utf-8")):
        if i % 500000 == 0 and i > 0:
            print(f"  {split}: {i} documentos, {len(elegidas)} instancias", flush=True)
        encontrado = TIPO.search(linea)
        tipo = encontrado.group(1) if encontrado is not None else None
        if tipo not in p:
            continue
        p_doc = p[tipo]
        instancias_del_doc = len(linea) / CARACTERES_POR_INSTANCIA
        q = min(1.0, max(p_doc, 3 * p_doc * instancias_del_doc)) # q >= p, asi p / q <= 1
        if rng.random() >= q:
            continue
        doc = corregir(json.loads(linea))
        for inst in instancias_de_doc(doc, SEGMENTACION, rng_corte):
            if rng.random() < p_doc / q:
                elegidas.append(inst)
    return elegidas


def elegir(datos, split, cantidad, rng, cuotas, corregir):
    """Elige `cantidad` instancias al azar del split: cada tipo de texto aporta su fraccion.
    Todos los tipos salen de la misma pasada, cada uno con su p (se junta de mas, x1.5, y al final
    se eligen exactamente las que tocan); los que no llegan se vuelven a recorrer con un p mas grande."""
    objetivo = {tipo: round(cantidad * fraccion) for tipo, (fraccion, _) in cuotas.items()}
    p = {}
    for tipo, (_, tokens) in cuotas.items():
        instancias_estimadas = tokens / TOKENS_POR_INSTANCIA
        p[tipo] = min(1.0, 1.5 * objetivo[tipo] / max(instancias_estimadas, 1))

    elegidas = {tipo: [] for tipo in cuotas}
    pendientes = list(cuotas)
    while len(pendientes) > 0:
        nuevas = recorrer(datos, split, {tipo: p[tipo] for tipo in pendientes}, rng, corregir)
        for tipo in pendientes:
            elegidas[tipo] = [inst for inst in nuevas if inst.get("tipo") == tipo]
        siguen = []
        for tipo in pendientes:
            if len(elegidas[tipo]) >= objetivo[tipo] or p[tipo] >= 1.0:
                continue
            p[tipo] = min(1.0, p[tipo] * 1.5 * objetivo[tipo] / max(len(elegidas[tipo]), 1))
            print(f"  {split}: {tipo} dio {len(elegidas[tipo])} de {objetivo[tipo]}, vuelvo a recorrer con p = {p[tipo]:.2e}", flush=True)
            siguen.append(tipo)
        pendientes = siguen

    resultado = []
    for tipo in cuotas:
        if len(elegidas[tipo]) < objetivo[tipo]:
            print(f"OJO: en {split} {tipo} dio {len(elegidas[tipo])} instancias y se pidieron {objetivo[tipo]}, quedan todas", flush=True)
        rng.shuffle(elegidas[tipo])
        resultado += elegidas[tipo][:objetivo[tipo]]
    rng.shuffle(resultado)
    return resultado


def contar(instancias):
    """Tokens, palabras, clases (por palabra, como evalua el TP) y tipos de texto."""
    c = {"instancias": len(instancias), "tokens": 0, "palabras": 0,
         "ini": [0, 0], "fin": [0, 0, 0, 0], "cap": [0, 0, 0, 0], "tipos": {}}
    for inst in instancias:
        n = len(inst["token_ids"])
        p = inst["palabra"]
        c["tokens"] += n
        c["tipos"][inst.get("tipo")] = c["tipos"].get(inst.get("tipo"), 0) + 1
        for t in range(n):
            if t == 0 or p[t] != p[t - 1]:
                c["palabras"] += 1
                c["ini"][inst["y_ini"][t]] += 1
                c["cap"][inst["y_cap"][t]] += 1
            if t == n - 1 or p[t + 1] != p[t]:
                c["fin"][inst["y_fin"][t]] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--datos", required=True)
    ap.add_argument("--salida", required=True)
    ap.add_argument("--splits", required=True, help="split:cantidad separados por coma, ej. train:50000,val:25000")
    ap.add_argument("--semilla", type=int, default=0)
    ap.add_argument("--manifiesto", default="manifiesto.json", help="nombre del manifiesto (para armar splits en procesos separados)")
    args = ap.parse_args()

    corregir = corrector()
    os.makedirs(args.salida, exist_ok=True)
    rng = random.Random(args.semilla)
    manifiesto = {"datos": args.datos, "semilla": args.semilla, "corregido": True,
                  "segmentacion": SEGMENTACION, "cuotas_por_split": {}}

    for parte in args.splits.split(","):
        split, cantidad = parte.split(":")[0], int(parte.split(":")[1])
        cuotas = cuotas_estratificadas(args.datos, split)
        manifiesto["cuotas_por_split"][split] = {tipo: round(fraccion, 5) for tipo, (fraccion, _) in cuotas.items()}
        instancias = elegir(args.datos, split, cantidad, rng, cuotas, corregir)
        path = os.path.join(args.salida, split + ".jsonl.gz")
        # a .tmp y despues se renombra, asi un archivo cortado no cuenta como hecho
        with gzip.open(path + ".tmp", "wt", encoding="utf-8") as f:
            for inst in instancias:
                f.write(json.dumps(inst, ensure_ascii=False) + "\n")
        os.replace(path + ".tmp", path)
        manifiesto[split] = contar(instancias)
        print(f"{split}: {len(instancias)} instancias, {manifiesto[split]['tokens']} tokens -> {path}", flush=True)

    with open(os.path.join(args.salida, args.manifiesto), "w", encoding="utf-8") as f:
        json.dump(manifiesto, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
