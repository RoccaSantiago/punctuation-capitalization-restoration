"""
Construye el dataset etiquetado (train / val / test) en español RIOPLATENSE a partir de los
textos crudos (ver descargar.py). Todo el texto pasa por rioplatense.a_rioplatense():
se descarta lo que usa vosotros y se lleva el tuteo a voseo (tú tienes -> vos tenés).

Salidas en --out:
    train.csv / val.csv / test.csv   formato del TP + columnas extra palabra_id y fuente
    train.pkl / val.pkl / test.pkl   mismas instancias como arrays numpy (para entrenar rápido)
    test_sin_etiquetas.csv           test en el formato que entregan los docentes (sin labels)
    diccionario_mayusculas.json      forma más frecuente de cada palabra con capitalización 2
    estadisticas.json                conteos por clase / fuente / split

Uso (desde la carpeta del proyecto):
    python dataset/construir_dataset.py
"""
import argparse
import collections
import csv
import glob
import hashlib
import json
import os
import pickle
import random
import re

import numpy as np
from transformers import BertTokenizer

import rioplatense
from etiquetado import (PUNT_FINAL, PUNT_INICIAL, Etiquetador, es_latino, normalizar_fuente,
                        palabras_con_etiquetas)
from rioplatense import a_rioplatense
from sinteticas import generar_sinteticas

MAX_TOKENS = 160          # largo máximo de una instancia
COLUMNAS = ["instancia_id", "token_id", "token", "punt_inicial", "punt_final", "capitalización"]


# ------------------------------------------------------------------ lectura de fuentes
def docs_tatoeba(path, rng, max_oraciones):
    lineas = [l.strip() for l in open(path, encoding="utf-8")]
    # infinitivos del corpus, para detectar el imperativo de vosotros ("comprad")
    pal = collections.Counter(w for l in lineas for w in re.findall(r"[a-záéíóúñ]+", l.lower()))
    rioplatense.INFINITIVOS.update(w for w, c in pal.items()
                                   if c >= 3 and len(w) > 3 and w[-2:] in ("ar", "er", "ir"))
    vistas, oraciones = set(), []
    for line in lineas:
        if not es_latino(line):           # japonés, hebreo... (Tatoeba tiene de todo)
            continue
        s = a_rioplatense(line)
        if s is None:                     # usa vosotros
            continue
        clave = s.lower()
        if len(s.split()) < 2 or clave in vistas:
            continue
        vistas.add(clave)
        oraciones.append(s)
    rng.shuffle(oraciones)
    oraciones = oraciones[:max_oraciones]
    # Tatoeba son oraciones sueltas: las agrupamos de a 1..6 para simular "párrafos"
    docs, i = [], 0
    while i < len(oraciones):
        k = rng.randint(1, 6)
        docs.append(" ".join(oraciones[i:i + k]))
        i += k
    return [("tatoeba", f"t{j // 200}", d) for j, d in enumerate(docs)]  # bloques de 200 docs para el split


def docs_wikipedia(path):
    out = []
    for line in open(path, encoding="utf-8"):
        art = json.loads(line)
        for par in art["text"].split("\n"):
            par = par.strip()
            if len(par.split()) >= 6 and not par.startswith("=="):
                out.append(("wikipedia", art["title"], par))
    return out


_ENCABEZADO = re.compile(r"^(cap[ií]tulo|parte|libro|tomo|índice|fin\b|[ivxlc]+\.?$)", re.I)


def docs_gutenberg(carpeta):
    out = []
    for f in sorted(glob.glob(os.path.join(carpeta, "*.txt"))):
        libro = os.path.basename(f)[:-4]
        txt = open(f, encoding="utf-8").read()
        # obras de teatro ("ELECTRA.—Hola"): los nombres en mayúscula ensucian la clase 3
        if len(re.findall(r"^[A-ZÁÉÍÓÚÑ]{3,}[ A-ZÁÉÍÓÚÑ]*\.", txt, re.M)) > 200:
            print("salteo obra de teatro:", libro)
            continue
        pars = re.split(r"\n\s*\n", txt)
        for j, par in enumerate(pars):
            par = " ".join(par.split())
            if (len(par.split()) < 4 or not re.search(r"[a-záéíóúñ]", par)
                    or _ENCABEZADO.match(par) or "gutenberg" in par.lower()
                    or sum(c.isupper() for c in par) > 0.3 * sum(c.isalpha() for c in par)):
                continue
            out.append(("gutenberg", f"{libro}_{j // 50}", par))  # bloques de 50 párrafos
    return out


# ------------------------------------------------------------------ armado de instancias
def oraciones_de(palabras):
    """Corta la lista de palabras etiquetadas en oraciones (fin = '.' o '?')."""
    ors, act = [], []
    for p in palabras:
        act.append(p)
        if p[2] in (".", "?"):
            ors.append(act)
            act = []
    if act:
        ors.append(act)
    return ors


def instancias_de_doc(palabras, rng):
    """Agrupa oraciones consecutivas en instancias de largo variable. A veces recorta el
    comienzo o el final para que haya instancias que arrancan/terminan a mitad de oración."""
    ors, res, i = oraciones_de(palabras), [], 0
    while i < len(ors):
        objetivo = rng.choice([8, 15, 25, 40, 60, 90])
        inst = []
        while i < len(ors) and (not inst or len(inst) + len(ors[i]) <= objetivo):
            inst += ors[i]
            i += 1
        if len(inst) > 6 and rng.random() < 0.15:
            inst = inst[rng.randint(1, min(5, len(inst) - 3)):]
        if len(inst) > 6 and rng.random() < 0.15:
            inst = inst[:-rng.randint(1, min(5, len(inst) - 3))]
        res.append(inst)
    return res


def partir_por_tokens(inst):
    """Si una instancia supera MAX_TOKENS la parte por palabras."""
    if len(inst["tokens"]) <= MAX_TOKENS:
        return [inst]
    partes, ini = [], 0
    n = len(inst["tokens"])
    while ini < n:
        fin = min(ini + MAX_TOKENS, n)
        while fin < n and inst["palabra"][fin] == inst["palabra"][fin - 1]:
            fin -= 1                                  # no cortar una palabra al medio
        if fin == ini:                                # palabra larguísima: cortamos igual
            fin = min(ini + MAX_TOKENS, n)
        base = inst["palabra"][ini]
        p = {k: v[ini:fin] for k, v in inst.items() if isinstance(v, list)}
        p["palabra"] = [w - base for w in p["palabra"]]
        p["fuente"] = inst["fuente"]
        partes.append(p)
        ini = fin
    return partes


def split_de(fuente, doc_id, val, test):
    h = int(hashlib.md5(f"{fuente}|{doc_id}".encode()).hexdigest(), 16) % 1000 / 1000
    return "test" if h < test else "val" if h < test + val else "train"


# ------------------------------------------------------------------ guardado
def guardar(instancias, out, nombre, inicio_id):
    filas, compacto = [], []
    for k, inst in enumerate(instancias):
        iid = inicio_id + k
        for t in range(len(inst["tokens"])):
            filas.append((iid, inst["token_ids"][t], inst["tokens"][t], inst["punt_inicial"][t],
                          inst["punt_final"][t], inst["capitalizacion"][t], inst["palabra"][t],
                          inst["fuente"]))
        compacto.append(dict(
            instancia_id=iid, fuente=inst["fuente"], tokens=inst["tokens"],
            token_ids=np.array(inst["token_ids"], dtype=np.int32),
            palabra=np.array(inst["palabra"], dtype=np.int16),
            y_ini=np.array([PUNT_INICIAL.index(x) for x in inst["punt_inicial"]], dtype=np.int8),
            y_fin=np.array([PUNT_FINAL.index(x) for x in inst["punt_final"]], dtype=np.int8),
            y_cap=np.array(inst["capitalizacion"], dtype=np.int8)))
    with open(os.path.join(out, f"{nombre}.csv"), "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_MINIMAL)       # la coma queda entre comillas: ","
        w.writerow(COLUMNAS + ["palabra_id", "fuente"])
        w.writerows(filas)
    if nombre == "test":
        with open(os.path.join(out, "test_sin_etiquetas.csv"), "w", encoding="utf-8", newline="") as f:
            w = csv.writer(f)
            w.writerow(COLUMNAS[:3])
            w.writerows((r[0], r[1], r[2]) for r in filas)
    with open(os.path.join(out, f"{nombre}.pkl"), "wb") as f:
        pickle.dump(compacto, f)
    return inicio_id + len(instancias)


def estadisticas(instancias):
    e = dict(instancias=len(instancias), tokens=0, palabras=0,
             por_fuente=collections.Counter(), punt_inicial=collections.Counter(),
             punt_final=collections.Counter(), capitalizacion=collections.Counter())
    for inst in instancias:
        n_pal = inst["palabra"][-1] + 1
        e["tokens"] += len(inst["tokens"])
        e["palabras"] += n_pal
        e["por_fuente"][inst["fuente"]] += n_pal
        ultimo = {}
        for t, w in enumerate(inst["palabra"]):
            ultimo[w] = t
        primeros = {}
        for t, w in enumerate(inst["palabra"]):
            primeros.setdefault(w, t)
        for w in range(n_pal):  # conteo a nivel palabra (como se evalúa)
            e["punt_inicial"][inst["punt_inicial"][primeros[w]] or "''"] += 1
            e["punt_final"][inst["punt_final"][ultimo[w]] or "''"] += 1
            e["capitalizacion"][inst["capitalizacion"][primeros[w]]] += 1
    return e


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", default="data_raw")
    ap.add_argument("--out", default="data")
    ap.add_argument("--max_tatoeba", type=int, default=450_000)
    ap.add_argument("--max_palabras_gutenberg", type=int, default=4_000_000)
    ap.add_argument("--sinteticas", type=int, default=30_000,
                    help="oraciones sintéticas con siglas/marcas (0 = ninguna)")
    ap.add_argument("--val", type=float, default=0.05)
    ap.add_argument("--test", type=float, default=0.05)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    os.makedirs(a.out, exist_ok=True)

    docs = []
    if os.path.exists(os.path.join(a.raw, "tatoeba_spa.txt")):
        docs += docs_tatoeba(os.path.join(a.raw, "tatoeba_spa.txt"), rng, a.max_tatoeba)
    if os.path.exists(os.path.join(a.raw, "wikipedia_ar_uy.jsonl")):
        docs += docs_wikipedia(os.path.join(a.raw, "wikipedia_ar_uy.jsonl"))
    gut = docs_gutenberg(os.path.join(a.raw, "gutenberg"))
    rng.shuffle(gut)
    acum, gut_rec = 0, []
    for d in gut:                         # tope para que las novelas no dominen el dataset
        if acum > a.max_palabras_gutenberg:
            break
        gut_rec.append(d)
        acum += len(d[2].split())
    docs += gut_rec
    # oraciones sintéticas con siglas y marcas (clases 2 y 3 son rarísimas): SOLO van a train
    sint = generar_sinteticas(a.sinteticas, rng)
    docs += [("sintetico", f"s{j}", " ".join(sint[i:i + 3]))
             for j, i in enumerate(range(0, len(sint), 3))]
    print("documentos:", collections.Counter(d[0] for d in docs))

    tok = BertTokenizer.from_pretrained("bert-base-multilingual-cased")
    et = Etiquetador(tok)
    splits = {"train": [], "val": [], "test": []}
    mixtas = collections.defaultdict(collections.Counter)
    descartadas = 0
    sin_vosotros = 0
    for n, (fuente, doc_id, texto) in enumerate(docs):
        if fuente not in ("tatoeba", "sintetico"):   # esas ya vienen adaptadas
            if not es_latino(texto):
                continue
            texto = a_rioplatense(texto)
            if texto is None:
                sin_vosotros += 1
                continue
        palabras = palabras_con_etiquetas(normalizar_fuente(texto))
        if len(palabras) < 2:
            continue
        sp = "train" if fuente == "sintetico" else split_de(fuente, doc_id, a.val, a.test)
        for grupo in instancias_de_doc(palabras, rng):
            inst = et.instancia(grupo)
            if inst is None:
                descartadas += 1
                continue
            inst["fuente"] = fuente
            splits[sp] += partir_por_tokens(inst)
            if sp == "train":
                for w, _, _, c in grupo:
                    if c == 2:
                        mixtas[w.lower()][w] += 1
        if n % 50_000 == 0:
            print(f"{n}/{len(docs)} docs  instancias={sum(map(len, splits.values()))}")
    print("instancias descartadas por [UNK]:", descartadas)
    print("párrafos descartados por usar vosotros:", sin_vosotros)

    for v in splits.values():
        rng.shuffle(v)
    sig = 1
    stats = {}
    for nombre in ["train", "val", "test"]:
        sig = guardar(splits[nombre], a.out, nombre, sig)
        stats[nombre] = estadisticas(splits[nombre])
        print(nombre, {k: stats[nombre][k] for k in ("instancias", "tokens", "palabras")})
    dic = {w: c.most_common(1)[0][0] for w, c in mixtas.items()}
    json.dump(dic, open(os.path.join(a.out, "diccionario_mayusculas.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=0)
    json.dump(stats, open(os.path.join(a.out, "estadisticas.json"), "w", encoding="utf-8"),
              ensure_ascii=False, indent=2, default=dict)
    print(json.dumps(stats["train"], ensure_ascii=False, indent=1, default=dict))


if __name__ == "__main__":
    main()
