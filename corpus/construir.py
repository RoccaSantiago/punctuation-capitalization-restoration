# Etapa B: etiqueta y tokeniza los documentos y los reparte en train / val / calibracion / control.
#
# El split es por grupo (un libro, una sesion, una pelicula... nunca queda partido) y
# estratificado por tipo. Usamos un hash de semilla+grupo, asi siempre da lo mismo y agregar
# fuentes nuevas no cambia lo que ya estaba asignado.
#
# Aca NO se cortan las instancias: cada documento se guarda entero con sus limites de
# parrafo y de oracion, y segmentar.py decide como cortarlo.
#
# Salidas: train/val/calibracion/control.jsonl.gz, diccionario_cap2.json y manifiesto.json
# Uso: python -m corpus.construir --config corpus/config.yaml --salida S:/Corpus_chico
import argparse
import collections
import datetime
import gzip
import hashlib
import json
import multiprocessing
import os
import subprocess

import yaml

from corpus.etiquetado import MAPEO_SIGNOS, PUNT_FINAL, PUNT_INICIAL, Alineador, palabras_etiquetadas

SPLITS = ["train", "val", "calibracion", "control"]
CAMPOS_META = ["doc_id", "fuente", "tipo", "grupo", "obra", "autor", "anio", "url", "licencia",
               "origen", "parrafos_reales", "rioplatense"]


def numero_hash(semilla, grupo):
    """Numero entre 0 y 1 que depende solo de la semilla y el grupo."""
    h = hashlib.blake2b((str(semilla) + "|" + grupo).encode(), digest_size=8).digest()
    return int.from_bytes(h, "big") / 2 ** 64


def asignar_splits(grupos_por_tipo, config):
    """Devuelve un diccionario grupo -> split.

    Los tramos van en orden control, val, calibracion y el resto train. Calibracion se agrego
    despues y sale solo de lo que era train, por eso control y val no cambiaron."""
    p = config["split"]
    semilla = config["semilla"]
    p_cal = p.get("calibracion", 0)
    split_de = {}

    for tipo in grupos_por_tipo:
        # ordenamos los grupos por su hash
        pares = [(numero_hash(semilla, g), g) for g in grupos_por_tipo[tipo]]
        pares.sort()
        grupos = [g for h, g in pares]
        n = len(grupos)

        if n < p["grupos_minimos_hash"]:
            # pocos grupos (peliculas, obras de teatro): repartimos a mano para que cada
            # split tenga al menos uno
            n_control = 0
            n_val = 0
            n_cal = 0
            if n >= 3:
                n_control = max(1, round(n * p["control"]))
                n_val = max(1, round(n * p["val"]))
            if n >= 4 and p_cal > 0:
                n_cal = max(1, round(n * p_cal))
            for i in range(n):
                if i < n_control:
                    split_de[grupos[i]] = "control"
                elif i < n_control + n_val:
                    split_de[grupos[i]] = "val"
                elif i < n_control + n_val + n_cal:
                    split_de[grupos[i]] = "calibracion"
                else:
                    split_de[grupos[i]] = "train"
        else:
            for g in grupos:
                u = numero_hash(semilla, g)
                if u < p["control"]:
                    split_de[g] = "control"
                elif u < p["control"] + p["val"]:
                    split_de[g] = "val"
                elif u < p["control"] + p["val"] + p_cal:
                    split_de[g] = "calibracion"
                else:
                    split_de[g] = "train"
    return split_de


def etiquetar_documento(doc, alineador, mapeo):
    palabras_por_parrafo = []
    descartados = 0  # parrafos con una pregunta sin ¿ que no se puede arreglar
    for p in doc["parrafos"]:
        palabras = palabras_etiquetadas(p, mapeo)
        if palabras is None:
            descartados += 1
        elif len(palabras) > 0:
            palabras_por_parrafo.append(palabras)
    tokens_por_parrafo = alineador.tokenizar_lote(palabras_por_parrafo)

    salida = {}
    for campo in CAMPOS_META:
        salida[campo] = doc.get(campo)
    for campo in ["token_ids", "palabra", "y_ini", "y_fin", "y_cap", "parrafos", "oraciones"]:
        salida[campo] = []

    formas_cap2 = []  # para el diccionario de McDonald's, iPhone, etc
    n_palabras = 0
    for palabras, tokens in zip(palabras_por_parrafo, tokens_por_parrafo):
        salida["parrafos"].append(len(salida["token_ids"]))
        salida["token_ids"] += tokens["token_ids"]
        salida["y_ini"] += tokens["y_ini"]
        salida["y_fin"] += tokens["y_fin"]
        salida["y_cap"] += tokens["y_cap"]
        for w in tokens["palabra"]:
            salida["palabra"].append(w + n_palabras)
        n_palabras += len(palabras)
        for p in palabras:
            if p[3] == 2:
                formas_cap2.append(p[0])

    # fin de oracion = token con . o ? (guardamos la posicion siguiente)
    for i in range(len(salida["y_fin"])):
        if salida["y_fin"][i] == 2 or salida["y_fin"][i] == 3:
            salida["oraciones"].append(i + 1)
    salida["n_palabras"] = n_palabras
    salida["parrafos_pregunta_ambigua"] = descartados

    abre = sum(salida["y_ini"])
    cierra = salida["y_fin"].count(3)
    return salida, formas_cap2, abre, cierra


def stats_vacias():
    return {"documentos": 0, "palabras": 0, "tokens": 0, "tokens_unk": 0, "parrafos_pregunta_ambigua": 0,
            "punt_inicial": collections.Counter(), "punt_final": collections.Counter(),
            "capitalizacion": collections.Counter()}


def contar(stats, doc):
    # contamos por PALABRA porque el TP evalua por palabra
    if doc["tipo"] not in stats:
        stats[doc["tipo"]] = stats_vacias()
    s = stats[doc["tipo"]]
    s["documentos"] += 1
    s["palabras"] += doc["n_palabras"]
    s["tokens"] += len(doc["token_ids"])
    s["tokens_unk"] += doc["token_ids"].count(100)  # 100 = [UNK]
    s["parrafos_pregunta_ambigua"] += doc["parrafos_pregunta_ambigua"]

    palabra = doc["palabra"]
    for t in range(len(palabra)):
        es_primero = t == 0 or palabra[t - 1] != palabra[t]
        es_ultimo = t == len(palabra) - 1 or palabra[t + 1] != palabra[t]
        if es_primero:
            s["punt_inicial"][PUNT_INICIAL[doc["y_ini"][t]] or "∅"] += 1
            s["capitalizacion"][str(doc["y_cap"][t])] += 1
        if es_ultimo:
            s["punt_final"][PUNT_FINAL[doc["y_fin"][t]] or "∅"] += 1


def commit_actual():
    try:
        sha = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
        cambios = subprocess.run(["git", "status", "--porcelain", "corpus"], capture_output=True,
                                 text=True).stdout.strip()
        if cambios:
            sha += "+cambios_sin_commitear"
        return sha
    except OSError:
        return None


def leer_grupos(carpeta, path_docs):
    """Devuelve (tipo, grupo) de cada documento."""
    path_grupos = os.path.join(carpeta, "grupos.tsv")
    pares = []
    if os.path.exists(path_grupos):
        for linea in open(path_grupos, encoding="utf-8"):
            tipo, grupo = linea.rstrip("\n").split("\t")
            pares.append((tipo, grupo))
    else:
        # salida vieja de fuentes.py, sin grupos.tsv: leemos los documentos
        for linea in gzip.open(path_docs, "rt", encoding="utf-8"):
            d = json.loads(linea)
            pares.append((d["tipo"], d["grupo"]))
    return pares


def sumar_stats(total, parcial):
    for tipo in parcial:
        if tipo not in total:
            total[tipo] = stats_vacias()
        for campo in parcial[tipo]:
            if isinstance(parcial[tipo][campo], collections.Counter):
                total[tipo][campo].update(parcial[tipo][campo])
            else:
                total[tipo][campo] += parcial[tipo][campo]


# ---- lo que hace cada proceso en paralelo

TAM_LOTE = 2000  # documentos que se leen por vez

# cada proceso guarda aca su tokenizador y los datos que necesita (los carga iniciar_proceso)
datos_proceso = {}


def iniciar_proceso(split_de, mapeo, umbral):
    datos_proceso["alineador"] = Alineador()
    datos_proceso["split_de"] = split_de
    datos_proceso["mapeo"] = mapeo
    datos_proceso["umbral"] = umbral


def procesar_documento(linea):
    doc = json.loads(linea)
    et, formas, abre, cierra = etiquetar_documento(doc, datos_proceso["alineador"], datos_proceso["mapeo"])
    if len(et["token_ids"]) == 0:
        return None

    # documentos que se comen el ¿ (ediciones viejas). Con pocas preguntas la proporcion
    # no dice nada, asi que solo miramos desde 10 signos de cierre.
    et["pregunta_balanceada"] = cierra < 10 or abre / cierra >= datos_proceso["umbral"]
    desbalanceado = None
    if not et["pregunta_balanceada"]:
        desbalanceado = [et["doc_id"], et["obra"], abre, cierra]

    split = datos_proceso["split_de"][doc["grupo"]]
    et["split"] = split
    stats_doc = {}
    contar(stats_doc, et)
    if split != "train":
        formas = []  # el diccionario de capitalizacion 2 sale solo de train
    es_rio = bool(doc.get("rioplatense", False))
    return split, json.dumps(et, ensure_ascii=False), stats_doc, formas, desbalanceado, es_rio


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="corpus/config.yaml")
    ap.add_argument("--salida", help="carpeta de salida (pisa la de la config)")
    ap.add_argument("--procesos", type=int, default=max(1, (os.cpu_count() or 2) - 2),
                    help="cuantos procesos en paralelo (por defecto, todos los nucleos menos 2)")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.salida:
        config["salida"] = args.salida
    mapeo = dict(MAPEO_SIGNOS)
    if config.get("mapeo_signos"):
        mapeo.update(config["mapeo_signos"])
    umbral = config.get("umbral_balance_pregunta", 0.9)
    path_docs = os.path.join(config["salida"], "documentos.jsonl.gz")

    # 1) que grupos hay de cada tipo, para poder asignar los splits.
    # fuentes.py deja grupos.tsv para no tener que leer todo el corpus dos veces.
    grupos_por_tipo = {}
    for tipo, grupo in leer_grupos(config["salida"], path_docs):
        if tipo not in grupos_por_tipo:
            grupos_por_tipo[tipo] = set()
        grupos_por_tipo[tipo].add(grupo)
    split_de = asignar_splits(grupos_por_tipo, config)

    # 2) etiquetar, tokenizar y escribir cada documento en su split.
    # Lo hacen varios procesos en paralelo (es lo que mas tarda). Leemos de a lotes para no
    # cargar todo el archivo en memoria, y pool.map devuelve los resultados en orden, asi que
    # la salida queda igual que si lo corrieramos con un solo proceso.
    archivos = {}
    stats = {}
    # particion rioplatense (para finetunear BERT): los mismos documentos y en el mismo split,
    # pero solo los de fuentes marcadas con rioplatense: true. Asi control sigue siendo comparable.
    archivos_rio = {}
    stats_rio = {}
    for s in SPLITS:
        archivos[s] = gzip.open(os.path.join(config["salida"], s + ".jsonl.gz"), "wt", encoding="utf-8")
        archivos_rio[s] = gzip.open(os.path.join(config["salida"], s + "_rioplatense.jsonl.gz"), "wt",
                                    encoding="utf-8")
        stats[s] = {}
        stats_rio[s] = {}
    formas_cap2_train = {}
    desbalanceados = []

    print("procesando con", args.procesos, "procesos", flush=True)
    pool = multiprocessing.Pool(args.procesos, initializer=iniciar_proceso,
                                initargs=(split_de, mapeo, umbral))
    n = 0
    lote = []
    entrada = gzip.open(path_docs, "rt", encoding="utf-8")
    while True:
        linea = entrada.readline()
        if linea != "":
            lote.append(linea)
        if len(lote) < TAM_LOTE and linea != "":
            continue

        for resultado in pool.map(procesar_documento, lote, chunksize=4):
            if resultado is None:
                continue
            split, linea_json, stats_doc, formas, desbalanceado, es_rio = resultado
            archivos[split].write(linea_json + "\n")
            sumar_stats(stats[split], stats_doc)
            if es_rio:
                archivos_rio[split].write(linea_json + "\n")
                sumar_stats(stats_rio[split], stats_doc)
            if desbalanceado is not None:
                desbalanceados.append(desbalanceado)
            for forma in formas:
                if forma.lower() not in formas_cap2_train:
                    formas_cap2_train[forma.lower()] = collections.Counter()
                formas_cap2_train[forma.lower()][forma] += 1
        n += len(lote)
        print(n, "documentos", flush=True)
        lote = []
        if linea == "":
            break

    pool.close()
    pool.join()
    entrada.close()
    for s in SPLITS:
        archivos[s].close()
        archivos_rio[s].close()

    # forma mas comun de cada palabra con capitalizacion 2 (lo sugiere el enunciado)
    diccionario = {}
    for palabra in formas_cap2_train:
        diccionario[palabra] = formas_cap2_train[palabra].most_common(1)[0][0]
    with open(os.path.join(config["salida"], "diccionario_cap2.json"), "w", encoding="utf-8") as f:
        json.dump(diccionario, f, ensure_ascii=False, indent=0)

    fuentes = None
    path_fuentes = os.path.join(config["salida"], "fuentes.json")
    if os.path.exists(path_fuentes):
        fuentes = json.load(open(path_fuentes, encoding="utf-8"))

    manifiesto = {
        "creado": datetime.datetime.now().isoformat(timespec="seconds"),
        "commit": commit_actual(),
        "tokenizador": "bert-base-multilingual-cased",
        "etiquetas": {
            "y_ini": {"0": "∅", "1": "¿"},
            "y_fin": {"0": "∅", "1": ",", "2": ".", "3": "?"},
            "y_cap": {"0": "minúscula", "1": "inicial mayúscula", "2": "mixta", "3": "todo mayúscula"},
            "regla": "¿ en el primer token de la palabra; , . ? en el último; capitalización en todos",
        },
        "mapeo_signos": mapeo,
        "config": config,
        "fuentes": fuentes,
        "documentos_pregunta_desbalanceada": desbalanceados,
        "conteos": stats,
        "conteos_rioplatense": stats_rio,
    }
    with open(os.path.join(config["salida"], "manifiesto.json"), "w", encoding="utf-8") as f:
        json.dump(manifiesto, f, ensure_ascii=False, indent=2)

    for s in SPLITS:
        docs = sum(v["documentos"] for v in stats[s].values())
        palabras = sum(v["palabras"] for v in stats[s].values())
        tokens = sum(v["tokens"] for v in stats[s].values())
        palabras_rio = sum(v["palabras"] for v in stats_rio[s].values())
        print(s, "-", docs, "documentos,", palabras, "palabras,", tokens, "tokens.",
              "Rioplatense:", palabras_rio, "palabras. Tipos:", sorted(stats[s]))


if __name__ == "__main__":
    main()
