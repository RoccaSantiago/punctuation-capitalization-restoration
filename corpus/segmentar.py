# Corta los documentos etiquetados en instancias. Hay dos formas de cortar:
#   oracion   una oracion por instancia (lo que usan las RNN y el modelo clasico)
#   mixta     de 1 a 4 oraciones seguidas; a veces empieza o termina a mitad de oracion (lo que
#             usa el fine-tuning de BERT)
# Las dos cortan en limites de palabra y despues parten lo que supere los 160 tokens.
#
# Desde python:
#   for inst in iterar_instancias("train.jsonl.gz", "oracion"):
#       ...
import bisect
import csv
import gzip
import json
import random

from corpus.etiquetado import PUNT_FINAL, PUNT_INICIAL

COLUMNAS_TP = ["instancia_id", "token_id", "token", "punt_inicial", "punt_final", "capitalización"]
LISTAS = ["token_ids", "palabra", "y_ini", "y_fin", "y_cap"]
CAMPOS_META = ["doc_id", "fuente", "tipo", "grupo", "anio", "pregunta_balanceada", "rioplatense", "split"]


def inicios_de_palabra(doc):
    """Posiciones de los tokens que empiezan una palabra."""
    palabra = doc["palabra"]
    inicios = []
    for t in range(len(palabra)):
        if t == 0 or palabra[t] != palabra[t - 1]:
            inicios.append(t)
    return inicios


def oraciones(doc):
    """Lista de (inicio, fin) de cada oracion. Un cambio de parrafo tambien corta."""
    cortes = set(doc["oraciones"])
    for p in doc["parrafos"][1:]:
        cortes.add(p)
    cortes.add(len(doc["token_ids"]))

    spans = []
    inicio = 0
    for c in sorted(cortes):
        if c > inicio:
            spans.append((inicio, c))
            inicio = c
    return spans


def recortar(doc, inicio, fin):
    inst = {}
    for campo in LISTAS:
        inst[campo] = doc[campo][inicio:fin]
    primera = inst["palabra"][0]
    inst["palabra"] = [w - primera for w in inst["palabra"]]
    for campo in CAMPOS_META:
        inst[campo] = doc.get(campo)
    inst["inicio_token"] = inicio
    return inst


def ultimo_inicio_hasta(inicios, desde, hasta):
    """El ultimo inicio de palabra en (desde, hasta]. Si no hay ninguno devuelve None.
    inicios esta ordenado, asi que buscamos con bisect en vez de recorrer todo el documento
    (en un libro entero recorrerlo en cada corte tardaba segundos)."""
    i = bisect.bisect_right(inicios, hasta) - 1
    if i >= 0 and inicios[i] > desde:
        return inicios[i]
    return None


def partir_max_tokens(inicio, fin, max_tokens, inicios):
    partes = []
    while fin - inicio > max_tokens:
        corte = ultimo_inicio_hasta(inicios, inicio, inicio + max_tokens)
        if corte is None:
            corte = inicio + max_tokens  # una palabra larguisima, cortamos igual
        partes.append((inicio, corte))
        inicio = corte
    partes.append((inicio, fin))
    return partes


def cortar_mixta(doc, rng, min_or=1, max_or=4, p_corte=0.15):
    o = oraciones(doc)
    inicios = inicios_de_palabra(doc)
    spans = []
    i = 0
    while i < len(o):
        k = rng.randint(min_or, max_or)
        inicio = o[i][0]
        fin = o[min(i + k, len(o)) - 1][1]
        i += k

        # los inicios de palabra que quedan estrictamente entre inicio y fin
        adentro = inicios[bisect.bisect_right(inicios, inicio):bisect.bisect_left(inicios, fin)]
        if len(adentro) > 6 and rng.random() < p_corte:
            # empieza a mitad de oracion
            inicio = adentro[rng.randint(0, min(4, len(adentro) - 4))]
            adentro = [s for s in adentro if s > inicio]
        if len(adentro) > 6 and rng.random() < p_corte:
            # termina a mitad de oracion
            fin = adentro[-rng.randint(1, min(4, len(adentro) - 4))]
        spans.append((inicio, fin))
    return spans


def instancias_de_doc(doc, estrategia, rng, max_tokens=160, min_palabras=2):
    if estrategia == "oracion":
        spans = oraciones(doc)
    else:
        spans = cortar_mixta(doc, rng)
    inicios = inicios_de_palabra(doc)
    instancias = []
    for inicio, fin in spans:
        for a, b in partir_max_tokens(inicio, fin, max_tokens, inicios):
            inst = recortar(doc, a, b)
            if len(inst["palabra"]) > 0 and inst["palabra"][-1] + 1 >= min_palabras:
                instancias.append(inst)
    return instancias


def iterar_instancias(path, estrategia, semilla=0, transformar=None):
    """Recorre un split y va devolviendo instancias de a una.
    transformar es una funcion opcional doc -> doc que se aplica antes de cortar (ver corpus/corregir.py)."""
    rng = random.Random(semilla)
    for linea in gzip.open(path, "rt", encoding="utf-8"):
        doc = json.loads(linea)
        if transformar is not None:
            doc = transformar(doc)
        for inst in instancias_de_doc(doc, estrategia, rng):
            yield inst


def exportar_csv(instancias, path_csv, tokenizador):
    """Escribe el CSV del TP con las etiquetas (lo que lee el modelo clasico)."""
    f = open(path_csv, "w", encoding="utf-8", newline="")
    w = csv.writer(f)  # el csv pone la coma entre comillas solo: ","
    w.writerow(COLUMNAS_TP)
    instancia_id = 1
    for inst in instancias:
        tokens = tokenizador.convert_ids_to_tokens(inst["token_ids"])
        for t in range(len(tokens)):
            w.writerow([instancia_id, inst["token_ids"][t], tokens[t],
                        PUNT_INICIAL[inst["y_ini"][t]], PUNT_FINAL[inst["y_fin"][t]], inst["y_cap"][t]])
        instancia_id += 1
    f.close()
    return instancia_id - 1
