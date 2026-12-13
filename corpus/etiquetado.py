# Pasa el texto original a palabras con sus etiquetas y despues a tokens de BERT.
# Las reglas son las de "Detalles de formato" del enunciado:
#   - el ¿ va en el primer token de la palabra
#   - , . ? van en el ultimo token de la palabra
#   - la capitalizacion va en todos los tokens de la palabra
import re
import unicodedata

PUNT_INICIAL = ["", "¿"]
PUNT_FINAL = ["", ",", ".", "?"]

# si una palabra termina con varios signos nos quedamos con el mas fuerte
PRIORIDAD_FINAL = {",": 1, ".": 2, "?": 3}

# signos que no son parte de la tarea ("" = se borra)
MAPEO_SIGNOS = {
    "!": ".", "…": ".", ";": ".", ":": ",",
    "¡": "", "«": "", "»": "", '"': "", "“": "", "”": "", "‘": "", "’": "",
    "(": "", ")": "", "[": "", "]": "", "{": "", "}": "", "*": "", "_": "",
    "—": "", "–": "",
}

# abreviaturas cuyo punto no termina la oracion
# (etc no esta porque casi siempre cierra la oracion)
ABREVIATURAS = {
    "sr", "sra", "srta", "sres", "dr", "dra", "dres", "lic", "ing", "arq", "prof", "profa", "gral",
    "cnel", "tte", "sto", "sta", "av", "avda", "ej", "art", "arts", "inc", "núm", "nro", "nº",
    "pág", "págs", "cap", "vol", "tel", "aprox", "dto", "depto", "ee", "uu", "ud", "uds", "vd",
    "vds", "fig", "cía", "pje",
}

# pdftotext deja ligaduras (ﬁ) en las versiones taquigraficas y BERT no las conoce
LIGADURAS = {"ﬀ": "ff", "ﬁ": "fi", "ﬂ": "fl", "ﬃ": "ffi", "ﬄ": "ffl", "ﬅ": "st", "ﬆ": "st"}


def clase_capitalizacion(palabra):
    letras = [c for c in palabra if c.isalpha()]
    minusculas = [c for c in letras if c.islower()]
    mayusculas = [c for c in letras if c.isupper()]
    if len(minusculas) == len(letras):  # tambien entra si no tiene letras (ej: 2026)
        return 0
    if len(letras) == 1:
        return 1
    if len(mayusculas) == len(letras):
        return 3
    if letras[0].isupper() and len(minusculas) == len(letras) - 1:
        return 1
    return 2


def normalizar(texto, mapeo=MAPEO_SIGNOS):
    """Deja solo palabras y los signos de la tarea, todo separado por espacios."""
    for lig in LIGADURAS:
        texto = texto.replace(lig, LIGADURAS[lig])
    t = unicodedata.normalize("NFC", texto)

    # el apostrofo dentro de una palabra (McDonald's) se queda, lo marcamos para no borrarlo
    t = re.sub(r"(\w)['’](\w)", "\\1\x00\\2", t)
    # 1.000 / 3,5 / 10:30 -> 1000 / 35 / 1030 (dos veces por si hay 1.000.000)
    t = re.sub(r"(\d)[.,:](\d)", r"\1\2", t)
    t = re.sub(r"(\d)[.,:](\d)", r"\1\2", t)
    # puntos suspensivos
    t = re.sub(r"\.{2,}", "…", t)
    # guion de dialogo al principio de una replica ("- Hola", "-Hola")
    t = re.sub(r"(^|\s)[-‐‑]+", "\\1 ", t)

    for signo in mapeo:
        if signo in t:
            if mapeo[signo] == "":
                t = t.replace(signo, " ")
            else:
                t = t.replace(signo, " " + mapeo[signo] + " ")
    t = t.replace("'", " ").replace("\x00", "'")

    for signo in "¿?.,":
        t = t.replace(signo, " " + signo + " ")
    return " ".join(t.split())


def palabras_etiquetadas(texto, mapeo=MAPEO_SIGNOS):
    """Devuelve una lista de (palabra, punt_inicial, punt_final, capitalizacion).

    Devuelve None si el parrafo tiene una pregunta a la que le falta el ¿ y no se puede
    saber donde va (ver reparar_aperturas): esos parrafos no se usan."""
    palabras = []
    abre_pregunta = False
    for pieza in normalizar(texto, mapeo).split(" "):
        if pieza == "":
            continue
        if pieza == "¿":
            abre_pregunta = True
            continue

        if pieza in ["?", ".", ","]:
            if len(palabras) == 0:
                continue  # signo suelto al principio
            palabra, ini, fin, cap = palabras[-1]
            if pieza == "." and fin == "" and palabra.lower() in ABREVIATURAS:
                continue  # "Sr." no termina la oracion
            if fin == "" or PRIORIDAD_FINAL[pieza] > PRIORIDAD_FINAL[fin]:
                palabras[-1] = (palabra, ini, pieza, cap)
            continue

        tiene_letra_o_numero = False
        for c in pieza:
            if c.isalnum():
                tiene_letra_o_numero = True
        if not tiene_letra_o_numero:
            continue  # guiones o simbolos sueltos

        ini = "¿" if abre_pregunta else ""
        palabras.append((pieza, ini, "", clase_capitalizacion(pieza)))
        abre_pregunta = False
    return reparar_aperturas(palabras)


def reparar_aperturas(palabras):
    """Arregla las preguntas que tienen ? pero no ¿ (pasa en ediciones viejas y subtitulos).

    Si la oracion no tiene coma antes del ?, la pregunta tiene que ser toda la oracion y le
    ponemos el ¿ a la primera palabra ("Que hora es?" -> "¿Que hora es?").
    Si tiene coma no sabemos donde empieza ("Y vos, que haces?" o "Si llueve, vamos igual?"):
    en ese caso devolvemos None y el parrafo se descarta."""
    resultado = []
    for p in palabras:
        resultado.append([p[0], p[1], p[2], p[3]])

    inicio = 0          # primera palabra de la oracion actual
    abierta = False     # ya aparecio un ¿ en esta oracion
    hay_coma = False    # hubo una coma (o dos puntos) antes de que se abra la pregunta
    for i in range(len(resultado)):
        ini = resultado[i][1]
        fin = resultado[i][2]
        if ini == "¿":
            abierta = True
        if fin == "?":
            if not abierta:
                if hay_coma:
                    return None
                resultado[inicio][1] = "¿"
            inicio = i + 1
            abierta = False
            hay_coma = False
        elif fin == ".":
            inicio = i + 1
            abierta = False
            hay_coma = False
        elif fin == "," and not abierta:
            hay_coma = True

    return [tuple(p) for p in resultado]


class Alineador:
    """Tokeniza con bert-base-multilingual-cased y pasa las etiquetas de palabra a token.

    Usamos el tokenizador rapido con las palabras ya separadas (is_split_into_words):
    da los mismos tokens que tokenizer.tokenize() pero ademas dice de que palabra
    viene cada token.
    """

    def __init__(self, nombre="bert-base-multilingual-cased"):
        from transformers import BertTokenizerFast
        self.tok = BertTokenizerFast.from_pretrained(nombre)
        self.tok.model_max_length = 10 ** 9  # solo tokenizamos, el limite de 512 no importa
        self.unk = self.tok.unk_token_id

    def tokenizar(self, palabras):
        return self.tokenizar_lote([palabras])[0]

    def tokenizar_lote(self, lote):
        """Tokeniza varios parrafos juntos, es bastante mas rapido que de a uno."""
        lote = [p for p in lote if len(p) > 0]
        if len(lote) == 0:
            return []
        textos = []
        for palabras in lote:
            textos.append([p[0].lower() for p in palabras])
        enc = self.tok(textos, is_split_into_words=True, add_special_tokens=False)

        resultado = []
        for i in range(len(lote)):
            resultado.append(etiquetar_tokens(lote[i], enc["input_ids"][i], enc.word_ids(i)))
        return resultado

    def tokens(self, token_ids):
        return self.tok.convert_ids_to_tokens(token_ids)


def etiquetar_tokens(palabras, ids, word_ids):
    res = {"token_ids": [], "palabra": [], "y_ini": [], "y_fin": [], "y_cap": []}
    for t in range(len(word_ids)):
        w = word_ids[t]
        if w is None:
            continue
        _, ini, fin, cap = palabras[w]
        es_primero = t == 0 or word_ids[t - 1] != w
        es_ultimo = t == len(word_ids) - 1 or word_ids[t + 1] != w

        res["token_ids"].append(ids[t])
        res["palabra"].append(w)
        if es_primero:
            res["y_ini"].append(PUNT_INICIAL.index(ini))
        else:
            res["y_ini"].append(0)
        if es_ultimo:
            res["y_fin"].append(PUNT_FINAL.index(fin))
        else:
            res["y_fin"].append(0)
        res["y_cap"].append(cap)
    return res
