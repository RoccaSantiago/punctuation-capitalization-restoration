# Etapa A: lee las fuentes crudas y escribe documentos.jsonl.gz con un documento por linea.
# Cada documento tiene el texto partido en parrafos y la metadata de donde viene
# (fuente, tipo, grupo, obra, autor, anio, url, licencia, origen).
#
# "grupo" es lo que nunca se separa entre train/val/calibracion/control:
# un libro, una sesion, una pelicula, una nota, etc.
#
# Uso: python -m corpus.fuentes --config corpus/config.yaml --salida S:/Corpus_chico
import argparse
import glob
import gzip
import hashlib
import json
import os
import random
import re

import yaml

FIN_ORACION = (".", "?", "!", "…", "»", ":", '"', ")", "”")
PATRON_ANIO = r"(19[5-9]\d|20[0-3]\d)"


def contar_palabras(texto):
    return len(texto.split())


def tiene_minuscula(texto):
    return re.search(r"[a-záéíóúñü]", texto) is not None


def buscar_anio(texto):
    m = re.search(PATRON_ANIO, texto)
    if m:
        return int(m.group(1))
    return None


# ---- filtros de parrafos

def filtro_prosa(texto):
    texto = texto.strip()
    if contar_palabras(texto) < 3 or not tiene_minuscula(texto):
        return False
    for inicio in ["[", "(", "♪", "http", "=", "#"]:
        if texto.startswith(inicio):
            return False
    return True


def filtro_estricto(texto):
    # para web y wikis: ademas tiene que terminar con un signo (asi se van menus y titulos)
    texto = texto.strip()
    return filtro_prosa(texto) and texto.endswith(FIN_ORACION) and contar_palabras(texto) >= 4


def filtro_subtitulos(texto):
    texto = texto.strip()
    if texto == "" or not tiene_minuscula(texto):
        return False
    for inicio in ["[", "(", "♪", "http"]:
        if texto.startswith(inicio):
            return False
    # creditos del que hizo los subtitulos
    if re.search(r"www\.|subt[ií]tul|sincroniz|traducci[oó]n|\.com\b", texto, re.I):
        return False
    return True


def filtro_ted(texto):
    texto = texto.strip()
    if texto.startswith("http") or texto.isdigit():
        return False
    if "," in texto and " " not in texto:
        return False  # lineas de etiquetas tipo "fish,health,oceans"
    return filtro_prosa(texto)


FILTROS = {"prosa": filtro_prosa, "estricto": filtro_estricto,
           "subtitulos": filtro_subtitulos, "ted": filtro_ted}


def nuevo_doc(grupo, parrafos, obra=None, autor=None, anio=None, url=None, parrafos_reales=True):
    return {"grupo": grupo, "obra": obra, "autor": autor, "anio": anio, "url": url,
            "parrafos_reales": parrafos_reales, "parrafos": parrafos}


# ---- lectores (uno por formato de fuente)

def leer_libros(fuente):
    # archivos tipo "106_Ranchos_Javier_de_Viana.txt": numero_titulo_autor
    for path in sorted(glob.glob(os.path.join(fuente["ruta"], "*.txt"))):
        nombre = os.path.basename(path)[:-4]
        partes = nombre.split("_")
        texto = open(path, encoding="utf-8").read()
        if fuente.get("linea_es_parrafo"):
            parrafos = [l.strip() for l in texto.split("\n")]
        else:
            parrafos = [" ".join(p.split()) for p in re.split(r"\n\s*\n", texto)]
        parrafos = [p for p in parrafos if filtro_prosa(p)]
        obra = " ".join(partes[1:-1])
        if obra == "":
            obra = nombre
        yield nuevo_doc(nombre, parrafos, obra=obra, autor=partes[-1])


def leer_taquigrafica(fuente):
    # una sesion por archivo, una intervencion por linea
    for path in sorted(glob.glob(os.path.join(fuente["ruta"], "*.txt"))):
        nombre = os.path.basename(path)[:-4]
        parrafos = [l.strip() for l in open(path, encoding="utf-8") if filtro_prosa(l)]
        yield nuevo_doc(nombre, parrafos, obra="Sesión " + nombre, anio=buscar_anio(nombre))


def leer_discursos(fuente):
    for linea in open(fuente["ruta"], encoding="utf-8"):
        d = json.loads(linea)
        parrafos = [p.strip() for p in d["texto"].split("\n\n")]
        titulo = None
        if len(parrafos) > 0:
            titulo = parrafos[0][:120]
        # el primer parrafo es el titulo del discurso
        parrafos = [p for p in parrafos[1:] if filtro_prosa(p)]
        yield nuevo_doc(d["url"], parrafos, obra=titulo, anio=buscar_anio(d.get("fecha", "")),
                        url=d["url"])


def leer_noticias_gob(fuente):
    if not os.path.exists(fuente["ruta"]):
        return
    for linea in open(fuente["ruta"], encoding="utf-8"):
        d = json.loads(linea)
        parrafos = [p for p in d["parrafos"] if filtro_estricto(p)]
        yield nuevo_doc(d["url"], parrafos, anio=d.get("anio"), url=d["url"])


# ---- filtro de basura para mC4

# sitios que no son prosa: clasificados, compras, avisos, buscadores de viajes y empleo,
# y opiniones de usuarios (la puntuacion es muy descuidada: "!!!", casi nunca ponen el ¿)
DOMINIOS_BASURA = ["mercadolibre", "mercadoshops", "tiendanube", "olx", "alamaula", "vivavisos",
                   "zonaprop", "argenprop", "properati", "inmuebles", "nuroa", "mitula", "trovit",
                   "kayak", "despegar", "trivago", "booking", "tripadvisor", "minube", "neuvoo",
                   "computrabajo", "bumeran", "zonajobs", "freelancer", "emagister", "fulltv",
                   "demotores", "autocosmos", "paginasamarillas", "guiaoleo", "cuspide"]

# secciones de los sitios que tampoco son prosa (listados, avisos, horoscopo, etc)
URLS_BASURA = ["/tag/", "/tags/", "/categoria/", "/category/", "/autor/", "/author/", "/page/",
               "/search", "/buscar", "/login", "/registro", "/carrito", "/producto", "/clasificados",
               "/funebres", "/necrologicas", "/farmacias", "/horoscopo", "/quiniela", "/loteria",
               "/cotizacion", "/clima/", "/foro/", "/forum/"]

# frases tipicas de menus, avisos y pie de pagina
PATRON_BOILERPLATE = re.compile(
    r"iniciar sesi|registrate|reg[ií]strese|cookies|carrito|env[ií]o gratis|cuotas sin inter|"
    r"suscrib|newsletter|todos los derechos|copyright|leer m[aá]s|ver m[aá]s|compart[ií]|"
    r"haga clic|hac[eé] clic|click|whatsapp|descarg[aá]|seguinos|facebook|twitter|instagram|"
    r"publicado por|posted by|comentarios|stock")


def es_parrafo_basura(p):
    texto = p.lower()
    if "http" in texto or "www." in texto or "@" in texto:
        return True
    if re.search(r"\$ ?\d|u\$s|usd ?\d", texto):
        return True  # precios
    digitos = sum(1 for c in texto if c.isdigit())
    if digitos > 0.2 * len(texto.replace(" ", "")):
        return True  # tablas, telefonos, horarios
    return PATRON_BOILERPLATE.search(texto) is not None


def es_pagina_basura(dominio, url):
    for d in DOMINIOS_BASURA:
        if d in dominio:
            return True
    url = url.lower()
    for u in URLS_BASURA:
        if u in url:
            return True
    return False


def leer_mc4(fuente):
    filtrar = fuente.get("filtro_basura", False)
    for path in sorted(glob.glob(os.path.join(fuente["ruta"], fuente["patron"]))):
        for linea in gzip.open(path, "rt", encoding="utf-8"):
            d = json.loads(linea)
            if filtrar and es_pagina_basura(d["dominio"], d["url"]):
                continue
            parrafos = [p for p in d["text"].split("\n") if filtro_estricto(p)]
            if filtrar:
                limpios = [p for p in parrafos if not es_parrafo_basura(p)]
                # si mas de la mitad de los parrafos eran basura, la pagina entera lo es
                if len(limpios) < 0.5 * len(parrafos):
                    continue
                parrafos = limpios
                if sum(contar_palabras(p) for p in parrafos) < 30:
                    continue
            yield nuevo_doc(d["url"], parrafos, obra=d["dominio"],
                            anio=buscar_anio(d.get("timestamp", "")), url=d["url"])


def leer_lineas(fuente, rng, lineas_por_doc=40, lineas_por_parrafo=5, tam_trozo=2 ** 20):
    # Corpus de una oracion por linea sin limites de documento (large_spanish_corpus).
    # Partimos el archivo en trozos de 1 MB y los recorremos en orden aleatorio, asi si la
    # fuente tiene tope de palabras la muestra no sale toda del principio del archivo.
    # De cada trozo se leen todas las lineas y se arman documentos de 40 lineas. Todos los
    # documentos de un mismo trozo tienen el mismo grupo: son lineas seguidas y seguramente
    # vienen del mismo texto original, asi que no tienen que quedar en splits distintos.
    filtro = FILTROS[fuente.get("filtro", "prosa")]
    tam = os.path.getsize(fuente["ruta"])
    n_trozos = max(1, tam // tam_trozo)
    trozos = list(range(n_trozos))
    rng.shuffle(trozos)

    archivo = open(fuente["ruta"], "rb")
    for k in trozos:
        inicio = k * tam_trozo
        fin = inicio + tam_trozo
        if k == n_trozos - 1:
            fin = tam  # el ultimo trozo llega hasta el final del archivo
        archivo.seek(inicio)
        if k > 0:
            archivo.readline()  # la primera linea quedo cortada, es del trozo anterior

        lineas = []
        while archivo.tell() <= fin:
            crudo = archivo.readline()
            if not crudo:
                break
            linea = crudo.decode("utf-8", "replace").strip()
            if filtro(linea):
                lineas.append(linea)

        for d in range(0, len(lineas), lineas_por_doc):
            lineas_doc = lineas[d:d + lineas_por_doc]
            parrafos = []
            for i in range(0, len(lineas_doc), lineas_por_parrafo):
                parrafos.append(" ".join(lineas_doc[i:i + lineas_por_parrafo]))
            yield nuevo_doc(fuente["nombre"] + "@" + str(k), parrafos, parrafos_reales=False)
    archivo.close()


def leer_texto_con_encoding(path):
    # los .srt vienen algunos en utf-8 y otros en cp1252
    crudo = open(path, "rb").read()
    try:
        return crudo.decode("utf-8-sig")
    except UnicodeDecodeError:
        pass
    try:
        return crudo.decode("cp1252")
    except UnicodeDecodeError:
        return crudo.decode("latin-1")


def nombre_pelicula(nombre_archivo):
    # "El.secreto.de.sus.ojos.2009.DVDRip..." -> "El secreto de sus ojos"
    n = nombre_archivo.replace("ES Sordomudos ", "").replace(".", " ").replace("_", " ")
    n = re.split(r"\[|\(|\b(?:19|20)\d\d\b|1080p|720p|2160p|DVDRip|WEB|spanish", n, flags=re.I)[0]
    n = " ".join(n.split())
    if n == "":
        return nombre_archivo
    return n


def a_segundos(h, m, s, ms):
    return int(h) * 3600 + int(m) * 60 + int(s) + int(ms) / 1000


def leer_srt(fuente, pausa_parrafo=2.5, max_subs_por_parrafo=15):
    # Cada bloque del .srt es: numero, tiempos, texto. Sacamos numeros, tiempos, etiquetas
    # (<i>, {\an8}) y acotaciones ([risas], (música)). Si entre dos subtitulos hay una pausa
    # larga lo tomamos como cambio de escena y empezamos otro parrafo.
    patron_tiempo = r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)"
    patron_etiquetas = r"<[^>]+>|\{[^}]*\}|\[[^\]]*\]|\([^)]*\)|♪"

    for path in sorted(glob.glob(os.path.join(fuente["ruta"], "*.srt"))):
        nombre = os.path.basename(path)[:-4]
        parrafos = []
        actual = []
        fin_anterior = 0
        for bloque in re.split(r"\r?\n\s*\r?\n", leer_texto_con_encoding(path)):
            lineas = [l.strip() for l in bloque.strip().splitlines()]
            pos_tiempo = None
            for i in range(len(lineas)):
                if re.search(patron_tiempo, lineas[i]):
                    pos_tiempo = i
                    break
            if pos_tiempo is None:
                continue

            t = re.search(patron_tiempo, lineas[pos_tiempo]).groups()
            inicio = a_segundos(t[0], t[1], t[2], t[3])
            fin = a_segundos(t[4], t[5], t[6], t[7])
            texto = " ".join(re.sub(patron_etiquetas, " ", l) for l in lineas[pos_tiempo + 1:])
            texto = " ".join(texto.split())
            if not filtro_subtitulos(texto):
                continue

            if len(actual) > 0:
                if inicio - fin_anterior > pausa_parrafo or len(actual) >= max_subs_por_parrafo:
                    parrafos.append(" ".join(actual))
                    actual = []
            actual.append(texto)
            fin_anterior = fin
        if len(actual) > 0:
            parrafos.append(" ".join(actual))
        yield nuevo_doc(nombre, parrafos, obra=nombre_pelicula(nombre), anio=buscar_anio(nombre))


def leer_catalogo_gutenberg(path):
    # pg_catalog.csv de gutenberg.org: id -> (titulo, autor, anio de muerte del autor)
    import csv
    catalogo = {}
    with open(path, encoding="utf-8") as f:
        for fila in csv.DictReader(f):
            autor = fila["Authors"].split(";")[0].strip()
            m = re.search(r"(\d{4})\??\s*-\s*(\d{4})", autor)
            muerte = None
            if m:
                muerte = int(m.group(2))
            catalogo[fila["Text#"]] = (fila["Title"], autor, muerte)
    return catalogo


def es_dominio_publico_ar(autor, muerte):
    # en Argentina una obra es de dominio publico 70 anios despues de la muerte del autor
    if muerte is not None:
        return muerte <= 1955
    return autor.lower().startswith(("anonymous", "anónimo", "anonimo"))


def parrafos_gutenberg(texto):
    # saca el encabezado y la licencia de Gutenberg si estan, las notas del transcriptor,
    # las ilustraciones y los _ de las cursivas, y une las lineas cortadas de cada parrafo
    # los archivos vienen con distintos fines de linea (\r\n, \r solo, y hasta \r\r\n)
    texto = texto.replace("\r\r\n", "\n").replace("\r\n", "\n").replace("\r", "\n")
    desde = 0
    hasta = len(texto)
    inicio = re.search(r"\*\*\* ?START OF (THE|THIS) PROJECT GUTENBERG.*?\*\*\*", texto)
    fin = re.search(r"\*\*\* ?END OF (THE|THIS) PROJECT GUTENBERG", texto)
    if inicio:
        desde = inicio.end()
    if fin:
        hasta = fin.start()
    texto = texto[desde:hasta]
    texto = re.sub(r"\[(Ilustración|Illustration|Nota)[^\]]*\]", "", texto, flags=re.I)
    texto = texto.replace("_", "")

    parrafos = []
    for p in re.split(r"\n\s*\n", texto):
        if es_verso(p):
            continue
        p = " ".join(p.split())
        if re.search(r"Produced by|pgdp\.net|Distributed Proofread|transcriptor|Gutenberg", p, re.I):
            continue
        if filtro_prosa(p):
            parrafos.append(p)
    return parrafos


def es_verso(parrafo):
    # una estrofa: varias lineas cortas que casi todas empiezan con mayuscula.
    # En verso cada linea va con mayuscula aunque siga la oracion, asi que no nos sirve.
    lineas = [l.strip() for l in parrafo.split("\n") if l.strip() != ""]
    if len(lineas) < 3:
        return False
    cortas = [l for l in lineas if len(l) < 60]
    con_mayuscula = [l for l in lineas if l.lstrip("¿¡«\"'—-([").strip()[:1].isupper()]
    return len(cortas) >= 0.8 * len(lineas) and len(con_mayuscula) >= 0.7 * len(lineas)


def leer_gutenberg_txt(fuente):
    # carpeta con archivos ID.txt (ej: 64974.txt). Solo entran los de dominio publico en AR.
    catalogo = leer_catalogo_gutenberg(fuente["catalogo"])
    excluir = set(str(i) for i in fuente.get("excluir_ids", []))
    for path in sorted(glob.glob(os.path.join(fuente["ruta"], "*.txt"))):
        gid = os.path.basename(path)[:-4]
        if gid in excluir or gid not in catalogo:
            continue
        titulo, autor, muerte = catalogo[gid]
        if not es_dominio_publico_ar(autor, muerte):
            continue
        # newline="" para que python no convierta los \r por su cuenta (lo hace parrafos_gutenberg)
        texto = open(path, encoding="utf-8", errors="replace", newline="").read()
        yield nuevo_doc(gid, parrafos_gutenberg(texto), obra=titulo, autor=autor,
                        url="https://www.gutenberg.org/ebooks/" + gid)


def leer_gutenberg_parquet(fuente, rng):
    # el dataset manu/project_gutenberg (split es) de Hugging Face, que usaba el notebook.
    # Tiene muchos libros de España y del Siglo de Oro: con muerte_desde nos quedamos con
    # autores modernos (ortografia y puntuacion actuales). Los libros van en orden aleatorio
    # para que el tope de palabras no se quede siempre con los mismos.
    import pyarrow.parquet as pq
    catalogo = leer_catalogo_gutenberg(fuente["catalogo"])
    excluir = set(str(i) for i in fuente.get("excluir_ids", []))
    muerte_desde = fuente.get("muerte_desde", 0)
    tabla = pq.read_table(fuente["ruta"], columns=["id", "text"])
    ids = tabla.column("id").to_pylist()

    elegidos = []
    vistos = set()
    for i in range(len(ids)):
        gid = ids[i].split("-")[0]  # viene como "15421-8"
        if gid in vistos or gid in excluir or gid not in catalogo:
            continue
        vistos.add(gid)
        titulo, autor, muerte = catalogo[gid]
        if not es_dominio_publico_ar(autor, muerte):
            continue
        if muerte is not None and muerte < muerte_desde:
            continue
        elegidos.append(i)
    rng.shuffle(elegidos)

    for i in elegidos:
        gid = ids[i].split("-")[0]
        titulo, autor, muerte = catalogo[gid]
        texto = tabla.column("text")[i].as_py()
        yield nuevo_doc(gid, parrafos_gutenberg(texto), obra=titulo, autor=autor,
                        url="https://www.gutenberg.org/ebooks/" + gid)


def leer_oraciones_sueltas(fuente, rng, oraciones_por_doc=5):
    # Tatoeba: oraciones independientes, una por linea. Las mezclamos y las juntamos de a 5
    # para que haya instancias con mas de una oracion.
    lineas = []
    for l in open(fuente["ruta"], encoding="utf-8"):
        l = l.strip()
        if len(l.split()) >= 2 and tiene_minuscula(l):
            lineas.append(l)
    rng.shuffle(lineas)
    for i in range(0, len(lineas), oraciones_por_doc):
        parrafo = " ".join(lineas[i:i + oraciones_por_doc])
        yield nuevo_doc(fuente["nombre"] + "@" + str(i), [parrafo], parrafos_reales=False)


def leer_wiki_jsonl(fuente):
    # un articulo por linea: {"title": ..., "text": ...}
    for linea in open(fuente["ruta"], encoding="utf-8"):
        d = json.loads(linea)
        parrafos = [p for p in d["text"].split("\n") if filtro_estricto(p)]
        yield nuevo_doc(d["title"], parrafos, obra=d["title"])


LECTORES = {"libros": leer_libros, "taquigrafica": leer_taquigrafica, "discursos": leer_discursos,
            "noticias_gob": leer_noticias_gob, "mc4": leer_mc4, "lineas": leer_lineas,
            "srt": leer_srt, "gutenberg_txt": leer_gutenberg_txt,
            "gutenberg_parquet": leer_gutenberg_parquet, "oraciones_sueltas": leer_oraciones_sueltas,
            "wiki_jsonl": leer_wiki_jsonl}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="corpus/config.yaml")
    ap.add_argument("--solo", nargs="*", help="procesar solo estas fuentes")
    ap.add_argument("--escala", type=float, default=1.0,
                    help="multiplica los max_palabras (0.01 para probar rapido)")
    ap.add_argument("--salida", help="carpeta de salida (pisa la de la config)")
    ap.add_argument("--sin-topes", action="store_true",
                    help="ignora los max_palabras y toma todo lo que hay en cada fuente")
    args = ap.parse_args()

    config = yaml.safe_load(open(args.config, encoding="utf-8"))
    if args.salida:
        config["salida"] = args.salida
    os.makedirs(config["salida"], exist_ok=True)
    rng = random.Random(config["semilla"])

    vistos = set()  # para sacar parrafos repetidos entre todas las fuentes
    resumen = []
    salida = gzip.open(os.path.join(config["salida"], "documentos.jsonl.gz"), "wt", encoding="utf-8")
    # tipo y grupo de cada documento, para que construir.py no tenga que leer todo dos veces
    salida_grupos = open(os.path.join(config["salida"], "grupos.tsv"), "w", encoding="utf-8")

    for fuente in config["fuentes"]:
        if args.solo and fuente["nombre"] not in args.solo:
            continue
        fuente = dict(fuente)
        ruta = fuente["ruta"]
        for raiz in config["raices"]:
            ruta = ruta.replace("{" + raiz + "}", config["raices"][raiz])
        fuente["ruta"] = os.path.normpath(ruta)
        tope = fuente.get("max_palabras")
        if tope is not None:
            tope = int(tope * args.escala)
        if args.sin_topes and tope != 0:
            tope = None

        info = {"nombre": fuente["nombre"], "tipo": fuente["tipo"], "licencia": fuente["licencia"],
                "origen": fuente["origen"], "ruta": fuente["ruta"],
                "max_palabras": fuente.get("max_palabras"),
                "documentos": 0, "parrafos": 0, "palabras": 0, "parrafos_duplicados": 0}

        if tope == 0:
            info["omitida"] = "max_palabras=0"
        elif not os.path.exists(fuente["ruta"]):
            info["omitida"] = "no existe la ruta"
        if "omitida" in info:
            print(fuente["nombre"], "omitida:", info["omitida"])
            resumen.append(info)
            continue

        for clave in ["catalogo"]:
            if clave in fuente:
                ruta = fuente[clave]
                for raiz in config["raices"]:
                    ruta = ruta.replace("{" + raiz + "}", config["raices"][raiz])
                fuente[clave] = os.path.normpath(ruta)

        lector = LECTORES[fuente["lector"]]
        if fuente["lector"] in ["lineas", "oraciones_sueltas", "gutenberg_parquet"]:
            documentos = lector(fuente, rng)
        else:
            documentos = lector(fuente)

        for doc in documentos:
            parrafos = []
            for p in doc["parrafos"]:
                # comparamos solo las palabras, sin mayusculas ni puntuacion: dos parrafos que
                # difieren en una coma o una comilla son el mismo input para el modelo
                clave = " ".join(re.findall(r"\w+", p.lower()))
                h = hashlib.blake2b(clave.encode(), digest_size=8).digest()
                if h in vistos:
                    info["parrafos_duplicados"] += 1
                    continue
                vistos.add(h)
                parrafos.append(p)
            if len(parrafos) == 0:
                continue

            doc["parrafos"] = parrafos
            doc["fuente"] = fuente["nombre"]
            doc["tipo"] = fuente["tipo"]
            doc["licencia"] = fuente["licencia"]
            doc["origen"] = fuente["origen"]
            doc["rioplatense"] = fuente.get("rioplatense", False)
            doc["doc_id"] = fuente["nombre"] + ":" + str(info["documentos"])
            # sin tabs ni saltos de linea, asi no rompe grupos.tsv
            grupo = " ".join(doc["grupo"].split())
            doc["grupo"] = fuente["nombre"] + ":" + grupo
            salida.write(json.dumps(doc, ensure_ascii=False) + "\n")
            salida_grupos.write(doc["tipo"] + "\t" + doc["grupo"] + "\n")

            info["documentos"] += 1
            info["parrafos"] += len(parrafos)
            info["palabras"] += sum(contar_palabras(p) for p in parrafos)
            if info["documentos"] % 100000 == 0:
                print("  ", fuente["nombre"], info["documentos"], "docs,", info["palabras"], "palabras...", flush=True)
            if tope is not None and info["palabras"] >= tope:
                break

        print(fuente["nombre"], info["documentos"], "docs,", info["palabras"], "palabras,",
              info["parrafos_duplicados"], "parrafos duplicados", flush=True)
        resumen.append(info)

    salida.close()
    salida_grupos.close()
    with open(os.path.join(config["salida"], "fuentes.json"), "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
