# Arregla una contradiccion del etiquetado sin tener que rehacer el corpus.
#
# etiquetado.py convierte ; … y ! en punto (MAPEO_SIGNOS). Pero despues de esos signos casi
# siempre sigue minuscula: medido en el texto original, despues de un ; viene minuscula entre el
# 65% y el 96% de las veces, despues de … entre el 24% y el 66%, y despues de un punto de verdad
# menos del 3%. Asi el modelo veia "punto" seguido de una palabra sin mayuscula (el 5,6% de los
# puntos en subtitulos y el 9,6% en textos editados), que contradice lo que tiene que aprender
# tanto para el punto como para la mayuscula.
#
# La correccion: un punto seguido de una palabra en minuscula pasa a ser coma, y deja de contar
# como fin de oracion (asi tampoco se cortan instancias ahi). Los numeros y simbolos no cuentan
# como "minuscula". Los ? seguidos de minuscula se dejan: en espaniol son correctos ("¿Que?, dijo").
#
# Se aplica al leer cada documento, antes de cortarlo en instancias:
#   corregir = corrector()
#   for inst in iterar_instancias(path, "oracion", transformar=corregir): ...
COMA = 1
PUNTO = 2


def corrector(nombre="bert-base-multilingual-cased"):
    """Devuelve la funcion doc -> doc que corrige las etiquetas (carga el vocabulario una sola vez)."""
    from transformers import BertTokenizerFast
    tok = BertTokenizerFast.from_pretrained(nombre)
    vocabulario = tok.convert_ids_to_tokens(list(range(tok.vocab_size)))
    empieza_con_letra = [v[:1].isalpha() for v in vocabulario]

    def corregir(doc):
        return corregir_doc(doc, empieza_con_letra)
    return corregir


def corregir_doc(doc, empieza_con_letra):
    palabra = doc["palabra"]
    ids = doc["token_ids"]
    y_fin = doc["y_fin"]
    y_cap = doc["y_cap"]
    sacar = set() # fines de oracion que dejan de serlo
    for t in range(len(palabra) - 1):
        # t es el ultimo token de una palabra con punto, y t + 1 el primero de la palabra que sigue
        if palabra[t + 1] != palabra[t] and y_fin[t] == PUNTO and y_cap[t + 1] == 0 and empieza_con_letra[ids[t + 1]]:
            y_fin[t] = COMA
            sacar.add(t + 1)
    if len(sacar) > 0:
        doc["oraciones"] = [o for o in doc["oraciones"] if o not in sacar]
    return doc
