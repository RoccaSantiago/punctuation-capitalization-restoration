import gzip
import json
import numpy as np
import torch

def cargar_instancias(path):
    # Las instancias ya vienen cortadas (corpus/desarrollo.py), una por linea
    instancias = []
    for linea in gzip.open(path, "rt", encoding = "utf-8"):
        instancia = json.loads(linea)
        palabra = np.array(instancia["palabra"], dtype=np.int64)
        cambia = palabra[1:] != palabra[:-1]
        instancias.append({
            "token_ids" : np.array(instancia["token_ids"], dtype=np.int64),
            "y_ini" : np.array(instancia["y_ini"], dtype=np.int64), #NO TOCAR EL DTYPE SI NO SE ROMPE TODO NO SE QUE ONDA
            "y_fin" : np.array(instancia["y_fin"], dtype=np.int64),
            "y_cap" : np.array(instancia["y_cap"], dtype=np.int64),
            "es_primero" : np.concatenate([[True], cambia]),
            "es_ultimo" : np.concatenate([cambia, [True]]),
        })
    return instancias

def armar_batch(instancias, dispositivo):
    B = len(instancias)
    T = max(len(instancia["token_ids"]) for instancia in instancias)

    batch = {"largos" : torch.zeros(B, dtype = torch.long)} #Lo mimso que el int64 no tocar el dtype
    for campo in ["token_ids", "y_ini", "y_fin", "y_cap"]:
        batch[campo] = torch.zeros(B, T, dtype = torch.long)
    for campo in ["es_primero", "es_ultimo"]:
        batch[campo] = torch.zeros(B, T, dtype = torch.bool)

    for b in range(B):
        n = len(instancias[b]["token_ids"])
        batch["largos"][b] = n
        for campo in ["token_ids", "y_ini", "y_fin", "y_cap", "es_primero", "es_ultimo"]:
            valores = torch.from_numpy(instancias[b][campo])
            batch[campo][b, :n] = valores

    batch["mascara"] = torch.zeros(B, T, dtype = torch.bool)
    for b in range(B):
        n = batch["largos"][b]
        batch["mascara"][b,:n] = True

    for campo in batch:
        if campo != "largos":
            batch[campo] = batch[campo].to(dispositivo)

    return batch #TE DETESTO MASCARAS SI TE ENCUENTRO ALGUN DIA TE MATO

def batches(instancias, tam_batch, dispositivo, rng = None):
    # instancias puede ser una lista (asi las usa bert.py), o todas las instancias ya armadas en
    # un solo batch gigante en la GPU (asi las usan las RNN: el padding se hace una sola vez)
    if isinstance(instancias, dict):
        yield from batches_armados(instancias, tam_batch, rng)
        return
    orden = list(range(len(instancias)))
    if rng is not None:
        rng.shuffle(orden)
    for i in range(0, len(orden), tam_batch):
        grupo = [instancias[j] for j in orden[i:i + tam_batch]]
        yield armar_batch(grupo, dispositivo) # Me estaba tardando mucho y Claudio me dijo que una posibilidad es porque estaba usando un return en vez de yield funny lo que uno se entera de este lenguaje aguante haskell

def batches_armados(todo, tam_batch, rng = None):
    # Batches de instancias de largo parecido, asi la LSTM no recorre padding de mas.
    # Cada batch junta mas o menos los mismos tokens (tam_batch * largo medio): muchas instancias
    # si son cortas, pocas si son largas. Asi cada token pesa lo mismo en la loss.
    # Sin rng (para evaluar) van en el orden del archivo, de a tam_batch.
    largos = todo["largos"].tolist()
    n = len(largos)
    if rng is None:
        grupos = [list(range(i, min(i + tam_batch, n))) for i in range(0, n, tam_batch)]
    else:
        # ordenadas por largo, con un poco de ruido para que los batches cambien en cada epoca
        ruido = [rng.random() for _ in largos]
        orden = sorted(range(n), key = lambda i: largos[i] + ruido[i])
        tope = tam_batch * sum(largos) / n
        grupos = []
        actual = []
        tokens = 0
        for i in orden:
            actual.append(i)
            tokens += largos[i]
            if tokens >= tope:
                grupos.append(actual)
                actual = []
                tokens = 0
        if len(actual) > 0:
            grupos.append(actual)
        rng.shuffle(grupos)

    dispositivo = todo["token_ids"].device
    for grupo in grupos:
        filas = torch.tensor(grupo)
        largos_grupo = todo["largos"][filas]
        T = int(largos_grupo.max()) # recortamos el padding que sobra en este batch
        filas = filas.to(dispositivo)
        batch = {"largos": largos_grupo}
        for campo in todo:
            if campo != "largos":
                batch[campo] = todo[campo][filas, :T]
        yield batch
