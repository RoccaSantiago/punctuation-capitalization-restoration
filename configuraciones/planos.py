# Train completo (~2.150 M de tokens) no entra en la memoria. Por eso esta repartido en 86 bloques
# (corpus/bloques.py) y cada bloque se corta una sola vez en instancias (una oracion por instancia,
# etiquetas corregidas) y se guarda como arreglos de numpy (.npz): todos los tokens de todas las
# instancias uno atras del otro, mas el largo de cada instancia. Leer el .npz tarda un segundo;
# volver a cortar el bloque, un par de minutos.
#
# Para entrenar, el bloque entero va a la GPU y cada batch se arma ahi, eligiendo posiciones.
#
# Armar los .npz (se puede repartir en varios procesos: el proceso k de n arma los bloques k, k + n, ...):
#   python planos.py 0 3
#   python planos.py 1 3
#   python planos.py 2 3
import glob
import os
from array import array
import sys

import numpy as np
import torch

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import BLOQUES, PLANOS
from corpus.segmentar import iterar_instancias
from corpus.corregir import corrector

CAMPOS = ["token_ids", "y_ini", "y_fin", "y_cap", "es_primero", "es_ultimo"]


def armar_plano(path_bloque, path_npz, corregir):
    # array guarda 4 bytes por id y 1 por etiqueta: con listas de Python un bloque ocupa mas de 1 GB
    token_ids, largos = array("i"), array("i")
    y_ini, y_fin, y_cap, primero, ultimo = array("b"), array("b"), array("b"), array("b"), array("b")
    for inst in iterar_instancias(path_bloque, "oracion", transformar = corregir):
        p = inst["palabra"]
        n = len(p)
        token_ids.extend(inst["token_ids"])
        y_ini.extend(inst["y_ini"])
        y_fin.extend(inst["y_fin"])
        y_cap.extend(inst["y_cap"])
        primero.extend([1] + [p[t] != p[t - 1] for t in range(1, n)])
        ultimo.extend([p[t] != p[t + 1] for t in range(n - 1)] + [1])
        largos.append(n)
    np.savez(path_npz, token_ids = np.array(token_ids, dtype = np.int32), y_ini = np.array(y_ini, dtype = np.int8),
             y_fin = np.array(y_fin, dtype = np.int8), y_cap = np.array(y_cap, dtype = np.int8),
             es_primero = np.array(primero, dtype = np.bool_), es_ultimo = np.array(ultimo, dtype = np.bool_),
             largos = np.array(largos, dtype = np.int32))
    return len(largos), len(token_ids)


def cargar_plano(path_npz, dispositivo):
    """El bloque entero a la GPU. Los largos quedan tambien en numpy para armar los batches."""
    d = np.load(path_npz)
    largos = d["largos"].astype(np.int64)
    plano = {}
    for campo in CAMPOS:
        plano[campo] = torch.from_numpy(d[campo]).to(dispositivo)
    plano["largos_np"] = largos
    plano["largos"] = torch.from_numpy(largos).to(dispositivo)
    # donde empieza cada instancia en el arreglo de tokens
    plano["inicios"] = torch.from_numpy(np.concatenate([[0], np.cumsum(largos)[:-1]])).to(dispositivo)
    return plano


def batches_planos(plano, tam_batch, rng):
    """Lo mismo que batches_armados (cargar_instancias.py): instancias de largo parecido y mas o
    menos los mismos tokens en cada batch, en orden al azar."""
    largos = plano["largos_np"]
    n = len(largos)
    dispositivo = plano["token_ids"].device
    total = plano["token_ids"].shape[0]

    # ordenadas por largo (con ruido) y cortadas cada tam_batch * largo medio tokens
    ruido = np.random.default_rng(rng.randrange(2 ** 31)).random(n)
    orden = np.argsort(largos + ruido)
    acumulado = np.cumsum(largos[orden])
    tope = tam_batch * largos.mean()
    grupo = (acumulado - 1) // tope                       # a que batch va cada instancia
    cortes = np.concatenate([[0], np.flatnonzero(np.diff(grupo)) + 1, [n]])
    orden_t = torch.from_numpy(orden).to(dispositivo)
    posiciones = torch.arange(int(largos.max()), device = dispositivo)

    indices = list(range(len(cortes) - 1))
    rng.shuffle(indices)
    for i in indices:
        filas = orden_t[cortes[i]:cortes[i + 1]]
        L = plano["largos"][filas]
        T = int(L.max())
        mascara = posiciones[:T].unsqueeze(0) < L.unsqueeze(1)
        # la posicion en el arreglo de tokens de cada (instancia, t)
        donde = (plano["inicios"][filas].unsqueeze(1) + posiciones[:T].unsqueeze(0)).clamp_(max = total - 1)
        batch = {"largos": L.cpu(), "mascara": mascara}
        for campo in ["token_ids", "y_ini", "y_fin", "y_cap"]:
            batch[campo] = plano[campo][donde].long() * mascara   # fuera de la instancia queda en 0, como el padding
        for campo in ["es_primero", "es_ultimo"]:
            batch[campo] = plano[campo][donde] & mascara
        yield batch


def main():
    k, n = int(sys.argv[1]), int(sys.argv[2])
    corregir = corrector()
    os.makedirs(PLANOS, exist_ok = True)
    bloques = sorted(glob.glob(os.path.join(BLOQUES, "bloque_*.jsonl.gz")))
    for i, path in enumerate(bloques):
        if i % n != k:
            continue
        path_npz = os.path.join(PLANOS, os.path.basename(path).replace(".jsonl.gz", ".npz"))
        if os.path.exists(path_npz):
            continue
        instancias, tokens = armar_plano(path, path_npz, corregir)
        print(f"{os.path.basename(path_npz)}: {instancias} instancias, {tokens / 1e6:.1f} M tokens", flush = True)


if __name__ == "__main__":
    main()
