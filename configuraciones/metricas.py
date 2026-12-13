import numpy as np
import torch

from cargar_instancias import batches
from perdidas import loss_tri

# Las metricas del TP: F1 macro de cada tarea, contado por palabra.
#   ¿        -> se mira el primer token de cada palabra
#   , . ?    -> se mira el ultimo token de cada palabra
#   cap      -> se mira el primer token de cada palabra
# Se decide con argmax (para el ¿, sigmoide > 0,5).

CLASES = {
    "ini": ["nada", "¿"],
    "fin": ["nada", ",", ".", "?"],
    "cap": ["0", "1", "2", "3"],
}


def agregar(matriz, real, pred):
    """Suma los pares (real, predicho) a la matriz de confusion (filas = real, columnas = predicho)."""
    n = len(matriz)
    indices = (real * n + pred).cpu().numpy()
    matriz += np.bincount(indices, minlength=n * n).reshape(n, n)


def f1_por_clase(matriz):
    f1 = []
    for c in range(len(matriz)):
        tp = matriz[c, c]
        fp = matriz[:, c].sum() - tp
        fn = matriz[c, :].sum() - tp
        if 2 * tp + fp + fn == 0:
            f1.append(None) # la clase no aparece ni se predice: no entra en el promedio
        else:
            f1.append(float(2 * tp / (2 * tp + fp + fn)))
    return f1


def f1_macro(matriz):
    valores = [f for f in f1_por_clase(matriz) if f is not None]
    return sum(valores) / len(valores)


def resumir(confusion):
    """F1 macro por tarea, F1 promedio, F1 por clase y matrices de confusion."""
    resultado = {}
    for tarea in CLASES:
        resultado["f1_" + tarea] = f1_macro(confusion[tarea])
    resultado["f1_promedio"] = (resultado["f1_ini"] + resultado["f1_fin"] + resultado["f1_cap"]) / 3
    for tarea in CLASES:
        resultado["f1_clases_" + tarea] = dict(zip(CLASES[tarea], f1_por_clase(confusion[tarea])))
        resultado["confusion_" + tarea] = confusion[tarea].tolist()
    return resultado


def matrices_vacias():
    confusion = {}
    for tarea in CLASES:
        n = len(CLASES[tarea])
        confusion[tarea] = np.zeros((n, n), dtype=np.int64)
    return confusion


def evaluar(modelo, instancias, tam_batch, dispositivo):
    """Una sola pasada por las instancias: loss y metricas."""
    modelo.eval()
    total = 0.0
    cantidad = 0
    confusion = matrices_vacias()

    with torch.no_grad():
        for b in batches(instancias, tam_batch, dispositivo):
            with torch.autocast(device_type = "cuda", dtype = torch.float16, enabled = dispositivo == "cuda"):
                salida = modelo(b["token_ids"], b["largos"])
                loss = loss_tri(salida, b)
            z_ini, z_fin, z_cap = salida
            total += loss.item()
            cantidad += 1

            ini = (z_ini > 0).long() # sigmoide > 0.5
            fin = z_fin.argmax(-1)
            cap = z_cap.argmax(-1)
            primeros = b["mascara"] & b["es_primero"]
            ultimos = b["mascara"] & b["es_ultimo"]
            agregar(confusion["ini"], b["y_ini"][primeros], ini[primeros])
            agregar(confusion["fin"], b["y_fin"][ultimos], fin[ultimos])
            agregar(confusion["cap"], b["y_cap"][primeros], cap[primeros])

    resultado = {"loss": total / cantidad}
    resultado.update(resumir(confusion))
    return resultado
