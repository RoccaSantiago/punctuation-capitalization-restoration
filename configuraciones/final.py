# Entrenamiento final: una de las dos configuraciones de FINALES (config.py) con todo train.
#
# Train esta en 86 bloques planos (planos.py). Se recorren en orden al azar, una pasada atras de
# la otra, hasta llegar a la cantidad de bloques de la config. Despues de cada bloque se evalua en
# val y el modelo de menor loss queda en mejor.pt.
# Si se corta (se apaga la PC), al volver a correrlo sigue desde el ultimo bloque terminado.
#
# Uso (las dos a la vez, cada una en su proceso):
#   python final.py uni
#   python final.py bi
import glob
import json
import os
import random
import sys
import time

import torch

from config import FINALES, PLANOS, PARTICIONES, EMBEDDINGS, CARPETA_FINAL
from cargar_instancias import cargar_instancias, armar_batch
from planos import cargar_plano, batches_planos
from RNN import RNN
from perdidas import calcular_loss
from metricas import evaluar
from entrenar import sin_embedding


def entrenar_final(config, planos, path_val, pesos_bert, carpeta_salida, dispositivo):
    torch.manual_seed(config["semilla"])
    os.makedirs(carpeta_salida, exist_ok = True)

    modelo = RNN(pesos_bert, config["capas"], desfasaje = config["desfasaje"], dropout = config["dropout"], bidireccional = config["bidireccional"]).to(dispositivo)
    entrenables = [p for p in modelo.parameters() if p.requires_grad]
    optimizador = torch.optim.Adam(entrenables, lr = config["lr"])
    usar_amp = dispositivo == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled = usar_amp)

    val = armar_batch(cargar_instancias(path_val), dispositivo)

    bloque = 0          # cuantos bloques ya se entrenaron
    mejor = float("inf")
    mejores_metricas = None
    historia = []
    minutos_previos = 0.0

    # si se corto, se sigue desde el ultimo bloque terminado
    path_ultimo = os.path.join(carpeta_salida, "ultimo.pt")
    if os.path.exists(path_ultimo):
        e = torch.load(path_ultimo, weights_only = False)
        modelo.load_state_dict(e["modelo"], strict = False) # strict = False porque no tiene el embedding
        optimizador.load_state_dict(e["optimizador"])
        scaler.load_state_dict(e["scaler"])
        bloque, mejor, mejores_metricas = e["bloque"], e["mejor"], e["mejores_metricas"]
        historia, minutos_previos = e["historia"], e["minutos"]
        print(f"sigo desde el bloque {bloque + 1}", flush = True)

    inicio = time.time()
    while bloque < config["bloques"]:
        # cada pasada recorre los bloques en otro orden (depende de la semilla y de la pasada)
        pasada = bloque // len(planos)
        j = bloque % len(planos)
        orden = list(range(len(planos)))
        random.Random(config["semilla"] + 1000 * pasada).shuffle(orden)

        plano = cargar_plano(planos[orden[j]], dispositivo)
        rng = random.Random(config["semilla"] + 1000 * pasada + j)
        modelo.train()
        suma, cantidad = 0.0, 0
        for b in batches_planos(plano, config["batch"], rng):
            with torch.autocast(device_type = "cuda", dtype = torch.float16, enabled = usar_amp):
                loss = calcular_loss(modelo, b)
            optimizador.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizador)
            torch.nn.utils.clip_grad_norm_(entrenables, config["clip"])
            scaler.step(optimizador)
            scaler.update()
            suma += loss.item()
            cantidad += 1
        del plano
        torch.cuda.empty_cache()
        bloque += 1

        metricas = evaluar(modelo, val, 512, dispositivo)
        minutos = minutos_previos + (time.time() - inicio) / 60
        historia.append({"bloque": bloque, "pasada": pasada + 1, "train": suma / cantidad, "val": metricas["loss"], "minutos": minutos,
                         "f1_ini": metricas["f1_ini"], "f1_fin": metricas["f1_fin"], "f1_cap": metricas["f1_cap"]})
        print(f"===== bloque {bloque}/{config['bloques']} (pasada {pasada + 1}): train {suma / cantidad:.4f}  val {metricas['loss']:.4f}  "
              f"F1 ¿ {metricas['f1_ini']:.3f}  , . ? {metricas['f1_fin']:.3f}  cap {metricas['f1_cap']:.3f}  ({minutos:.1f} min)", flush = True)

        if metricas["loss"] < mejor:
            mejor = metricas["loss"]
            mejores_metricas = metricas
            torch.save(sin_embedding(modelo), os.path.join(carpeta_salida, "mejor.pt"))

        # la bi divergio en el bloque 244: se vuelve a su mejor modelo con un optimizador nuevo y un lr mas bajo
        reinicio = config.get("reinicio")
        if reinicio is not None and bloque == reinicio["bloque"]:
            modelo.load_state_dict(torch.load(os.path.join(carpeta_salida, "mejor.pt")), strict = False)
            optimizador = torch.optim.Adam(entrenables, lr = reinicio["lr"])
            scaler = torch.amp.GradScaler("cuda", enabled = usar_amp)
            print(f"vuelvo a mejor.pt (val {mejor:.4f}) con lr {reinicio['lr']}", flush = True)

        torch.save({"modelo": sin_embedding(modelo), "optimizador": optimizador.state_dict(), "scaler": scaler.state_dict(),
                    "bloque": bloque, "mejor": mejor, "mejores_metricas": mejores_metricas, "historia": historia, "minutos": minutos}, path_ultimo)

    # metricas_val son las del mejor modelo (el que quedo guardado en mejor.pt)
    resultado = {"config": config, "mejor_val": mejor, "metricas_val": mejores_metricas, "historia": historia}
    with open(os.path.join(carpeta_salida, "resultado.json"), "w") as f:
        json.dump(resultado, f, indent = 2)
    return resultado


def main():
    direccion = sys.argv[1] # uni o bi
    config = FINALES[direccion]
    planos = sorted(glob.glob(os.path.join(PLANOS, "bloque_*.npz")))
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"===== {direccion}: {config['bloques']} bloques de {len(planos)} por pasada", flush = True)

    r = entrenar_final(config, planos, PARTICIONES["val"], torch.load(EMBEDDINGS), os.path.join(CARPETA_FINAL, direccion), dispositivo)
    m = r["metricas_val"]
    print(f"FIN {direccion}: F1 prom {m['f1_promedio']:.3f}  ¿ {m['f1_ini']:.3f}  , . ? {m['f1_fin']:.3f}  cap {m['f1_cap']:.3f}", flush = True)


if __name__ == "__main__":
    main()
