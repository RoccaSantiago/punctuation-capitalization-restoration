import os
import random
import time
import torch
import json

from cargar_instancias import cargar_instancias, armar_batch, batches
from RNN import RNN

from perdidas import calcular_loss
from metricas import evaluar # loss de val + F1 por tarea en una sola pasada

def sin_embedding(modelo):
    # el embedding de BERT esta congelado: no hace falta guardarlo (son 500 MB)
    estado = {}
    for nombre, valor in modelo.state_dict().items():
        if not nombre.startswith("emb."):
            estado[nombre] = valor
    return estado

def entrenar(config, path_train, path_val, pesos_bert, carpeta_salida, dispositivo):
    torch.manual_seed(config["semilla"])
    rng = random.Random(config["semilla"])
    os.makedirs(carpeta_salida, exist_ok = True)

    modelo = RNN(pesos_bert, config["capas"], desfasaje = config["desfasaje"], dropout = config["dropout"], bidireccional=config["bidireccional"]).to(dispositivo)

    entrenables = [p for p in modelo.parameters() if p.requires_grad]
    optimizador = torch.optim.Adam(entrenables, lr = config["lr"])

    # precision mixta: en la 3060 hace las cuentas en float16 y va casi el doble de rapido (en cpu no hace nada)
    usar_amp = dispositivo == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled = usar_amp)

    # las instancias no cambian entre epocas: se arman una sola vez en la GPU
    train = armar_batch(cargar_instancias(path_train), dispositivo)
    val = armar_batch(cargar_instancias(path_val), dispositivo)

    mejor = float("inf")
    mejores_metricas = None
    sin_mejorar = 0
    historia = []
    inicio = time.time()

    for epoca in range(config["max_epocas"]):
        modelo.train()
        suma_train = 0.0
        cantidad = 0

        for b in batches(train, config["batch"], dispositivo, rng):
            with torch.autocast(device_type = "cuda", dtype = torch.float16, enabled = usar_amp):
                loss = calcular_loss(modelo, b)
            optimizador.zero_grad()

            scaler.scale(loss).backward() # escala la loss para que los gradientes en float16 no se redondeen a 0
            scaler.unscale_(optimizador) # y la desescala antes de recortar
            torch.nn.utils.clip_grad_norm_(entrenables, config["clip"]) #Claudio me recomiendo esto para que el gradiente no explote por los hiperparametros que le estamos poniendo

            scaler.step(optimizador)
            scaler.update()
            suma_train += loss.item()
            cantidad += 1

        loss_train = suma_train / cantidad
        metricas = evaluar(modelo, val, config["batch"], dispositivo)
        loss_val = metricas["loss"] # el early stopping es con la loss, el F1 es para mirar
        minutos = (time.time() - inicio) / 60

        #Verbose que me hizo el genio de Claudinho
        historia.append({"epoca": epoca + 1, "train": loss_train, "val": loss_val, "minutos": minutos,
                         "f1_ini": metricas["f1_ini"], "f1_fin": metricas["f1_fin"], "f1_cap": metricas["f1_cap"]})
        print(f"epoca {epoca + 1}: train {loss_train:.4f}  val {loss_val:.4f}  "
              f"F1 ¿ {metricas['f1_ini']:.3f}  , . ? {metricas['f1_fin']:.3f}  cap {metricas['f1_cap']:.3f}  ({minutos:.1f} min)", flush = True)

        # mejor.pt es el de menor loss en val
        if loss_val < mejor:
            mejor = loss_val
            mejores_metricas = metricas
            sin_mejorar = 0
            torch.save(sin_embedding(modelo), os.path.join(carpeta_salida, "mejor.pt"))
        else:
            sin_mejorar += 1

        if sin_mejorar >= config["paciencia"]:
            print("EARLY STOPPING!!!!")
            break

    # metricas_val son las del mejor modelo (el que quedo guardado en mejor.pt)
    resultado = {"config": config, "mejor_val": mejor, "metricas_val": mejores_metricas, "historia": historia}
    with open(os.path.join(carpeta_salida, "resultado.json"), "w") as f:
        json.dump(resultado, f, indent=2)
    return resultado
