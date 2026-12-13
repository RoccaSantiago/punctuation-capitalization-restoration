# Fine-tuning de BERT (bert-base-multilingual-cased) con la particion rioplatense, para sacar
# de ahi la matriz de embeddings de entrada ya ajustada (pesos_BERT_rioplatense.pt). Esa matriz
# es la que usan, congelada, las RNN y el modelo clasico.
#
# Aca BERT no esta congelado: se entrena entero, con las 3 cabezas arriba de la ultima capa. El
# forward recibe y devuelve lo mismo que la RNN, asi que perdidas.py y metricas.py se usan tal cual.
#
# Uso:
#   python bert.py
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch
import torch.nn as nn

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from transformers import BertModel, BertTokenizerFast, get_linear_schedule_with_warmup

from config import FIJOS_BERT, PARTICIONES_BERT, CARPETA_BERT
from cargar_instancias import batches
from perdidas import calcular_loss
from metricas import evaluar
from RNN import N_INI, N_FIN, N_CAP
from corpus.segmentar import iterar_instancias
from corpus.corregir import corrector


class BERT(nn.Module):

    def __init__(self, nombre, dropout = 0.1):
        super().__init__()
        self.bert = BertModel.from_pretrained(nombre, add_pooling_layer = False)
        self.dropout = nn.Dropout(dropout)

        tok = BertTokenizerFast.from_pretrained(nombre)
        self.id_cls = tok.cls_token_id
        self.id_sep = tok.sep_token_id
        self.id_pad = tok.pad_token_id

        tam = self.bert.config.hidden_size
        self.salida_ini = nn.Linear(tam, N_INI)
        self.salida_fin = nn.Linear(tam, N_FIN)
        self.salida_cap = nn.Linear(tam, N_CAP)

    def forward(self, token_ids, largos):
        B, T = token_ids.shape
        dispositivo = token_ids.device
        largos = largos.to(dispositivo)

        # BERT se preentreno con [CLS] al principio y [SEP] al final: se los agregamos
        # [CLS] t1 t2 ... tn [SEP] [PAD] ...
        ids = torch.full((B, T + 2), self.id_pad, dtype = torch.long, device = dispositivo)
        ids[:, 0] = self.id_cls
        ids[:, 1:T + 1] = token_ids
        ids[torch.arange(B, device = dispositivo), largos + 1] = self.id_sep

        # la mascara de atencion: 1 en los tokens reales (con CLS y SEP), 0 en el padding
        posiciones = torch.arange(T + 2, device = dispositivo).unsqueeze(0)
        atencion = (posiciones < (largos + 2).unsqueeze(1)).long()

        h = self.bert(input_ids = ids, attention_mask = atencion).last_hidden_state
        h = self.dropout(h[:, 1:T + 1, :]) # sacamos CLS y SEP: queda un vector por token, como en la RNN

        z_ini = self.salida_ini(h).squeeze(-1)
        z_fin = self.salida_fin(h)
        z_cap = self.salida_cap(h)
        return z_ini, z_fin, z_cap


def cargar(path, semilla, fraccion, corregir):
    """Como cargar_instancias, pero cortando los documentos aca (de 1 a 4 oraciones por instancia)
    y con tipos de dato chicos: train rioplatense son cientos de millones de tokens y en int64 no
    entra en la RAM. Se queda con una fraccion de las instancias, al azar."""
    rng = random.Random(semilla + 1)
    instancias = []
    for instancia in iterar_instancias(path, "mixta", semilla = semilla, transformar = corregir):
        if rng.random() >= fraccion:
            continue
        palabra = np.array(instancia["palabra"], dtype = np.int64)
        cambia = palabra[1:] != palabra[:-1]
        instancias.append({
            "token_ids" : np.array(instancia["token_ids"], dtype = np.int32),
            "y_ini" : np.array(instancia["y_ini"], dtype = np.int8),
            "y_fin" : np.array(instancia["y_fin"], dtype = np.int8),
            "y_cap" : np.array(instancia["y_cap"], dtype = np.int8),
            "es_primero" : np.concatenate([[True], cambia]),
            "es_ultimo" : np.concatenate([cambia, [True]]),
        })
    return instancias


def grupos_de_parametros(modelo, config):
    """BERT con lr chico y weight decay (menos en bias y LayerNorm, como se hace siempre);
    las cabezas con lr mas grande porque arrancan de cero."""
    con, sin = [], []
    for nombre, p in modelo.bert.named_parameters():
        if "bias" in nombre or "LayerNorm.weight" in nombre:
            sin.append(p)
        else:
            con.append(p)
    cabezas = list(modelo.salida_ini.parameters()) + list(modelo.salida_fin.parameters()) + list(modelo.salida_cap.parameters())
    return [
        {"params": con, "lr": config["lr_bert"], "weight_decay": config["weight_decay"]},
        {"params": sin, "lr": config["lr_bert"], "weight_decay": 0.0},
        {"params": cabezas, "lr": config["lr_cabezas"], "weight_decay": 0.0},
    ]


def entrenar_bert(config, path_train, path_val, carpeta_salida, dispositivo):
    torch.manual_seed(config["semilla"])
    rng = random.Random(config["semilla"])
    os.makedirs(carpeta_salida, exist_ok = True)

    # las mismas etiquetas corregidas que usan las RNN (corpus/corregir.py)
    corregir = corrector()
    train = cargar(path_train, config["semilla"], config["fraccion_train"], corregir)
    val = cargar(path_val, 1234, config["fraccion_val"], corregir)
    print(f"train: {len(train)} instancias  val: {len(val)} instancias", flush = True)

    modelo = BERT(config["nombre"], config["dropout"]).to(dispositivo)
    optimizador = torch.optim.AdamW(grupos_de_parametros(modelo, config))
    # el lr sube lineal durante el warmup y despues baja lineal hasta 0 al final de una epoca
    pasos_por_epoca = math.ceil(len(train) / config["batch"])
    scheduler = get_linear_schedule_with_warmup(optimizador, int(config["warmup"] * pasos_por_epoca), pasos_por_epoca)

    usar_amp = dispositivo == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled = usar_amp)

    mejor = float("inf")
    historia = []
    inicio = time.time()
    paso = 0
    suma_train = 0.0
    cantidad = 0

    modelo.train()
    for b in batches(train, config["batch"], dispositivo, rng):
        with torch.autocast(device_type = "cuda", dtype = torch.float16, enabled = usar_amp):
            loss = calcular_loss(modelo, b)
        optimizador.zero_grad()
        scaler.scale(loss).backward()
        scaler.unscale_(optimizador)
        torch.nn.utils.clip_grad_norm_(modelo.parameters(), config["clip"])
        scaler.step(optimizador)
        scaler.update()
        scheduler.step()

        suma_train += loss.item()
        cantidad += 1
        paso += 1
        if paso % 200 == 0:
            print(f"  paso {paso}  train {suma_train / cantidad:.4f}  ({(time.time() - inicio) / 60:.1f} min)", flush = True)

        # con BERT una epoca es larga: se evalua cada tantos pasos, y una ultima vez al final
        termino = paso == config["max_pasos"]
        if paso % config["evaluar_cada"] != 0 and not termino:
            continue

        metricas = evaluar(modelo, val, config["batch"] * 4, dispositivo)
        modelo.train()
        historia.append({"paso": paso, "train": suma_train / cantidad, "val": metricas["loss"],
                         "f1_ini": metricas["f1_ini"], "f1_fin": metricas["f1_fin"], "f1_cap": metricas["f1_cap"]})
        print(f"paso {paso}: train {suma_train / cantidad:.4f}  val {metricas['loss']:.4f}  "
              f"F1 ¿ {metricas['f1_ini']:.3f}  , . ? {metricas['f1_fin']:.3f}  cap {metricas['f1_cap']:.3f}", flush = True)
        suma_train = 0.0
        cantidad = 0

        if metricas["loss"] < mejor:
            mejor = metricas["loss"]
            # la matriz de embeddings de entrada del mejor modelo, en float32 como la original
            pesos = modelo.bert.embeddings.word_embeddings.weight.detach().float().cpu().clone()
            torch.save(pesos, os.path.join(carpeta_salida, "pesos_BERT_rioplatense.pt"))
        if termino:
            break

    with open(os.path.join(carpeta_salida, "resultado.json"), "w") as f:
        json.dump({"config": config, "mejor_val": mejor, "historia": historia}, f, indent = 2)


def main():
    dispositivo = "cuda" if torch.cuda.is_available() else "cpu"
    entrenar_bert(FIJOS_BERT, PARTICIONES_BERT["train"], PARTICIONES_BERT["val"], CARPETA_BERT, dispositivo)


if __name__ == "__main__":
    main()
