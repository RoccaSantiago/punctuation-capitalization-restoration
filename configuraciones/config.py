# Toda la configuracion del TP. Los pasos, en orden, estan en REPRODUCIR.md.
# Las rutas son las de la PC donde corrimos todo (los datos estan en S:): si se corre en otro
# lado, alcanza con cambiarlas aca.

# ---- Datos
CORPUS = "S:/Corpus_completo"            # el dataset entero (corpus/construir.py)
BLOQUES = "S:/Corpus_bloques"            # train repartido en 86 bloques (corpus/bloques.py)
PLANOS = "S:/Corpus_bloques/oracion"     # cada bloque cortado en instancias (planos.py)
DATOS = "S:/formal/datos"                # las particiones de instancias fijas (corpus/desarrollo.py)
PARTICIONES = {
    "train":       DATOS + "/train.jsonl.gz",        # 50.000 instancias, para la busqueda
    "val":         DATOS + "/val.jsonl.gz",          # 25.000
    "calibracion": DATOS + "/calibracion.jsonl.gz",  # 50.000, se arma pero no se usa (ver REPRODUCIR.md)
    "control":     DATOS + "/control.jsonl.gz",      # 50.000, solo para la evaluacion final
}

# ---- Salidas
CARPETA_BERT = "S:/corridas_bert"
EMBEDDINGS = CARPETA_BERT + "/pesos_BERT_rioplatense.pt"  # la matriz de entrada del BERT ajustado (bert.py)
CARPETA_BUSQUEDA = "S:/formal/busqueda"
CARPETA_FINAL = "S:/formal/final"
CARPETA_CLASICO = "S:/formal/clasico"           # lo que guarda clasico/tp2_clasico.py
CARPETA_GRAFICOS = "S:/formal/graficos"         # las figuras del poster (graficos/)


# ---- Lo que no cambia entre corridas
FIJOS = {
    "lr": 1e-3,
    "batch": 256,
    "clip": 1.0,
    "semilla": 0,
}


# ---- Busqueda de hiperparametros (grid.py): se prueban todas las combinaciones
# Una capa de 64 a 1024 unidades, con celdas LSTM, GRU o RNN simple. La unidireccional con
# desfasaje 4 y la bidireccional sin desfasaje (ya ve todo lo que viene). Hasta 150 epocas con
# early stopping de 20.
CAPAS = []
for tipo in ["LSTM", "GRU", "RNN"]:
    for size in [64, 128, 256, 512, 1024]:
        CAPAS.append([(tipo, size)])

GRID = [
    {"bidireccional": [False], "desfasaje": [4], "capas": CAPAS, "dropout": [0.2], "max_epocas": [150], "paciencia": [20]},
    {"bidireccional": [True],  "desfasaje": [0], "capas": CAPAS, "dropout": [0.2], "max_epocas": [150], "paciencia": [20]},
]


# ---- Entrenamiento final (final.py): las dos configuraciones elegidas, con todo train
# Train se recorre de a un bloque de ~25 M de tokens, en orden al azar, una pasada atras de la
# otra. Despues de cada bloque se evalua en val y el de menor loss queda en mejor.pt.
#
# uni: la ganadora de la busqueda.
# bi: en la busqueda gano la GRU 256, pero con todo train se estanco (F1 0,859 en val) mientras
#     la uni LSTM 512 ya iba por 0,875, asi que la cambiamos por una LSTM 512.
#     En el bloque 244 divergio (el loss de train exploto) y la seguimos desde su mejor modelo con
#     un learning rate mas bajo: eso es "reinicio".
# La cantidad de bloques es la que llegamos a entrenar nosotros hasta la hora de corte.
FINALES = {
    "uni": dict(FIJOS, capas = [("LSTM", 512)], bidireccional = False, desfasaje = 4, dropout = 0.2, bloques = 570),
    "bi":  dict(FIJOS, capas = [("LSTM", 512)], bidireccional = True, desfasaje = 0, dropout = 0.2, bloques = 374,
                reinicio = {"bloque": 244, "lr": 3e-4}),
}


# ---- Fine-tuning de BERT (bert.py), de donde salen los embeddings
# Con la particion rioplatense: mismos documentos y mismos splits que el completo, pero solo
# fuentes rioplatenses.
PARTICIONES_BERT = {
    "train": CORPUS + "/train_rioplatense.jsonl.gz",
    "val":   CORPUS + "/val_rioplatense.jsonl.gz",
}
FIJOS_BERT = {
    "nombre":         "bert-base-multilingual-cased",
    "lr_bert":        3e-5,   # BERT ya viene entrenado: lr chico para no romperlo
    "lr_cabezas":     1e-3,   # las cabezas arrancan de cero
    "weight_decay":   0.01,
    "warmup":         0.06,   # fraccion de los pasos con lr subiendo de 0 al valor de arriba
    "batch":          64,
    "clip":           1.0,
    "max_pasos":      11950,  # hasta donde llegamos nosotros (cortaba a la hora y media)
    "evaluar_cada":   2000,   # pasos entre evaluaciones en val
    "dropout":        0.1,
    "fraccion_train": 0.3,    # que parte de las instancias de train usar (~70 M tokens: no llena la RAM)
    "fraccion_val":   0.15,   # val rioplatense entero es mucho para evaluar seguido
    "semilla":        0,
}
