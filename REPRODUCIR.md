# Cómo repetir nuestros resultados

Todo corrió en una PC con una RTX 3060 de 12 GB y 16 GB de RAM. Las rutas están en
`configuraciones/config.py`: si se corre en otro lado, alcanza con cambiarlas ahí.

```
pip install -r requirements.txt
```

Los comandos de `corpus` y `clasico` se corren desde la raíz del repo; los de `configuraciones`,
desde esa carpeta.

## 0. Dataset

Se parte del dataset ya armado (`CORPUS` en `config.py`): `train`, `val`, `calibracion` y
`control`, más `train_rioplatense` y `val_rioplatense`. Cómo se arma desde las fuentes está en
`corpus/README.md`.

## 1. Embeddings (1,5 horas)

```
python bert.py
```

Ajusta BERT con la partición rioplatense y guarda la matriz de embeddings de entrada. Es la que
usan, congelada, las RNN y el modelo clásico.

## 2. Particiones

```
python -m corpus.desarrollo --datos S:/Corpus_completo --salida S:/formal/datos --splits train:50000,val:25000
python -m corpus.desarrollo --datos S:/Corpus_completo --salida S:/formal/datos --splits calibracion:50000,control:50000 --manifiesto manifiesto_cal_control.json
```

Una oración por instancia, estratificadas por tipo de fuente y con las etiquetas corregidas.
La partición de calibración no se usa, pero hay que armarla igual: control sale de la misma corrida,
después de calibración, y si se la saca cambian las instancias de control.

## 3. Búsqueda de hiperparámetros

```
python grid.py --capa LSTM
python grid.py --capa GRU
python grid.py --capa RNN
```

Los tres a la vez, unas 3 horas. Son 30 corridas; al final imprime la tabla ordenada por F1.

## 4. Entrenamiento con todo train (unas 15 horas)

Primero se reparte train en 86 bloques y cada bloque se corta en instancias:

```
python -m corpus.bloques --entrada S:/Corpus_completo/train.jsonl.gz --salida S:/Corpus_bloques --bloques 86
python planos.py 0 3
python planos.py 1 3
python planos.py 2 3
```

Después las dos RNN, cada una en su proceso:

```
python final.py uni
python final.py bi
```

Las configuraciones y la cantidad de bloques están en `FINALES` (`config.py`), con la explicación
de por qué la bidireccional es una LSTM 512 y no la ganadora de la búsqueda, y del cambio de
learning rate en el bloque 244.

## 5. Evaluación en control

```
python evaluar.py
```

Informa el F1 de cada tarea y escribe `predicciones_control.csv` en la carpeta de cada modelo.

## 6. Modelo clásico

```
python clasico/exportar_csv.py S:/formal/datos S:/formal/datos_csv train val control

set CLASICO_DATOS=S:/formal/datos_csv
set CLASICO_SALIDA=S:/formal/clasico
set CLASICO_EMBEDDINGS=S:/corridas_bert/pesos_BERT_rioplatense.pt
set CLASICO_N_JOBS=5
set CLASICO_FRACCION_TRAIN=0.16
set CLASICO_FRACCION_VAL=0.2
set CLASICO_FRACCION_CONTROL=1.0
python clasico/tp2_clasico.py

python clasico/predecir_control.py S:/formal/datos_csv/control.csv S:/formal/clasico S:/corridas_bert/pesos_BERT_rioplatense.pt
```

Corre en CPU (unas 15 horas) y se puede correr a la vez que las RNN.

## 7. Gráficos del póster

```
python graficos/figura_busqueda.py
python graficos/matrices_confusion.py
```

La Figura 1 (F1 promedio en val de las 30 corridas de la búsqueda) y las matrices de confusión de
los tres sistemas en control. Se guardan en `CARPETA_GRAFICOS` (`config.py`). Los diagramas del
póster (el esquema de entrada y salida, y la partición del corpus) están hechos en TikZ, en el
mismo `.tex` del póster (`poster/`). Para compilarlo: `pdflatex poster.tex` desde esa carpeta,
con las dos figuras de arriba copiadas a `poster/fig/`.

## 8. Predicción sobre el test de la cátedra

```
python predecir_test.py datos_test.csv predicciones_test.csv
```

Usa la RNN bidireccional final y escribe el CSV en el formato del TP. Lo que entregamos está en
`predicciones/predicciones_test.csv`.

## Qué tan igual sale

- **Particiones:** idénticas.
- **Búsqueda y entrenamiento final:** lo comprobamos volviendo a correr 3 épocas de una corrida de
  la búsqueda y 2 bloques del entrenamiento final: loss de train y de val iguales a las
  originales en los cuatro decimales. En la GPU las cuentas pueden no ser idénticas bit a bit,
  así que en una corrida larga los números pueden separarse un poco.
- **Control:** con nuestros modelos da exactamente los números del póster.
