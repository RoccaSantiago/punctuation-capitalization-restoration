# Predicción de puntuación y capitalización en texto normalizado

TP 2 de Aprendizaje Automático II (DC, UBA, 2.º cuatrimestre de 2026).

Dalmiro Ludueña, Juan Manuel Jauregui, Magali Khichfe, Natalí Biasoni y Santiago Rocca.

A partir de texto en minúscula y sin puntuación, tokenizado con `bert-base-multilingual-cased`,
predecimos para cada token:

- si abre una pregunta (`¿`),
- qué signo lo cierra (`,` `.` `?` o nada),
- y cómo va capitalizada la palabra (todo minúscula, primera mayúscula, mixta o todo mayúscula).

Ejemplo: `cómo estás juan` → `¿Cómo estás, Juan?`

## Qué hicimos

- **Corpus:** juntamos unos 2.200 millones de palabras de libros de dominio público, el Congreso,
  discursos, noticias, Wikipedia, subtítulos y más. Una oración por instancia, partido por obra o
  sesión para que no se filtre nada entre train y control. Detalles en `corpus/README.md`.
- **Embeddings:** ajustamos BERT con la parte rioplatense del corpus y usamos su matriz de
  embeddings de entrada congelada en todos los modelos.
- **Modelo clásico:** Random Forest con el promedio de los embeddings de cada palabra o con
  atributos armados a mano (largo, tildes, sufijos, interrogativos...), con la palabra anterior y
  la siguiente como contexto.
- **RNN unidireccional:** LSTM 512 con un desfasaje de 4 tokens para que vea un poco del futuro.
- **RNN bidireccional:** LSTM 512.

Las tres tareas comparten la red y se separan en tres cabezas lineales.

## Resultados en control

F1 macro por palabra, sobre 49.999 instancias que no se usaron hasta el final:

| Modelo | ¿ | , . ? | Capitalización | Promedio |
|---|---|---|---|---|
| RNN bidireccional, LSTM 512 | 0,888 | 0,866 | 0,895 | **0,883** |
| RNN unidireccional, LSTM 512, desfasaje 4 | 0,879 | 0,871 | 0,893 | 0,881 |
| Random Forest, embeddings + Classifier Chain | 0,719 | 0,614 | 0,690 | 0,674 |
| Random Forest, atributos + multi-output | 0,732 | 0,574 | 0,601 | 0,635 |

El póster con todo el detalle está en `poster/poster.pdf`.

## Cómo está organizado

```
corpus/           armado del dataset: fuentes, etiquetado, particiones
configuraciones/  RNN, fine-tuning de BERT, búsqueda, entrenamiento final, evaluación
clasico/          Random Forest
graficos/         figuras del póster
poster/           póster en LaTeX (A0)
predicciones/     predicciones de la bidireccional sobre el test de la cátedra
```

Los pasos para repetir todo, en orden y con los tiempos que nos llevó, están en `REPRODUCIR.md`.

## Datos

El corpus y los modelos entrenados no están en el repo por tamaño (el corpus completo pesa unos
17 GB). Los subtítulos de películas tampoco, porque tienen derechos de autor. Con los scripts de
`corpus/` y las fuentes que se listan en `corpus/config.yaml` se puede volver a armar.

Todo corrió en una PC con una RTX 3060 de 12 GB.
