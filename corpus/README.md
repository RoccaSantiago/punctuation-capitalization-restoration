# Corpus

Scripts para armar el dataset del TP a partir de los textos que juntamos (libros de dominio
público, Congreso, discursos de Casa Rosada, noticias, mC4, Wikipedia, subtítulos, Tatoeba, etc).

Son tres pasos:

1. `fuentes.py` lee cada fuente que está en `config.yaml`, limpia el texto, saca párrafos
   repetidos y escribe `documentos.jsonl.gz` (un documento por línea, con su metadata).
2. `construir.py` etiqueta y tokeniza cada documento con bert-base-multilingual-cased y lo
   manda a train, val, calibracion o control.
3. `desarrollo.py` arma las particiones que usan los modelos: instancias de una oración
   (las corta `segmentar.py`), estratificadas por tipo de fuente y con las etiquetas corregidas
   (`corregir.py`). Los pasos de los modelos están en `REPRODUCIR.md`, en la raíz.

## Cómo correrlo

La config está armada para la PC de GPU: lee los datos de `S:/Datasets`. Hay que correrlo
desde la raíz del repo. Los subtítulos de películas argentinas se leen de `juan/subtitulos`, que
no está en el repo porque los subtítulos tienen derechos de autor: hay que conseguirlos aparte.

Armamos dos datasets con la misma config:

- **chico** (~40 millones de palabras), usando los `max_palabras` de cada fuente. Es para ir
  probando cosas y armar el código de entrenamiento.
- **completo** (~2.200 millones de palabras), con `--sin-topes`: toma todo lo que hay en cada
  fuente. Ojo que OpenSubtitles y Wikipedia son ~80% del total, conviene elegir cuánto usar
  de cada fuente al entrenar.

```
pip install transformers pyyaml pyarrow

python -m corpus.fuentes --salida S:/Corpus_chico
python -m corpus.construir --salida S:/Corpus_chico

python -m corpus.fuentes --sin-topes --salida S:/Corpus_completo
python -m corpus.construir --salida S:/Corpus_completo
```

| | palabras | tokens | en disco | `fuentes.py` | `construir.py` |
|---|---|---|---|---|---|
| chico | ~40 M | ~57 M | ~0,3 GB | unos minutos | ~10 min |
| completo | ~2.200 M | ~3.000 M | ~17 GB | 1-2 horas | 3-4 horas |

`construir.py` usa varios procesos (por defecto todos los núcleos menos 2, se cambia con
`--procesos`) y da exactamente lo mismo que con uno solo. Para probar antes con poco:
`--escala 0.01` en `fuentes.py` toma el 1% de cada fuente, y `--solo senado diputados`
procesa solo esas. Para correrlo en otra máquina alcanza con cambiar `raices`.

### Partición rioplatense

Para finetunear BERT hay una partición solo con fuentes rioplatenses (las que tienen
`rioplatense: true` en la config: libros y teatro de autores argentinos y uruguayos, Congreso,
Casa Rosada, noticias de gobierno, mC4 de medios y sitios .ar/.uy y los subtítulos de
películas argentinas). Quedan afuera Wikipedia, OpenSubtitles, TED, GlobalVoices,
NewsCommentary, Europarl, el Gutenberg del notebook y Tatoeba.

`construir.py` la escribe al lado de los splits normales (`train_rioplatense.jsonl.gz`, etc).
Son los mismos documentos y en el mismo split que en el dataset general, así que un
documento de control sigue en control y los resultados se pueden comparar con los otros
modelos. Es la que usa `configuraciones/bert.py`.

### Duplicados

`fuentes.py` saca los párrafos repetidos entre todas las fuentes (el número que imprime es
cuántos descartó). Dos párrafos cuentan como iguales si tienen las mismas palabras aunque
cambie la puntuación o las mayúsculas, porque para el modelo son el mismo input. Se queda
el de la fuente que está más arriba en la config.

### Basura en mC4

Las dos fuentes de mC4 tienen `filtro_basura: true`. Se descartan páginas enteras de
clasificados, compras, inmobiliarias, buscadores de viajes y empleo, y opiniones de usuarios
(TripAdvisor y similares tienen la puntuación muy descuidada), y secciones como horóscopo,
fúnebres o listados de etiquetas. También se sacan los párrafos con links, mails, precios,
muchos números o frases de menú ("iniciar sesión", "leer más", "compartir"...), y si más de la
mitad de los párrafos de una página eran así, se descarta la página. En una muestra quedó el
81% de las palabras de la web y el 89% de los medios. Las listas están en `fuentes.py`.

### Preguntas sin ¿

Algunos textos (ediciones viejas, subtítulos) ponen el `?` pero no el `¿`. Si la oración no
tiene coma antes del `?`, la pregunta es toda la oración y se agrega el `¿` al principio
("Qué hora es?" pasa a "¿Qué hora es?"). Si tiene coma no se puede saber dónde empieza
("Y vos, qué hacés?" o "Si llueve, vamos igual?"), así que se descarta el párrafo entero. En
el manifiesto, `parrafos_pregunta_ambigua` dice cuántos se descartaron por tipo.

En `S:/Datasets` está:

- `libros_dominio_publico/`, `textos_oficiales/` y `large_spanish_corpus/`
- `noticias/`: argentina.gob.ar, buenosaires.gob.ar y mC4 filtrado a medios y sitios .ar/.uy
- `extra/`: lo que pasó el grupo (12 libros de Gutenberg que no teníamos, Tatoeba y
  Wikipedia de Argentina/Uruguay), el Gutenberg en español del notebook
  (`hf_gutenberg_es.parquet`) y el catálogo de Gutenberg (`pg_catalog.csv`), que se usa para
  ver el autor de cada libro y si es de dominio público en Argentina.

Del Gutenberg del notebook solo entran autores que murieron entre 1850 y 1955 (de dominio
público y con ortografía moderna), se sacan los libros que ya teníamos y en el dataset chico
se toman hasta 2 millones de palabras. En todos los libros de Gutenberg se descartan las
estrofas en verso.

## Metadata

Cada documento guarda de dónde viene: `fuente` (senado, mc4_medios, subtitulos_argentinos...),
`tipo` (literatura, teatro, parlamento, discurso, noticia_gob, noticia_medio, web,
enciclopedia, subtitulos, charla, periodismo, parlamento_europeo, frases), `grupo`, `obra`, `autor`,
`anio`, `url`, `licencia` y `origen`. Cuando se exporta un CSV, al lado se genera un
`_meta.csv` que dice de qué documento salió cada `instancia_id`.

También se generan:

- `fuentes.json`: licencia, origen y cantidad de palabras de cada fuente.
- `manifiesto.json`: fecha, commit, la config usada, qué significa cada etiqueta y conteos de
  cada clase por split y por tipo (contados por palabra, como evalúa el TP).
- `diccionario_cap2.json`: la forma más común en train de cada palabra con capitalización 2
  (para reconstruir cosas como McDonald's, como sugiere el enunciado).

`pregunta_balanceada` queda en false cuando un documento tiene 10 o más `?` y bastantes
menos `¿`. Con el arreglo de las preguntas sin `¿` (ver arriba) casi no debería pasar, pero
queda como control.

## Etiquetas

Por token hay tres listas: `y_ini` (0 nada, 1 `¿`), `y_fin` (0 nada, 1 `,`, 2 `.`, 3 `?`) y
`y_cap` (0 a 3). Como dice el enunciado, el `¿` va en el primer token de la palabra, `, . ?`
en el último y la capitalización en todos. `palabra` dice a qué palabra pertenece cada token,
para poder evaluar por palabra.

`a_multietiqueta(inst)` devuelve por token `[¿, ?, ",", .]` más la capitalización en one-hot,
para el planteo multietiqueta. Hay que tener en cuenta que `, . ?` nunca aparecen juntos en
el mismo token, así que al decidir conviene elegir el máximo entre nada, `,`, `.` y `?`.

Los signos que no son de la tarea se mapean así: `! … ;` pasan a `.`, `:` pasa a `,`, y
`¡ « » " ( ) —` se borran. El punto de las abreviaturas (Sr., Dr.) no cuenta como fin de
oración, los números pierden los separadores (1.500 queda 1500) y las ligaduras de los PDF
(ﬁ) se pasan a letras normales.

Solo se guardan los `token_ids`. El embedding del enunciado es la fila de
`model.embeddings.word_embeddings.weight`, así que en la red alcanza con un
`nn.Embedding.from_pretrained(..., freeze=True)` y no hace falta guardar los vectores.

## Splits

Train 85%, val 5%, calibracion 5% y control 5%. Val es para early stopping y para elegir
hiperparámetros, calibracion quedó reservada (al final no se usa) y control es solo para la
evaluación final.

El split se hace por grupo: un libro, una sesión, un discurso, una película o una nota va
entero a un mismo split, así el modelo no ve en train partes del mismo texto que después
evaluamos. En los corpus que vienen como una oración por línea (Wikipedia, OpenSubtitles,
TED...) el grupo es un bloque de 40 líneas seguidas.

Además está estratificado por tipo, así cada tipo de texto aporta más o menos lo mismo a cada
split. Los tipos con pocos grupos (por ejemplo las 18 películas) se reparten a mano para que
haya al menos uno en val, control y calibracion; teatro tiene solo 2 obras y queda todo en
train. La asignación sale de un hash de la semilla y el grupo, así que agregar fuentes no
cambia lo que ya estaba asignado. Calibracion se agregó sacando solo de train, por eso val y
control no cambiaron.

Ojo que en calibracion las clases raras son pocas: con unos 40 millones de palabras quedarían
unos 8600 `¿` pero solo unas 800 palabras con capitalización 2.

## Segmentación

```python
from corpus.segmentar import iterar_instancias

for inst in iterar_instancias("S:/Corpus_completo/train.jsonl.gz", "oracion"):
    x = inst["token_ids"]
```

Hay dos formas de cortar: `oracion` (una oración por instancia, la que usan las RNN y el modelo
clásico) y `mixta` (de 1 a 4 oraciones, y un 15% de las veces empiezan o terminan a mitad de
oración; la usa el fine-tuning de BERT). Las dos cortan entre palabras y nunca pasan de 160
tokens.

## Licencias

Están en `config.yaml` y `fuentes.json`. El texto de mC4 es de cada sitio, así que lo usamos
solo para entrenar y no lo compartimos.
