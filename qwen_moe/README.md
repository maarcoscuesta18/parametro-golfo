# Qwen Mini MoE para Minigolfo

## V5.4 · una ejecución en A100

El [cuaderno de V5.4](../colab_qwen_mini_moe_v54.ipynb) entrena una sola variante y evalúa primero el corte final. La [ficha de V5.4](V54.md) explica el límite de tiempo, la reanudación, los prefijos de seis y ocho tokens y las comprobaciones locales. El objetivo es ≤ 0,920 BPB ponderado. Falta medirlo.

## V5.3 · memoria calibrada y controles independientes

El [cuaderno de V5.3](../colab_qwen_mini_moe_v53.ipynb) empieza comparando V5.2 y V5.3 con la misma semilla y el mismo prefijo de entrenamiento. Incluye una prueba independiente del segundo flujo residual. La [ficha de V5.3](V53.md) recoge los resultados de CPU, el coste estimado y la interpretación de cada control. Falta medir BPB oficial.

## V5.2 · candidato experimental sin BPB medido

El [cuaderno de V5.2](../colab_qwen_mini_moe_v52.ipynb) compara dos pilotos en filas de entrenamiento por defecto. El modo `full` entrena desde cero y evalúa los cinco cortes. La [ficha de V5.2](V52.md) documenta la memoria de prefijos, la mezcla final, el coste y los controles.

## V5.1 · control experimental

El [cuaderno portátil de V5.1](../colab_qwen_mini_moe_v51.ipynb) usa atención híbrida SWA-256, 80 expertos ReLU² (`top-5`), memoria ROSA, Value Embeddings, Polar Express y guardado de `resume.pt` solo en cortes. Reserva unos 25 GB libres en Drive y ejecuta todas las celdas en una A100. La [ficha de V5.1](V51.md) explica el diseño, las comprobaciones y cómo interpretar las proyecciones de BPB. V5 queda disponible como control.

## V5 experimental · 750 M de tokens

El [cuaderno portátil de V5](../colab_qwen_mini_moe_v5.ipynb) incluye el código y las pruebas. En Colab selecciona una A100, ejecuta todas las celdas y autoriza Drive. Reserva unos 30 GB libres para el estado, las copias temporales y los cinco checkpoints. El [diseño de V5](V5.md) explica las diferencias con V4.1, el presupuesto y cómo reanudar. El cuaderno antiguo con `qwen_moe_v5` en el nombre usa otra arquitectura y NorMuon V5.

## V4.1 · referencia de 680 M de tokens

Ejecuta `python qwen_moe/train.py --v41 --plan` para inspeccionar el plan. El cuaderno de V4.1 usa una carpeta de Drive nueva y no reanuda estados de V4. El lote global sigue siendo 40, con 17.000 pasos y 180.000 repeticiones tras las primeras 500.000 filas. Estimación para una GPU de 254,132 PFLOP por operaciones y 295,780 PFLOP por 6ND activo.

- El router selecciona por logit más sesgo y combina las tres sigmoides normalizadas sin sesgo. Solo se centra la entrada del primer router, restando una media móvil de pasos terminados (peso nuevo 0,02). La ganancia del controlador integral se multiplica por `min(1.5, 0.5 + 2 × RMS(error))` en cada capa. El valor base sigue decayendo durante el enfriamiento.
- NorMuon V6 reutiliza los espacios de trabajo de Newton–Schulz. El promedio móvil de carga relativa (peso nuevo 0,05) modula el tamaño de actualización de cada experto enrutado con `clip(carga^(1/8), 0.85, 1.10)`. El experto compartido conserva factor uno. El paso de cada matriz de experto se limita al 4 % de su norma antes del decaimiento desacoplado. Sin gradiente solo decae el momento.
- AdamW usa WSD independiente por grupo. Los porcentajes de subida y enfriamiento son 2/40 para router, 1/30 para tablas de entrada, PLE y memoria, 1,5/35 para la salida de vocabulario y 1/35 para el resto. Se mantienen los picos de LR y el suelo del 3 %.

Los valores anteriores son decisiones experimentales. Falta medir convergencia, velocidad y BPB en A100.

La [propuesta V4](V4.md) incluye el análisis de los envíos y artículos, el plan de 680 M de tokens y una comparación reproducible de dos controles del router. Se puede inspeccionar sin entrenar con `python qwen_moe/train.py --v4 --plan`.

## Variante experimental V3.1

Desde la raíz, ejecuta el plan y quita `--plan` para entrenar. Cada variante usa una carpeta distinta.

```bash
python qwen_moe/train.py --v31 --plan
python qwen_moe/train.py --v31 --muon-ple --plan
python qwen_moe/train.py --v31 --adam-only --plan
```

V3.1 mantiene el calendario de V3. Añade 1.212 parámetros y tres cambios.

- Cada capa posterior a la primera mezcla sus valores de atención con los de la primera antes de expandir GQA. La fracción inicial es σ(−2).
- La copia compara sufijos de 1, 2, 3, 4 y 6 tokens dentro del documento. Los dos selectores reciben frecuencia, concentración, entropía, distancia y acuerdo con el puntero. Los histogramas agrupan por ID y solo cuentan sucesores ya observados. Las estadísticas se calculan sin gradiente.
- La NLL de entrenamiento pondera cada fila por la raíz del peso del router dividida por la media de esas raíces en el lote global. El registro muestra esa NLL ponderada. La evaluación conserva la distribución original y no necesita idioma.

AdamW conserva el router a 0,001 con decaimiento 0,01. Las puertas y la proyección de confianza usan 0,0014 sin decaimiento. NorMuon reutiliza la norma del gradiente para detectar expertos inactivos cuando el momento es adaptativo. Por defecto PLE sigue en AdamW. Con `--muon-ple` se ortogonalizan por separado 14 matrices de 16.384 × 24 con 5 iteraciones, LR pico 0,007 y sin decaimiento. Las filas sin gradiente no cambian de peso. Las tablas léxicas siguen en AdamW. El control `--adam-only` desactiva todo NorMuon.

El plan predeterminado estima 254,830 PFLOP por operaciones y 287,669 por 6ND activo. Con NorMuon en PLE estima 254,885 y 287,669 respectivamente. Falta comparar BPB, memoria y velocidad en A100. Para reanudar V3 usa el cuaderno original con su código fijado.

## Receta original V3

[Abrir V3 en Colab](https://colab.research.google.com/github/maarcoscuesta18/parametro-golfo/blob/qwen3-moe-v2-normuon-v5/colab_qwen_moe_v3.ipynb) · [Cuaderno de una celda](../colab_qwen_moe_v3.ipynb) · [Reglas](../README.md#reglas)

Elige una A100, pulsa **Ejecutar todas** y autoriza Drive. El [entrenador fijado](https://github.com/maarcoscuesta18/parametro-golfo/commit/a533633f9598f1df26aa19cbae8737b2f1e989aa) arranca desde cero con una receta fija y sin barrido de hiperparámetros. Al acabar, evalúa los cinco cortes oficiales. Falta medir BPB, velocidad y VRAM en A100.

Reserva 20 GiB en Drive. El estado se guarda cada 900 pasos en `MyDrive/parametro-golfo/resultados/a533633f9598/`. Si se corta la sesión, ejecuta de nuevo la celda para continuar desde el último guardado compatible. Si falta memoria antes del primer guardado con microlote 40, se reintenta con 20 en otra carpeta, manteniendo el lote de 40. Cambiar el microlote afecta a la pérdida auxiliar del router.

El paso 50 muestra la primera estimación de tiempo y coste con una tarifa de referencia de 9,59 unidades/hora. Excluye los primeros 25 pasos y la evaluación. Contrasta la tarifa con la de tu sesión. Para recuperar un experimento previo usa su propio cuaderno de [V1](https://colab.research.google.com/github/maarcoscuesta18/parametro-golfo/blob/qwen3-moe-sparse-v5/colab_qwen_moe_v5.ipynb) o [V2](https://github.com/maarcoscuesta18/parametro-golfo/blob/6a73eafb4750b99afc24e14ab212996272449bff/colab_qwen_moe_v2.ipynb). Los resultados y los estados de entrenamiento se guardan por separado.

## Diseño e investigación

La hipótesis es que la memoria de formas, la copia contextual y un experto común ayudan a aprovechar el corpus limitado. Se cambian varios componentes a la vez. Un resultado favorable por sí solo no permite aislar cuál fue decisivo.

La [clasificación consultada](https://github.com/cervanteslabs/parametro-golfo/blob/3a335632286dea1b2c0f6e476f592f4a0c360289/leaderboard/LEADERBOARD.md) identifica como pendientes de verificación las propuestas que orientan el diseño. [Stack3](https://github.com/cervanteslabs/parametro-golfo/pull/166) combina 16 expertos top-2, un experto compartido y copia de sufijos. [Pícaro V3](https://github.com/cervanteslabs/parametro-golfo/pull/170), [Machado Eco](https://github.com/cervanteslabs/parametro-golfo/pull/165) y [Engram MoE](https://github.com/cervanteslabs/parametro-golfo/pull/169) exploran balance por idioma y memoria morfológica. Las implementaciones de esta rama adaptan esas ideas al presupuesto de una A100.

- **Tronco.** Se inicializan aleatoriamente 14 bloques de ancho 512 inspirados en [Qwen3](https://arxiv.org/abs/2505.09388). Cada bloque usa GQA 8/2, dimensión 64 por cabeza, RoPE, QK-Norm y pre-RMSNorm. La atención causal completa conserva los 1.000 tokens de la fila. Cada cabeza tiene una [puerta](https://arxiv.org/abs/2505.06708) de escala 2σ, inicialmente 1. Dos filtros residuales por canal inspirados en [Canon](https://arxiv.org/abs/2512.17351) añaden los dos retardos anteriores antes de la atención y de la MoE. Se reinician en EOS. Siete conexiones simétricas por canal, inicialmente a cero, unen las dos mitades de la red.
- **Expertos.** En cada bloque, dos de 16 expertos SwiGLU de ancho 384 procesan el token. Un [experto compartido](https://arxiv.org/abs/2401.06066) del mismo ancho se ejecuta siempre con puerta aprendida. Las matrices gate y up se proyectan juntas y reciben actualizaciones independientes de NorMuon. Los grupos se ejecutan sin rellenar ni descartar tokens.
- **Balance.** El router en FP32 selecciona con el sesgo de carga y mezcla con los logits originales. Solo durante el entrenamiento se lee la columna oficial `lang`. Los pesos ES/CA/GL/EU de 4/14/14/14 son proporcionales al cociente entre las cuotas de evaluación y entrenamiento. Ponderan las frecuencias y las probabilidades del auxiliar [Switch](https://arxiv.org/abs/2101.03961) y la corrección del sesgo inspirada en [DeepSeek-V3](https://arxiv.org/abs/2412.19437). La NLL predictiva y los recuentos del registro conservan el peso uniforme por token. El modelo exportado predice sin etiquetas de idioma.
- **Memoria.** Cada bloque recibe 24 componentes por token de una tabla PLE inspirada en [Gemma 3n](https://huggingface.co/docs/transformers/model_doc/gemma3n). La memoria léxica se inspira en [Engram](https://arxiv.org/abs/2601.07372) y los n-gramas de [Qwen4](https://huggingface.co/blog/qwen4). Seis bancos de 65.536 × 24 codifican bigramas y trigramas crudos, bigramas y secuencias de cuatro tokens normalizados, bigramas con un salto y terminaciones de hasta tres caracteres. Las formas se derivan solo del tokenizador oficial con NFKC, recorte de espacios y plegado de mayúsculas. Se conservan los fragmentos UTF-8 incompletos por ID. Los índices admiten colisiones. Se inyecta la misma memoria en los bloques 1 y 8 con proyecciones y puertas independientes. Se aplica dropout léxico de 0,10 en entrenamiento. [Jha et al.](https://arxiv.org/abs/2609.11917) motivan estudiar regularización con datos repetidos, aunque sus modelos tenían al menos 80 M de parámetros activos.
- **Salida.** La generación por vocabulario se mezcla con un [puntero](https://arxiv.org/abs/1609.07843) aprendido de 4 × 32 y tres distribuciones de copia. Para cada sufijo de 1, 2 o 3 tokens, se cuentan los sucesores ya vistos dentro del mismo documento y la misma fila. Solo entran posiciones j ≤ t para predecir t + 1. El selector enmascara órdenes sin coincidencias y conserva el puntero como alternativa. Ninguna consulta mantiene estado entre llamadas.

## Hiperparámetros

Se conserva la base `balanced_decay` de la primera ejecución con el auxiliar ajustado de 0,01 a 0,005 para el balance ponderado. El paso de sesgo del router empieza en 0,005 y decae linealmente a cero durante el enfriamiento. Son decisiones de diseño sin ajuste experimental específico de V3. Consulta los valores efectivos en `receta.json`.

| Parámetros | Optimizador | LR pico | Decaimiento |
|---|---|---:|---:|
| Q, K, V y salida de atención | NorMuon V5, 5 iteraciones | 0,010 | 0,02 |
| Gate, up y down de cada experto | NorMuon V5, 3 iteraciones | 0,0125 | 0,02 |
| Embedding de entrada | AdamW | 0,007 | 0,10 |
| Tablas PLE y de n-gramas | AdamW | 0,007 | 0 |
| Router | AdamW | 0,001 | 0,01 |
| Proyecciones de memoria, salida, copia, puertas y filtros Canon | AdamW | 0,0014 | 0,10 |
| Normas, saltos y temperatura de copia | AdamW | 0,008 | 0 |

El control pasa las dos primeras filas a AdamW con LR 0,0014 y decaimiento 0,10. AdamW usa β₁ = 0,9 y β₂ = 0,96^(40/100). Se recorta la norma global a 1. La implementación propia de [NorMuon](https://arxiv.org/abs/2510.05491) conserva la agrupación aleatoria reproducible de cuatro cabezas Q por grupo, momento Nesterov de 0,85 a 0,95 con adaptación 0,05, β₂ = 0,95^(40/64), estadísticas del gradiente, fuerza 0,25, suelo relativo 10⁻⁴ y restauración de la norma de Frobenius. El paso se escala por max(1, √(salida/entrada)). Si un experto carece de gradiente, solo decae su momento en V5.

Se usa [WSD](https://arxiv.org/abs/2404.06395) común a todos los grupos. La subida lineal ocupa 180 pasos, el pico se mantiene hasta el paso 11.700 y los 6.300 finales siguen `1 − 0,97 √u`, con u el progreso de esa fase. El [estudio de enfriamiento](https://arxiv.org/abs/2405.18392) motiva la forma de la caída. La duración del 35 % procede de la selección anterior. Se conserva un suelo del 3 % y se exporta la EMA con peso nuevo max(1/paso, 0,005).

## Datos y cómputo

Solo se lee el primer Parquet de [parametro-golfo-train](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285). El lector comprueba los SHA-256 del tokenizador y del fichero. Recorre las primeras 500.000 filas en orden y vuelve a la primera para leer 220.000 más sin barajar. Cada fila de 1.001 tokens aporta 1.000 predicciones. Se mantienen los estados del optimizador y de WSD al reiniciar el lector.

| Corte | Paso | Tokens | Filas distintas | Lecturas repetidas |
|---|---:|---:|---:|---:|
| ck_010 | 1.800 | 72.000.000 | 72.000 | 0 |
| ck_025 | 4.500 | 180.000.000 | 180.000 | 0 |
| ck_050 | 9.000 | 360.000.000 | 360.000 | 0 |
| ck_075 | 13.500 | 540.000.000 | 500.000 | 40.000 |
| ck_100 | 18.000 | 720.000.000 | 500.000 | 220.000 |

Hay **182.194.436 parámetros totales y 66.588.932 activos** al descontar 14 expertos inactivos por capa y contar el experto común y las tablas completas. El cálculo 6 × activos × tokens da 287,664 PFLOP. La estimación por operaciones con una GPU da **254,573 PFLOP** con V5 y 236,873 con el control AdamW. Incluye reservas para filtros causales, puertas, conexiones, memoria y copia de sufijos. El entrenador rechaza configuraciones que superen 300 PFLOP en cualquiera de las dos comprobaciones.

El [desglose ejecutable](train.py) aplica seis operaciones por peso de proyección activo y token, excluye tablas consultadas por índice y añade la matriz completa de puntuaciones del puntero. Para T tokens, ancho d y L capas, QK y AV causales más la recomputación de QK suman 7(T+1)dL por token. Se reserva además el coste de redondear a teselas de 128 con la diagonal completa. Por matriz de lados a ≤ b, [Newton–Schulz](optim.py) cuesta 2s a²(2b+a) en s iteraciones y se incluye para todos los expertos. Las reservas escalares cubren normalizaciones, activaciones, enrutamiento, índices, pérdidas y actualizaciones. No se descuenta por precisión. Es una estimación de entrenamiento, sin E/S ni evaluación. El proyecto aún no fija una fórmula definitiva para MoE.

## Reproducción y evaluación

Desde la raíz, con el [entorno oficial](../AGENTS.md), la planificación y las pruebas funcionan sin entrenar el modelo completo.

```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python qwen_moe/test_qwen_moe.py -v
python qwen_moe/train.py --v3 --recipe balanced_decay --micro 40 --plan
```

Para reproducir el entrenamiento en una A100 con BF16 y SDPA fusionada se puede ejecutar lo siguiente. El control opcional usa `--adam-only` con otra carpeta y los mismos datos, semilla, lote y calendario. El cuaderno ejecuta solo V5. El piloto histórico de V2 queda fuera de esta receta.

```bash
run="resultados/qwen-mini-v3-v5-balanced_decay-s101-m40"
python qwen_moe/train.py --v3 --recipe balanced_decay --semilla 101 --micro 40 --resume-every 900 --salida "$run"
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$run" --salida "$run/eval" \
  --model-args-extra trust_remote_code=True,dtype=float32 --batch-size 8
```

La herramienta oficial verifica cada carpeta y evalúa con ventana de 1.000 y `prefix_token_id=1`. Usa BPB v1.2 con ES/CA/GL/EU al 40/20/20/20 %. El examen queda excluido del entrenamiento y de la selección de datos. Para comparar, utiliza el BPB ponderado final de ambas ejecuciones y repite en tres semillas antes de atribuir una mejora general.

Esta rama no envía resultados. Sigue la [guía de envío](https://github.com/cervanteslabs/parametro-golfo/blob/3a335632286dea1b2c0f6e476f592f4a0c360289/leaderboard/README.md) cuando estén los cinco JSON y pesos. Usa `leaderboard/preparar_envio.py`, revisa en el borrador el campo de activos (el generador presupone un denso), la revisión del dataset, el cómputo y sus fórmulas, las filas repetidas, los autores, las revisiones públicas y la receta. Valida con `leaderboard/generar.py --comprobar`. El envío requiere una PR separada de la de código con la [plantilla vigente](https://github.com/cervanteslabs/parametro-golfo/blob/3a335632286dea1b2c0f6e476f592f4a0c360289/.github/PULL_REQUEST_TEMPLATE/envio.md) y declara 220.000 filas repetidas para esta ejecución completa. Conserva los artefactos en `resultados/`, fuera de Git.

## Atribuciones

Código derivado del [entrenador, optimizador, pruebas y puntero de Cauce-MoE V5](https://github.com/maarcoscuesta18/parametro-golfo/tree/00bd59735920bd9d43cd40ffd802cd1a82ab56c0/cauce_moe) de maarcoscuesta18 y de [Cauce Léxico de EduardGilM](https://github.com/cervanteslabs/parametro-golfo/pull/48), bajo la [licencia Apache-2.0 del proyecto](../LICENSE). Se mantienen las [atribuciones de los datos y del examen](../README.md#licencia-y-contribuciones). Las referencias de arquitectura e hiperparámetros anteriores describen ideas adaptadas al presupuesto local.
