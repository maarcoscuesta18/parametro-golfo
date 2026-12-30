# Qwen Mini MoE para Minigolfo · 1.680 M de tokens

[Ejecutar en Colab con una A100](https://colab.research.google.com/github/maarcoscuesta18/parametro-golfo/blob/qwen3-moe-sparse-v5/colab_qwen_moe_v5.ipynb) · [Cuaderno](../colab_qwen_moe_v5.ipynb) · [Reglas originales](https://github.com/cervanteslabs/parametro-golfo/blob/16340be180e6ce643831d7fd8b1282c98c69d757/README.md#reglas)

La pregunta es cuánto cambia el BPB final al pasar las matrices de atención y de expertos de AdamW a NorMuon V5. Se busca bajar de 0,9 BPB. El modelo completo aún no tiene puntuación. La [clasificación de partida](https://github.com/cervanteslabs/parametro-golfo/blob/16340be180e6ce643831d7fd8b1282c98c69d757/leaderboard/LEADERBOARD.md) registra 0,9393 para Machado y 1,0130 para Cauce-MoE V5, ambos sin verificar. La comparación con Cauce mezcla cambios de arquitectura y de entrenamiento. Para aislar la receta del optimizador hay que ejecutar también el control.

La opción `--sparse` activa dos de 32 expertos por token y reduce el ancho de 768 a 384. Se dedican los FLOPs disponibles a un prefijo 3,36 veces mayor. La sección de datos de la guía menciona las primeras 500.000 filas. Para este experimento aplicamos la [aclaración de rubenfb23](https://discord.com/channels/1585746904703172742/1586370492921544714/1587163830847414303) que permite superar esas filas dentro del presupuesto de Minigolfo y contabiliza los expertos activos. Sin la opción se mantienen los 500 M de tokens. Para continuar una ejecución anterior usa [el cuaderno de 500 M](https://colab.research.google.com/github/maarcoscuesta18/parametro-golfo/blob/qwen3-moe-tuned-v5/colab_qwen_moe_v5.ipynb).

## Ejecución

En Colab, selecciona A100 y ejecuta todo con `MODE="smoke"`. Son 40 pasos, exportación y prueba de carga local con `--limit 2`. La receta seleccionada es `tuned`. Para entrenarla cambia a `full` y vuelve a ejecutar todo. El entrenamiento completo empieza desde cero en Drive y continúa desde el último estado guardado si se interrumpe. Reserva 20 GiB libres por ejecución, más espacio para la papelera. Para el control usa `OPTIMIZER="adamw"` con idéntica semilla, microlote y compilación. No se publica nada automáticamente.

Para contrastar el ajuste en la A100, el modo opcional `compare` entrena dos ejecuciones independientes hasta el primer corte, sin evaluar el examen. Suma 168 M de tokens por receta. Muestra la pérdida de lenguaje media de los pasos 3.951–4.200 antes de actualizar, el máximo de carga mediano y el mínimo de expertos activos en los diez pasos registrados. Una pérdida menor con buena cobertura es una señal temprana. Esta prueba no alcanza la fase de descenso. Elige `RECIPE` y vuelve a ejecutar en modo `full` para continuar esa ejecución en el paso 4.201. Reserva al menos 26 GiB para ambos pilotos y una ejecución completa. Cada carpeta conserva sus propios estados y cortes.

En Linux con CUDA, Python 3.12 y PyTorch con BF16 y SDPA fusionada, desde la raíz y con el [entorno oficial](../AGENTS.md) se puede ejecutar por separado cada variante.

```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python qwen_moe/test_qwen_moe.py -v
python qwen_moe/train.py --sparse --plan
python qwen_moe/train.py --sparse --plan --recipe original
python qwen_moe/train.py --sparse --hasta 40 --salida resultados/qwen-prueba
python qwen_moe/train.py --sparse --resume-every 1050 --salida resultados/qwen-mini-v5-sparse-tuned/s101
python qwen_moe/train.py --sparse --adam-only --resume-every 1050 --salida resultados/qwen-mini-adamw-sparse-tuned/s101
```

El cuaderno fija el [commit del entrenador](https://github.com/maarcoscuesta18/parametro-golfo/commit/0427808a781f0a8c445cf116c36133846f27937a), lm-eval 0.4.13, Transformers 4.57.6, datasets 4.4.2 y huggingface_hub 0.36.2. Usa el PyTorch del entorno y guarda las versiones. Si falla la compilación, prueba `--sin-compilar`. Para reducir memoria usa `--micro 10` en ambos brazos antes de empezar. Cambiar el microlote modifica la pérdida auxiliar de balance. La receta incluye huellas del código y comprueba la compatibilidad al reanudar.

## Arquitectura y fuentes

Se inicializa aleatoriamente un modelo causal de texto. No se importan pesos, tokenizadores ni corpus de Qwen. La arquitectura es experimental y no tiene compatibilidad de pesos con los modelos de Alibaba.

- El [informe de Qwen3](https://arxiv.org/abs/2505.09388) y la [configuración 30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base/blob/main/config.json) motivan GQA sin sesgo, pre-RMSNorm, normalización aprendida de Q/K, RoPE, SwiGLU, pesos de salida independientes y expertos sin rama compartida. Con ventana fija de 1.000 se conserva la atención causal completa y la base RoPE 10.000 de Cauce. Se usan 10 capas de ancho 384, 6 cabezas Q y 2 KV de dimensión 64. Cada capa activa dos de 32 expertos de ancho 320 por token. Es una reducción de escala para este presupuesto.
- [Qwen4](https://huggingface.co/blog/qwen4) combina Gated DeltaNet y atención dispersa para secuencias largas. Añadir esos dos mecanismos dificultaría atribuir los resultados y exigiría otra auditoría del cómputo. De Qwen4 se toma la idea de memoria de bigramas y trigramas en el segundo bloque. Dos índices por orden consultan cuatro bancos independientes de 32.768 × 16 y una puerta contextual regula la inyección. Al encontrar EOS se reinicia el historial de índices. Las colisiones son posibles.
- Las entradas por capa (PLE) se inspiran en [Gemma 3n](https://huggingface.co/docs/transformers/model_doc/gemma3n). Cada token consulta una tabla de 16.384 × 160. Cada bloque recibe 16 componentes propios, aplica una puerta SiLU condicionada por el estado y proyecta al residual. Un puntero causal adicional de 4 × 32 mezcla la predicción del vocabulario con copias del documento actual. Las claves y los valores solo usan el prefijo observado, sin estado entre filas.
- El router selecciona en FP32 los dos mayores logits ajustados con el sesgo de carga y normaliza los logits originales seleccionados mediante softmax. Se ordenan las asignaciones y se ejecutan matrices sin rellenar ni descartar tokens. Se conserva de V5 la pérdida auxiliar por capa y microlote, de tipo [Switch](https://arxiv.org/abs/2101.03961), con coeficiente 0,003. El ajuste de sesgo inspirado en [DeepSeek-V3](https://arxiv.org/abs/2412.19437) es 0,003 por paso y disminuye linealmente a cero durante el último 20 %. Es una adaptación de balance para el experimento.

## Hiperparámetros

Los valores corresponden a la receta `tuned`. Los picos del tronco, las normas, el router y la salida proceden de [Cauce-MoE con NorMuon V5](https://github.com/maarcoscuesta18/parametro-golfo/tree/00bd59735920bd9d43cd40ffd802cd1a82ab56c0/cauce_moe). Para la memoria se prueba el multiplicador 5 sobre 0,0014 sin decaimiento, inspirado en [Engram](https://arxiv.org/abs/2601.07372).

| Parámetros | Optimizador | LR pico | Decaimiento |
|---|---|---:|---:|
| Q, K, V y salida de atención | NorMuon V5, 5 iteraciones | 0,010 | 0,02 |
| Gate, up y down de cada experto | NorMuon V5, 3 iteraciones | 0,0125 | 0,02 |
| Embedding de entrada | AdamW | 0,007 | 0,10 |
| Tablas PLE y de n-gramas | AdamW | 0,007 | 0 |
| Router | AdamW | 0,001 | 0,01 |
| Proyecciones de memoria, salida y copia | AdamW | 0,0014 | 0,10 |
| Normas y temperatura de copia | AdamW | 0,008 | 0 |

El control pasa las dos primeras filas a AdamW con LR 0,0014 y decaimiento 0,10. AdamW usa β₁ = 0,9 y β₂ = 0,96^(40/100). Se recorta la norma global a 1. La implementación propia de [NorMuon](https://arxiv.org/abs/2510.05491) conserva la agrupación aleatoria reproducible de tres cabezas Q por grupo, momento Nesterov de 0,85 a 0,95 con adaptación 0,05, β₂ = 0,95^(40/64), estadísticas del gradiente, fuerza 0,25, suelo relativo 10⁻⁴ y restauración de la norma de Frobenius. El paso se escala por max(1, √(salida/entrada)). Si un experto carece de gradiente, solo decae su momento en V5.

Se usa [WSD](https://arxiv.org/abs/2404.06395) común a todos los grupos. La subida lineal ocupa 420 pasos, el pico se mantiene hasta el paso 33.600 y los 8.400 finales siguen `1 − 0,97 √u`, con u el progreso de esa fase. El [estudio de enfriamiento](https://arxiv.org/abs/2405.18392) motiva la caída de raíz cuadrada del 20 %. Se conserva un suelo del 3 % y se exporta la EMA con peso nuevo max(1/paso, 0,005).

## Cómo se eligió la receta

Trasladamos los hiperparámetros del modelo anterior. No se han vuelto a optimizar para las 32 rutas ni para el horizonte de 42.000 pasos.

El [piloto reducido](pilot.py) usa tres capas, ancho 192, tres cabezas Q y una KV, expertos de ancho 160, 16 rutas top-2 y las tablas léxicas originales. Son 200 pasos de cuatro filas en una GTX 1060 con FP32. Usa las primeras 800 filas en orden, sin abreviar la ventana ni cambiar el tokenizador. Mantiene los β por actualización del lote nominal de 40 y comprime WSD a 200 pasos. No emplea el examen, selección de ejemplos ni EMA para elegir la receta. Los archivos de diagnóstico quedan en `resultados/qwen-pilot/`.

```bash
python qwen_moe/pilot.py original proposal fast routing memory schedule expert_low expert_high balanced hybrid gentle --seed 101
python qwen_moe/pilot.py original balanced hybrid --seed 202
python qwen_moe/pilot.py original balanced hybrid --seed 303
```

La métrica del piloto es la pérdida de lenguaje en nats por token antes de la actualización, sin sumar la pérdida auxiliar. Se promedian los últimos 40 pasos y se contrasta el resultado con los últimos 100. La carga es la mediana de la mayor razón de asignaciones frente al reparto uniforme por paso durante los últimos 40. Estos diagnósticos miden el aprendizaje inicial en un modelo reducido. No equivalen al BPB ni permiten predecirlo.

En la semilla 101 se probaron 11 configuraciones. La primera propuesta conjunta (`proposal`) empeoró la pérdida frente a la original (5,65495 frente a 5,64126). La variante `routing` redujo la pérdida a 5,63235, pero elevó la carga máxima mediana a 5,648 veces la media. Repetimos las dos alternativas con ajuste más rápido del sesgo y el control con dos semillas adicionales. Todas las ejecuciones de la tabla activaron los 16 expertos por capa en cada uno de los últimos 40 pasos.

| Receta | NLL 101 | NLL 202 | NLL 303 | Media 40 pasos | Media 100 pasos | Carga máxima mediana, media entre semillas |
|---|---:|---:|---:|---:|---:|---:|
| original | 5,64126 | 5,62277 | 5,63016 | 5,63140 | 5,74194 | 2,427 |
| balanced | 5,63720 | 5,62105 | 5,62878 | 5,62901 | 5,73832 | 2,184 |
| hybrid | 5,63619 | 5,61894 | 5,62286 | 5,62600 | 5,73578 | 2,818 |

Elegimos `hybrid` como `tuned`. Mejoró la pérdida media en 0,00540 nats por token frente a `original`. La ventaja es pequeña. La receta `balanced` usa el mismo ajuste con auxiliar 0,01 y repartió mejor las asignaciones. Para reproducirla, añade `--aux-loss 0.01` a la receta ajustada y elige una salida independiente. Las tres semillas comparten las mismas filas. La prueba no mide la variabilidad entre corpus ni el rendimiento de la arquitectura completa.

La opción `--recipe original` conserva LR de expertos 0,010, subida del 2 %, auxiliar 0,01 y sesgo 0,001 que se congela tras el 90 %. Se pueden sobreescribir los valores con `--lr-experts`, `--lr-ple`, `--lr-lexical`, `--beta2`, `--warmup`, `--cooldown`, `--aux-loss`, `--router-gamma` y `--[no-]router-taper`. La LR de expertos regula tanto el paso como el decaimiento de sus matrices en V5. El control AdamW conserva la LR 0,0014 de estas matrices. Las dos recetas comparten el presupuesto y los cortes. Para reanudar una ejecución del código anterior, usa [su cuaderno original](https://github.com/maarcoscuesta18/parametro-golfo/blob/c56572eedfbddbcac09d49c7978d16e51c28cf74/colab_qwen_moe_v5.ipynb).

## Datos, cortes y cómputo

Se consumen una sola vez las primeras 1.680.000 filas en orden de [parametro-golfo-train](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285), revisión `afaac338583a34e7437504a26f2bfb12f7424285`. Se verifica el SHA-256 del tokenizador y de cada Parquet al abrirlo. Se leen tres archivos completos y las primeras 180.000 filas del cuarto. Al reanudar, el lector salta hasta la primera fila del paso pendiente y carga por grupos para limitar la RAM. Entrada y objetivo son los 1.000 primeros y los 1.000 últimos tokens de cada fila de 1.001. El lote de 40 y el microlote de 20 dan 42.000 actualizaciones con la semilla 101.

| Corte | Paso | Tokens |
|---|---:|---:|
| ck_010 | 4.200 | 168.000.000 |
| ck_025 | 10.500 | 420.000.000 |
| ck_050 | 21.000 | 840.000.000 |
| ck_075 | 31.500 | 1.260.000.000 |
| ck_100 | 42.000 | 1.680.000.000 |

El recuento incluye las tablas completas en las dos cifras. Hay 139.627.908 parámetros totales y 29.035.908 activos tras descontar 30 expertos por capa. El control de 6 × activos × tokens da 292,682 PFLOP. La segunda comprobación, por operaciones estimadas, da **272,987 PFLOP con V5** y **244,602 PFLOP con AdamW** en una GPU. Cada ejecución debe cumplir ambas cotas de 300 PFLOP. Se igualan tokens, sin gastar la diferencia del control en datos adicionales.

| Operaciones en una GPU con V5 | PFLOP aproximados |
|---|---:|
| Proyecciones, router y puntero | 182,991 |
| Atención causal y recomputación | 45,204 |
| Reserva de atención por teselas | 8,067 |
| Escalares del modelo e índices | 8,088 |
| Newton–Schulz y escalares V5 | 28,549 |
| AdamW, recorte y EMA | 0,088 |

El [desglose ejecutable](train.py) aplica seis operaciones por peso de proyección activo y token, excluye tablas consultadas por índice y añade la matriz completa de puntuaciones del puntero. Para T tokens, ancho d y L capas, QK y AV causales más la recomputación de QK suman 7(T+1)dL por token. Se reserva además el coste de redondear a teselas de 128 con la diagonal completa. Por matriz de lados a ≤ b, [Newton–Schulz](optim.py) cuesta 2s a²(2b+a) en s iteraciones y se incluye para todos los expertos. Las reservas escalares cubren normalizaciones, activaciones, enrutamiento, índices, pérdidas y actualizaciones. No se descuenta por precisión. Es una estimación de entrenamiento, sin E/S ni evaluación. El proyecto aún no fija una fórmula definitiva para MoE.

## Evaluación y envío

Repite el comando original para reanudar. Se guardan `resume.pt`, `receta.json`, `log.jsonl`, cinco carpetas Hugging Face en safetensors y `resumen.json`. El resumen incluye tokens por segundo, horas de GPU y pico de VRAM. Carga únicamente el código que hayas revisado.

```bash
run=resultados/qwen-mini-v5-sparse-tuned/s101
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$run" --salida "$run/eval" \
  --model-args-extra trust_remote_code=True,dtype=float32 --batch-size 8
```

La herramienta oficial verifica cada carpeta y evalúa con ventana de 1.000 y `prefix_token_id=1`. Usa BPB v1.2 con ES/CA/GL/EU al 40/20/20/20 %. El examen queda excluido del entrenamiento y de la selección de datos. Para comparar, utiliza el BPB ponderado final de ambas ejecuciones y repite en tres semillas antes de atribuir una mejora general.

Esta rama no envía resultados. Sigue la [guía de envío](../leaderboard/README.md) cuando estén los cinco JSON y pesos. Usa `leaderboard/preparar_envio.py`, revisa en el borrador el campo de activos (el generador presupone un denso), la revisión del dataset, el cómputo y sus fórmulas, los autores, las revisiones públicas y la receta. Valida con `leaderboard/generar.py --comprobar`. El envío requiere una PR separada de la de código con su plantilla. Conserva los artefactos en `resultados/`, fuera de Git.

## Atribuciones

Código derivado del [entrenador, optimizador, pruebas y puntero de Cauce-MoE V5](https://github.com/maarcoscuesta18/parametro-golfo/tree/00bd59735920bd9d43cd40ffd802cd1a82ab56c0/cauce_moe) de maarcoscuesta18 y de [Cauce Léxico de EduardGilM](https://github.com/cervanteslabs/parametro-golfo/pull/48), bajo la [licencia Apache-2.0 del proyecto](../LICENSE). Se mantienen las [atribuciones de los datos y del examen](../README.md#licencia-y-contribuciones). Las referencias de arquitectura e hiperparámetros anteriores describen ideas adaptadas al presupuesto local.
