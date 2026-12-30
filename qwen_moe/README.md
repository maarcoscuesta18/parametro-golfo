# Qwen Mini MoE v2 para Minigolfo · 864 M de tokens

[Abrir en Colab](https://colab.research.google.com/github/maarcoscuesta18/parametro-golfo/blob/qwen3-moe-v2-normuon-v5/colab_qwen_moe_v2.ipynb) · [Cuaderno de una celda](../colab_qwen_moe_v2.ipynb) · [Reglas de Minigolfo](../README.md#reglas)

Elige una A100, pulsa **Ejecutar todas** y autoriza Drive. El [entrenador fijado](https://github.com/maarcoscuesta18/parametro-golfo/commit/1810e0820bb8c16150587e0699ea364ed3e16262) usa la receta `balanced_decay` elegida en la A100 para la versión anterior. V2 sale directamente a entrenamiento completo, sin barrido ni prueba de velocidad previa. Falta medir su BPB y rendimiento. Para continuar el experimento de 1.680 M usa el [cuaderno anterior](https://colab.research.google.com/github/maarcoscuesta18/parametro-golfo/blob/qwen3-moe-sparse-v5/colab_qwen_moe_v5.ipynb) en su propia sesión.

Reserva 20 GiB en Drive. Se guarda el estado cada 1.080 pasos bajo `MyDrive/parametro-golfo/resultados/1810e0820bb8/`. Tras una desconexión, vuelve a ejecutar la celda para reanudar desde el último estado guardado. Se empieza con microlote 40. Si falta memoria antes del primer guardado, se reinicia con 20 en una carpeta distinta y se mantiene el lote global de 40. El microlote influye en la pérdida auxiliar del router. La estimación de tiempo del paso 50 excluye los primeros 25 pasos y la evaluación.

## Hipótesis y referencias

A igual límite de cómputo, V2 invierte más operaciones por token en el tronco y los expertos. La versión anterior utilizaba 29,04 M de parámetros activos y 3,36 pasadas. V2 usa 53,23 M y 1,728 pasadas. El cambio conjunto de tamaño, dispersión y repeticiones impide atribuir una diferencia a un único factor.

- [Jha et al.](https://arxiv.org/abs/2609.11917) observaron mayor sensibilidad de los MoE a las repeticiones con mayor dispersión. El estudio parte de 80 M de parámetros activos. Reducir las repeticiones aquí es una hipótesis que se debe comprobar.
- [Stack3](https://github.com/cervanteslabs/parametro-golfo/pull/166) aporta una referencia cercana de 12 capas, ancho 512, GQA 8/4 y 16 expertos top-2. Su experto compartido y su salida son distintos. [Pícaro v3](https://github.com/cervanteslabs/parametro-golfo/pull/170) explora 1,5 pasadas con un modelo más profundo. Ambas entradas figuran sin verificar en la [clasificación consultada](https://github.com/cervanteslabs/parametro-golfo/blob/3a335632286dea1b2c0f6e476f592f4a0c360289/leaderboard/LEADERBOARD.md).
- Las matrices gate y up se almacenan juntas por experto. Una vista permite calcular ambas con una multiplicación y mantener dos matrices independientes para Newton–Schulz. Se conservan los tamaños variables de cada grupo sin descartar tokens. La [documentación de PyTorch](https://docs.pytorch.org/docs/main/generated/torch.nn.functional.grouped_mm.html) describe `grouped_mm`, pero hay [versiones con una ruta lenta en A100](https://github.com/pytorch/pytorch/issues/169970). Esta implementación utiliza `F.linear`. La mejora de velocidad queda por medir.

## Arquitectura y fuentes

Se inicializa aleatoriamente un modelo causal de texto. No se importan pesos, tokenizadores ni corpus de Qwen. La arquitectura es experimental y no tiene compatibilidad de pesos con los modelos de Alibaba.

- El [informe de Qwen3](https://arxiv.org/abs/2505.09388) y la [configuración 30B-A3B](https://huggingface.co/Qwen/Qwen3-30B-A3B-Base/blob/main/config.json) motivan GQA sin sesgo, pre-RMSNorm, normalización aprendida de Q/K, RoPE, SwiGLU, pesos de salida independientes y expertos sin rama compartida. Con ventana fija de 1.000 se conserva la atención causal completa y la base RoPE 10.000 de Cauce. Se usan 12 capas de ancho 512, 8 cabezas Q y 4 KV de dimensión 64. Cada capa activa dos de 16 expertos de ancho 576 por token. Es una reducción de escala para este presupuesto.
- [Qwen4](https://huggingface.co/blog/qwen4) combina Gated DeltaNet y atención dispersa para secuencias largas. Añadir esos dos mecanismos dificultaría atribuir los resultados y exigiría otra auditoría del cómputo. De Qwen4 se toma la idea de memoria de bigramas y trigramas en el segundo bloque. Dos índices por orden consultan cuatro bancos independientes de 32.768 × 16 y una puerta contextual regula la inyección. Al encontrar EOS se reinicia el historial de índices. Las colisiones son posibles.
- Las entradas por capa (PLE) se inspiran en [Gemma 3n](https://huggingface.co/docs/transformers/model_doc/gemma3n). Cada token consulta una tabla de 16.384 × 192. Cada bloque recibe 16 componentes propios, aplica una puerta SiLU condicionada por el estado y proyecta al residual. Un puntero causal adicional de 4 × 32 mezcla la predicción del vocabulario con copias del documento actual. Las claves y los valores solo usan el prefijo observado, sin estado entre filas.
- El router selecciona en FP32 los dos mayores logits ajustados con el sesgo de carga y normaliza los logits originales seleccionados mediante softmax. Se ordenan las asignaciones y se ejecutan matrices sin rellenar ni descartar tokens. La referencia heredada conserva de V5 la pérdida auxiliar por capa y microlote, de tipo [Switch](https://arxiv.org/abs/2101.03961), con coeficiente 0,01. El ajuste de sesgo inspirado en [DeepSeek-V3](https://arxiv.org/abs/2412.19437) es 0,005 por paso y disminuye linealmente a cero durante el último 35 %. Es una adaptación de balance para el experimento.

## Hiperparámetros

Los valores corresponden a la referencia `balanced_decay`. Consulta la receta efectiva en `receta.json`. Los picos del tronco, las normas, el router y la salida proceden de [Cauce-MoE con NorMuon V5](https://github.com/maarcoscuesta18/parametro-golfo/tree/00bd59735920bd9d43cd40ffd802cd1a82ab56c0/cauce_moe). Para la memoria se prueba el multiplicador 5 sobre 0,0014 sin decaimiento, inspirado en [Engram](https://arxiv.org/abs/2601.07372).

| Parámetros | Optimizador | LR pico | Decaimiento |
|---|---|---:|---:|
| Q, K, V y salida de atención | NorMuon V5, 5 iteraciones | 0,010 | 0,02 |
| Gate, up y down de cada experto | NorMuon V5, 3 iteraciones | 0,0125 | 0,02 |
| Embedding de entrada | AdamW | 0,007 | 0,10 |
| Tablas PLE y de n-gramas | AdamW | 0,007 | 0 |
| Router | AdamW | 0,001 | 0,01 |
| Proyecciones de memoria, salida y copia | AdamW | 0,0014 | 0,10 |
| Normas y temperatura de copia | AdamW | 0,008 | 0 |

El control pasa las dos primeras filas a AdamW con LR 0,0014 y decaimiento 0,10. AdamW usa β₁ = 0,9 y β₂ = 0,96^(40/100). Se recorta la norma global a 1. La implementación propia de [NorMuon](https://arxiv.org/abs/2510.05491) conserva la agrupación aleatoria reproducible de cuatro cabezas Q por grupo, momento Nesterov de 0,85 a 0,95 con adaptación 0,05, β₂ = 0,95^(40/64), estadísticas del gradiente, fuerza 0,25, suelo relativo 10⁻⁴ y restauración de la norma de Frobenius. El paso se escala por max(1, √(salida/entrada)). Si un experto carece de gradiente, solo decae su momento en V5.

Se usa [WSD](https://arxiv.org/abs/2404.06395) común a todos los grupos. La subida lineal ocupa 216 pasos, el pico se mantiene hasta el paso 14.040 y los 7.560 finales siguen `1 − 0,97 √u`, con u el progreso de esa fase. El [estudio de enfriamiento](https://arxiv.org/abs/2405.18392) motiva la forma de la caída. La duración del 35 % procede de la selección anterior. Se conserva un suelo del 3 % y se exporta la EMA con peso nuevo max(1/paso, 0,005).

## Datos y cómputo

Solo se lee el primer Parquet de [parametro-golfo-train](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train/tree/afaac338583a34e7437504a26f2bfb12f7424285). El lector comprueba los SHA-256 del tokenizador y del fichero. Recorre las primeras 500.000 filas en orden y vuelve a la primera para leer 364.000 más sin barajar. Cada fila de 1.001 tokens aporta 1.000 predicciones. Se mantienen los estados del optimizador y de WSD al reiniciar el lector.

| Corte | Paso | Tokens | Filas distintas | Lecturas repetidas |
|---|---:|---:|---:|---:|
| ck_010 | 2.160 | 86.400.000 | 86.400 | 0 |
| ck_025 | 5.400 | 216.000.000 | 216.000 | 0 |
| ck_050 | 10.800 | 432.000.000 | 432.000 | 0 |
| ck_075 | 16.200 | 648.000.000 | 500.000 | 148.000 |
| ck_100 | 21.600 | 864.000.000 | 500.000 | 364.000 |

Hay **201.868.292 parámetros totales y 53.232.644 activos** al descontar 14 expertos por capa y contar las tablas completas. El cálculo 6 × activos × tokens da 275,958 PFLOP. La estimación por operaciones con una GPU da **290,894 PFLOP** con V5 y 256,191 con el control AdamW. El entrenador rechaza configuraciones que superen 300 PFLOP en cualquiera de las dos comprobaciones.

El [desglose ejecutable](train.py) aplica seis operaciones por peso de proyección activo y token, excluye tablas consultadas por índice y añade la matriz completa de puntuaciones del puntero. Para T tokens, ancho d y L capas, QK y AV causales más la recomputación de QK suman 7(T+1)dL por token. Se reserva además el coste de redondear a teselas de 128 con la diagonal completa. Por matriz de lados a ≤ b, [Newton–Schulz](optim.py) cuesta 2s a²(2b+a) en s iteraciones y se incluye para todos los expertos. Las reservas escalares cubren normalizaciones, activaciones, enrutamiento, índices, pérdidas y actualizaciones. No se descuenta por precisión. Es una estimación de entrenamiento, sin E/S ni evaluación. El proyecto aún no fija una fórmula definitiva para MoE.

## Reproducción y evaluación

Desde la raíz, con el [entorno oficial](../AGENTS.md), la planificación y las pruebas funcionan sin entrenar el modelo completo.

```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
python -m unittest discover -s tests -v
python qwen_moe/test_qwen_moe.py -v
python qwen_moe/train.py --v2 --recipe balanced_decay --micro 40 --plan
```

Para reproducir el entrenamiento en una A100 con BF16 y SDPA fusionada se puede ejecutar lo siguiente. El control opcional usa `--adam-only` con otra carpeta y los mismos datos, semilla, lote y calendario. El cuaderno ejecuta solo V5. El piloto de desarrollo en `sparse_pilot.py` queda fuera de esta receta.

```bash
run="resultados/qwen-mini-v2-v5-balanced_decay-s101-m40"
python qwen_moe/train.py --v2 --recipe balanced_decay --semilla 101 --micro 40 --resume-every 1080 --salida "$run"
python evals/bpb_heldout/tools/evaluar_ejecucion.py "$run" --salida "$run/eval" \
  --model-args-extra trust_remote_code=True,dtype=float32 --batch-size 8
```

La herramienta oficial verifica cada carpeta y evalúa con ventana de 1.000 y `prefix_token_id=1`. Usa BPB v1.2 con ES/CA/GL/EU al 40/20/20/20 %. El examen queda excluido del entrenamiento y de la selección de datos. Para comparar, utiliza el BPB ponderado final de ambas ejecuciones y repite en tres semillas antes de atribuir una mejora general.

Esta rama no envía resultados. Sigue la [guía de envío](https://github.com/cervanteslabs/parametro-golfo/blob/3a335632286dea1b2c0f6e476f592f4a0c360289/leaderboard/README.md) cuando estén los cinco JSON y pesos. Usa `leaderboard/preparar_envio.py`, revisa en el borrador el campo de activos (el generador presupone un denso), la revisión del dataset, el cómputo y sus fórmulas, las filas repetidas, los autores, las revisiones públicas y la receta. Valida con `leaderboard/generar.py --comprobar`. El envío requiere una PR separada de la de código con la [plantilla vigente](https://github.com/cervanteslabs/parametro-golfo/blob/3a335632286dea1b2c0f6e476f592f4a0c360289/.github/PULL_REQUEST_TEMPLATE/envio.md) y declara 364.000 filas repetidas para esta ejecución completa. Conserva los artefactos en `resultados/`, fuera de Git.

## Atribuciones

Código derivado del [entrenador, optimizador, pruebas y puntero de Cauce-MoE V5](https://github.com/maarcoscuesta18/parametro-golfo/tree/00bd59735920bd9d43cd40ffd802cd1a82ab56c0/cauce_moe) de maarcoscuesta18 y de [Cauce Léxico de EduardGilM](https://github.com/cervanteslabs/parametro-golfo/pull/48), bajo la [licencia Apache-2.0 del proyecto](../LICENSE). Se mantienen las [atribuciones de los datos y del examen](../README.md#licencia-y-contribuciones). Las referencias de arquitectura e hiperparámetros anteriores describen ideas adaptadas al presupuesto local.
