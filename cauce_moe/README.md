# Cauce-MoE con NorMuon V5 para Minigolfo

Desde la raíz, con el entorno de [AGENTS.md](../AGENTS.md), PyTorch con CUDA y Linux, elige un comando de entrenamiento por ejecución. Para Colab usa el [cuaderno de A100](../colab_cauce_moe_v5.ipynb).

```bash
python cauce_moe/test_cauce_moe.py -v
python cauce_moe/train.py --plan

torchrun --nproc_per_node=4 cauce_moe/train.py
torchrun --standalone --nproc_per_node=1 cauce_moe/train.py
python cauce_moe/train.py
```

El lote global de 40 filas consume las primeras 500.000 filas en orden de [parametro-golfo-train](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train), revisión `afaac338583a34e7437504a26f2bfb12f7424285`. Se verifican el Parquet y el tokenizador oficial por SHA-256. Cada fila aporta 1.000 predicciones a partir de 1.001 tokens. Los 12.500 pasos suman **500.000.000 tokens**.

| Corte | Paso | Tokens |
|---|---:|---:|
| ck_010 | 1.250 | 50.000.000 |
| ck_025 | 3.125 | 125.000.000 |
| ck_050 | 6.250 | 250.000.000 |
| ck_075 | 9.375 | 375.000.000 |
| ck_100 | 12.500 | 500.000.000 |

Cada GPU recibe las filas `rank::world` del lote global. El microlote automático es el mayor divisor del lote local hasta 20, es decir, 20 en una A100 y 10 en cuatro. Si falta memoria, reduce `--micro` antes de empezar. También se admite `--lote 25` en una GPU. El lote debe dividir las 500.000 filas, ser múltiplo del número de GPU y producir un número de pasos divisible por 20.

## Arquitectura y entrenamiento

Hay 12 bloques de ancho 768 con 12 cabezas Q y 4 KV, RoPE, normalización QK, XSA, puertas y residuo de valor. Se combinan una tabla de pares de 65.536 × 64, mezcla con el token anterior, saltos U-Net interiores y un puntero causal de copia de 4 cabezas × 32 limitado al documento. Cada bloque aplica un MLP compartido de ancho 768 y dos de 16 expertos ReLU² de ancho 576. Son **232.771.456 parámetros totales y 84.135.808 activos** por token, contando las tablas completas en ambas cifras.

El router sigmoide selecciona en FP32. El sesgo afecta a la selección y la mezcla normaliza las puntuaciones originales. En CUDA se ordenan las asignaciones y se multiplican bloques con relleno acotado, sin descartar tokens ni leer tamaños de expertos en la CPU. En CPU se usan vistas con `unbind`. DDP acumula gradientes locales hasta el último microlote, suma los recuentos de cada capa y actualiza el mismo sesgo en todas las réplicas. El ajuste del sesgo se congela durante el último 10 %. El rango cero mantiene y exporta la EMA con factor `max(1/paso, 0.005)`.

| Parámetros | Optimizador | LR máximo | Decaimiento desacoplado |
|---|---|---:|---:|
| Q, K, V, proyección de salida de atención, shared_up y shared_down | NorMuon V5, 5 iteraciones | 0,010 | 0,02 |
| w_up y w_down de cada experto | NorMuon V5, 3 iteraciones | 0,010 | 0,02 |
| tokens | AdamW | 0,007 | 0,10 |
| pairs | AdamW | 0,006 | 0,08 |
| router.weight | AdamW | 0,003 | 0 |
| head, pointer, pointer_mix, gate de copia, lexproj y lexgate | AdamW | 0,0014 | 0,10 |
| lag, mix, unet, gain, v_mix, puertas de atención y pointer_temp | AdamW | 0,008 | 0 |

NorMuon agrupa Q en permutaciones reproducibles de seis cabezas y procesa K y V de GQA enteras. Usa momento adaptativo (`--adapt 0.05`), estadísticas del gradiente, β₂ = 0,95^(lote/64), suelo relativo 10⁻⁴, `--strength 0.25` y restauración de la norma de Frobenius. El LR 0,010 conserva la escala de Cauce `max(1, √(m/n))` para matrices de salida × entrada. La escala Moonlight de la referencia, `0.2 √max(m,n)`, multiplicaría por 5,54 el paso de una matriz cuadrada de ancho 768 al mismo LR. Se mantienen los polinomios originales de Cauce-MoE por defecto (`--refine 0`). Con `--refine 1` el último usa coeficientes (1,875, −1,25, 0,375). `--max-ratio 0` desactiva el límite relativo. Un valor positivo limita la norma del paso antes del decaimiento a esa fracción de la norma de cada matriz no nula.

Con gradiente global exactamente cero en una matriz de experto, solo decae el momento. Se congelan su varianza y sus pesos, incluido el decaimiento. Se conserva el historial al reactivarse.

## Cómputo

El plan valida por separado **6 × activos × tokens = 252.407.424.000.000.000 FLOPs** y el desglose de operaciones. Ambos deben caber en 300 PF (1 PF = 10¹⁵ FLOPs). El desglose es una estimación conservadora del entrenamiento, sin descuentos por precisión. No incluye evaluación, E/S ni transferencias entre dispositivos.

| Operación | PF, 1 GPU | PF, 4 GPU |
|---|---:|---:|
| Modelo sin tablas indexadas, router ni puntero | 200,737152 | 200,737152 |
| GEMM del router | 0,442368 | 0,442368 |
| Proyecciones, mezcla, puerta y QK denso del puntero | 1,280256 | 1,280256 |
| QK y AV causales | 27,675648 | 27,675648 |
| Recomposición de QK en el backward de FlashAttention | 4,612608 | 4,612608 |
| Relleno de expertos | 3,1595692032 | 3,4908143616 |
| Escalares del modelo | 4,018688 | 4,018688 |
| Newton–Schulz | 27,4974375936 | 27,4974375936 |
| Escalares de NorMuon | 0,2332164096 | 0,720175104 |
| AdamW y recorte | 0,0352259456 | 0,1409037824 |
| EMA | 0,0087289368 | 0,0087289368 |
| Índices | 0,001552 | 0,001552 |
| **Total** | **269,7024500888** | **270,6263317784** |

- Para las proyecciones se cuentan seis operaciones por peso activo y token. Las consultas de tablas se cuentan aparte. Con contexto T, ancho d y L capas, la atención causal cuesta `6(T+1)dL` por token y la recomputación añade `(T+1)dL`. El entrenamiento permite solo SDPA Flash o eficiente. El puntero calcula sus cuatro matrices completas antes de aplicar la máscara.
- Para A asignaciones, E expertos y bloques de B filas, se procesan `floor((A+E(B−1))/B) × B` filas por microlote y capa. Se cobran ambas proyecciones de cada fila de relleno. La reserva por token y capa cubre 256 operaciones por canal, 16 por activación MLP, 32 por puntuación de atención y 256 por experto para despacho, normalización, puertas y softmax. Se suman 32 por logit y por puntuación del puntero, además de 32 índices por token y 128 por asignación y capa.
- Newton–Schulz cuesta `2s a²(2b+a)` por matriz, con lados a ≤ b y s iteraciones. Se incluyen incluso los expertos inactivos. Cada GPU procesa una parte de las matrices y comparte los resultados mediante `all_gather`. Se reservan `8 + 6s + 64 × GPU` operaciones escalares por elemento, 32 por parámetro AdamW y 8 por parámetro para recorte en cada réplica. La EMA cuesta tres por elemento, incluidos los sesgos del router.

## Recuperar y evaluar

Repite el comando con la misma receta y el mismo código. El rango cero escribe en `resultados/cauce-moe-v5/s101` por defecto. Cada `--resume-every 500` pasos y antes de exportar, sustituye `resume.pt` mediante un temporal contiguo. Con `--tmp-dir /tmp` serializa primero en almacenamiento local y luego copia al temporal de destino. Al volver, recorta el registro al último paso guardado, elimina exportaciones temporales y reconstruye cualquier exportación pendiente. Antes de la primera instantánea se reinicia desde el paso cero.

Para una prueba separada usa `--hasta 100 --salida resultados/cauce-prueba`. El cuaderno recarga `prueba_100` y comprueba la evaluación con `--limit 2`. Reserva al menos 12 GiB libres en Drive y fija el commit con `COMMIT_SHA` para repetir la ejecución.

Para evaluar los cinco cortes completos, usa carpetas nuevas. El código personalizado debe proceder de una revisión de confianza.

```bash
run=resultados/cauce-moe-v5/s101
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python -m lm_eval --model hf --model_args pretrained=$run/$ck,trust_remote_code=True,prefix_token_id=1,dtype=float32 \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size auto --output_path "$run/eval/$ck"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$run/eval/$ck"
done
```

El BPB ponderado usa ES/CA/GL/EU con pesos 0,4/0,2/0,2/0,2. Para publicar resultados sigue la [guía de envío](../leaderboard/README.md).

## Atribuciones

Esta variante parte de [Cauce Léxico de EduardGilM, PR #48](https://github.com/cervanteslabs/parametro-golfo/pull/48), incluidas las ideas de Bigram Hash, SmearGate, XSA, puntero de copia y EMA. Los residuos de valor (Ve) y las conexiones U-Net se inspiran en [modded-nanogpt](https://github.com/KellerJordan/modded-nanogpt). El equilibrio de carga sin pérdida auxiliar sigue [DeepSeek-V3](https://github.com/deepseek-ai/DeepSeek-V3). El optimizador adapta NorMuon y las convenciones de la rama `normuon` de este proyecto a GQA y a los expertos apilados.
