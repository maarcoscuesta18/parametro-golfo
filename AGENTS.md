# Guía para agentes

Lee antes las [reglas](README.md). Todos los comandos se ejecutan desde la raíz del repositorio y se han probado con Python 3.12 en Linux con GPU NVIDIA.

## Contribuciones

Lee [CONTRIBUTING.md](CONTRIBUTING.md) antes de proponer cambios. Usa la [plantilla de PR](.github/PULL_REQUEST_TEMPLATE.md) también desde la CLI o la API. Indica qué comprobaciones ejecutaste y conserva las atribuciones del material de terceros.

## Preparar el entorno

```bash
python3 -m venv .venv
. .venv/bin/activate
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' torch
```

Con transformers 5 la evaluación intenta descargar un kernel de activación y puede fallar, así que mantén la versión 4.

## Verificar el tokenizador y el examen

```bash
python tokenizer/spanislm-16k-baseline/verify.py
python evals/bpb_heldout/tools/verify_bpb_heldout.py
```

El primero debe imprimir `Tokenizador verificado` y el segundo `RESULTADO: ok`.

Para comprobar la evaluación y la reanudación sin GPU ni descarga de datos, ejecuta `python -m unittest discover -s tests -v`.

## Datos

El examen de BPB está en `evals/bpb_heldout/data/` y no necesita preparación. No se puede usar para entrenar.

Se entrena solo con [rubenfb23/parametro-golfo-train](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train) en la revisión `afaac338583a34e7437504a26f2bfb12f7424285`. No lo sustituyas por otros datos ni lo barajes. El minigolfo usa como máximo las primeras 500.000 filas, que están en el primer fichero, y el golfo las 2.000.000. Si sobran FLOPs, vuelve a empezar desde la primera fila y declara las filas repetidas. No leas más filas distintas.

Para descargar el minigolfo (unos 830 MB):

```bash
hf download rubenfb23/parametro-golfo-train --repo-type dataset \
  --revision afaac338583a34e7437504a26f2bfb12f7424285 \
  --include 'data/train-00000-*' --local-dir datos
```

Para el golfo, cambia el patrón por `'data/*'`. Cada fila tiene 1.001 tokens. La entrada son los 1.000 primeros y el objetivo los 1.000 últimos.

## Entrenar el baseline

```bash
torchrun --nproc_per_node=4 baseline/train.py                # resultados/baseline/minigolfo/base-s101/
torchrun --nproc_per_node=4 baseline/train.py --etapa golfo  # resultados/baseline/golfo/base-s101/
```

El script descarga el dataset por sí mismo. Para una prueba corta, añade `--pasos 40`. La ruta por defecto separa etapa, variante, semilla y pruebas cortas. Para reanudar, repite el comando original. La [guía del baseline](baseline/README.md#ejecutar) explica cómo usar `--variante`, `--semilla` y `--salida`.

La referencia del minigolfo es 1,1688 de BPB ponderado, con los detalles en la [guía del baseline](baseline/README.md). El golfo todavía no tiene puntuación de referencia, así que no la inventes.

## Evaluar un checkpoint

El checkpoint tiene que ser un modelo causal de Hugging Face guardado junto con el tokenizador oficial.

`prefix_token_id` es el token que precede a cada documento y debe ser el que el modelo vio en su entrenamiento. El dataset termina cada documento en `<eos>` y no usa `<bos>`, así que le corresponde `prefix_token_id=1`. Sin ese argumento lm-eval antepone `<bos>`.

```bash
lm_eval --model hf --model_args pretrained=RUTA_DEL_MODELO,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/NOMBRE
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/NOMBRE
```

Usa una carpeta de salida nueva por checkpoint. Para probar que todo carga, añade `--limit 2` al primer comando y usa otra carpeta de salida. El agregador exige `prefix_token_id=1` en `config.model_args` y rechaza las ejecuciones con `--limit` y los subconjuntos de `--samples` con recuentos incompletos.

lm-eval puntúa cada token una sola vez. En documentos largos, reutiliza tokens anteriores como contexto si la última ventana queda incompleta. Con la ventana fija de 1.000 tokens, esto ocurre en 419 de los 600 documentos de la v1.2.

## Qué se puede cambiar

Puedes cambiar la arquitectura, el tamaño y el entrenamiento (optimizador y schedule incluidos) dentro del presupuesto de FLOPs.

Permanecen fijos:

- El tokenizador.
- Los datos de entrenamiento y su orden.
- La ventana de contexto de 1.000 tokens en el entrenamiento y la evaluación.
- El examen, sus tareas y los pesos 0,4/0,2/0,2/0,2.
- El presupuesto y los checkpoints.

## Enviar al leaderboard

Si publicas resultados de Minigolfo en una PR, es obligatorio preparar el envío formal según la [guía de envío](leaderboard/README.md). Incluye a todos los autores, el commit del código, los pesos, los parámetros, el cómputo y los JSON de los cinco checkpoints (10, 25, 50, 75 y 100 %). Usa `leaderboard/preparar_envio.py` y valida la carpeta con `python leaderboard/generar.py --comprobar leaderboard/envios/SEMANA/NOMBRE` antes de abrir la PR.

Usa la [plantilla de envío](.github/PULL_REQUEST_TEMPLATE/envio.md). Si hay cambios de código, abre una PR de envío separada que solo añada su carpeta y enlaza ambas PR. Si faltan datos, indica qué falta y deja el envío en borrador. Nunca inventes cifras, copies puntuaciones a mano ni edites `LEADERBOARD.md`. La admisión automática de experimentos no exime a los agentes de estos pasos.

## Resultados

Guarda las salidas en `resultados/`, que Git ignora. Para compartir una ejecución, adjunta en tu pull request el JSON de lm-eval, la configuración y lo que pide el README.

No subas a Git credenciales, corpus completos ni checkpoints.
