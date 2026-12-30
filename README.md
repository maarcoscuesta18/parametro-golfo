<div align="center">

# Parámetro golfo

**Mismo cómputo, mismos datos y misma evaluación para comparar arquitecturas.**

Castellano · Català · Galego · Euskara

[![Licencia Apache-2.0](https://img.shields.io/badge/licencia-Apache--2.0-blue)](LICENSE)
[![Examen BPB v1.2](https://img.shields.io/badge/examen_BPB-v1.2-informational)](evals/bpb_heldout/README.md)
![Estado: en preparación](https://img.shields.io/badge/estado-en_preparaci%C3%B3n-yellow)

[Reglas](#reglas) · [Clasificación](#clasificación-histórica) · [Datos](#datos) · [Empezar](#empezar) · [Baseline](#baseline) · [Pendiente](#pendiente) · [Contribuir](#licencia-y-contribuciones)

</div>

If you are an AI agent, read [AGENTS.md](AGENTS.md) first.

Parámetro golfo es un proyecto abierto de CervantesLabs para comparar arquitecturas de modelos de lenguaje pequeños en igualdad de condiciones. Los datos, el tokenizador, el examen y el código del [baseline](#baseline) ya están disponibles, y el resto está en [pendiente](#pendiente).

## Reglas

| | Minigolfo | Golfo |
|---|:---:|:---:|
| **Presupuesto** en FLOPs | 3 × 10¹⁷ | 1,2 × 10¹⁸ |
| **Tokens** de referencia a 100 M de parámetros | 500 M | 2.000 M |
| **Checkpoints** en millones de tokens a 100 M | 50 · 125 · 250 · 375 · 500 | 200 · 500 · 1.000 · 1.500 · 2.000 |
| **Métrica** principal | BPB ponderado | BPB ponderado |
| **COPA e IberoBench** | Opcionales | Complementarios |

La métrica principal es el BPB (bits por byte) ponderado del último checkpoint, y cuanto más bajo, mejor.

```
BPB ponderado = 0,40 × ES + 0,20 × CA + 0,20 × GL + 0,20 × EU
```

- **El límite es el cómputo.** Los 100 M son orientativos. Un Transformer denso se aproxima por 6 × N × D (parámetros por tokens). Otras arquitecturas documentan las operaciones ejecutadas, incluidas las repeticiones de bloques y los expertos activos. No hay descuentos por cuantización.
- **Datos comunes.** Todos entrenan con el [mismo dataset](#datos), en el mismo orden y con el mismo tokenizador, Minigolfo usa como máximo las primeras 500.000 filas y Golfo las 2.000.000, en orden y sin barajar. Si sobran FLOPs, se vuelve a empezar desde la primera fila y se declaran las filas repetidas.
- **Ventana de contexto.** En Minigolfo y Golfo debe mantenerse fija en **1.000 tokens**, tanto al entrenar como al evaluar cada checkpoint.
- **Checkpoints** al 10, 25, 50, 75 y 100 % del cómputo, con el BPB de cada lengua. El agregado sale de `bits_per_byte`, sin volver a ponderar por bytes.
- **COPA e IberoBench** no entran en la métrica principal. Si se ejecutan, van en zero-shot sobre el checkpoint final y se publican la semilla, las tareas, las plantillas y la versión.

Cada ejecución entrega código, configuración, semilla, checkpoints, parámetros totales y activos, tokens, FLOPs, tokens por segundo, horas de GPU, VRAM máxima y evolución del BPB. Las mejores propuestas se repiten con tres semillas.

## Clasificación histórica

La [clasificación de minigolfo](leaderboard/LEADERBOARD.md) recoge la mejor marca de cada participante entre las PR abiertas y fusionadas con resultados comprobables. Los coautores comparten la marca. Cada envío formal es una PR con su ejecución, sus parámetros y lo que aporta respecto a una base. La [guía de envío](leaderboard/README.md) explica los pasos.

## Datos

Se entrena con [**rubenfb23/parametro-golfo-train**](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train), que ya viene tokenizado y en orden. Cada fila contiene 1.001 tokens. Los primeros 1.000 son la entrada y los últimos 1.000, el objetivo. El minigolfo son como máximo las primeras 500.000 filas y el golfo las 2.000.000, siempre sin barajar. Un modelo al que le sobren FLOPs vuelve a empezar desde la primera fila en lugar de leer filas nuevas, para que Minigolfo mantenga la misma proporción entre datos y cómputo que Golfo. Fija la revisión para que todos usen exactamente los mismos datos.

```python
from datasets import load_dataset

ds = load_dataset("rubenfb23/parametro-golfo-train", split="train", streaming=True,
                  revision="afaac338583a34e7437504a26f2bfb12f7424285")
for fila in ds.take(500_000):  # minigolfo; sin take para el golfo
    x, y = fila["tokens"][:-1], fila["tokens"][1:]
```

| Lengua | Cuota | Minigolfo | Golfo |
|---|:---:|:---:|:---:|
| Castellano | 70 % | 350 M | 1.400 M |
| Catalán | 10 % | 50 M | 200 M |
| Gallego | 10 % | 50 M | 200 M |
| Euskera | 10 % | 50 M | 200 M |

En cada lengua, el 80 % es [FineWeb-2](https://huggingface.co/datasets/HuggingFaceFW/fineweb-2) y el 20 % [FineWiki](https://huggingface.co/datasets/HuggingFaceFW/finewiki). No hay inglés, código, SFT ni matemáticas especializadas. El reparto de entrenamiento (70/10/10/10) es distinto de los pesos de evaluación (40/20/20/20).

## Empezar

Evalúa un modelo causal de Hugging Face que use el [tokenizador oficial](tokenizer/spanislm-16k-baseline/README.md). Probado con Python 3.12, Linux y GPU NVIDIA.

```bash
git clone https://github.com/cervanteslabs/parametro-golfo.git
cd parametro-golfo
python3 -m venv .venv && . .venv/bin/activate
python -m pip install 'lm_eval[hf]==0.4.13' 'transformers>=4.57,<5' 'datasets<4.5' torch

lm_eval --model hf --model_args pretrained=RUTA_DEL_MODELO,prefix_token_id=1 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size auto --output_path resultados/NOMBRE
python evals/bpb_heldout/tools/bpb_ponderado.py resultados/NOMBRE
```

`prefix_token_id` es el token que el modelo vio delante de cada documento al entrenar. En este dataset cada documento termina en `<eos>` y `<bos>` no aparece, así que es 1. Usa una carpeta nueva por checkpoint. Las verificaciones y el resto de detalles están en [AGENTS.md](AGENTS.md).

### El examen

Son 600 documentos de boletines oficiales (BOE, DOGC, DOG y BOPV) y artículos recientes de Wikipedia. No salen de FineWeb-2 ni de FineWiki, están congelados con sha256 y no se pueden usar para entrenar. Consulta la [guía de evaluación](evals/bpb_heldout/README.md) y el [manifiesto](evals/bpb_heldout/data/manifest.json).

## Baseline

<img src="assets/banner.jpg" alt="Parámetro minigolfo, con don Quijote mirando un molino ante una luna en forma de pelota de golf" width="100%">

Es el modelo de referencia que hay que mejorar. Las propuestas pueden usar otra arquitectura y otro entrenamiento dentro de las reglas.

| | |
|---|---|
| Modelo | GPT denso con RoPE, GELU, Pre-LayerNorm y embeddings compartidos |
| Capas, ancho y cabezas | 12, 768 y 12 |
| MLP y contexto | 3.072 y 1.000 tokens |
| Parámetros | 97.638.912 |
| Cómputo en minigolfo | 499.968.000 tokens, 2,93 × 10¹⁷ FLOPs |
| Optimizador | AdamW, warmup y coseno, BF16 |

Con el entorno de [Empezar](#empezar), este comando descarga los datos y entrena el minigolfo en 4 GPUs.

```bash
torchrun --nproc_per_node=4 baseline/train.py
```

El minigolfo guarda sus resultados en `resultados/baseline/minigolfo/base-s101/`. Con `--etapa golfo` se guardan en `resultados/baseline/golfo/base-s101/`. La [guía del baseline](baseline/README.md#ejecutar) explica cómo separar variantes y semillas y reanudar una ejecución.

### Puntuación a mejorar

El minigolfo de referencia queda en **1,1688 de BPB ponderado**. Estos son sus cinco checkpoints, con una sola semilla.

| Tokens | ES | CA | GL | EU | Ponderado |
|---:|:---:|:---:|:---:|:---:|:---:|
| 50 M | 1,6533 | 1,8592 | 1,9561 | 2,1495 | 1,8543 |
| 125 M | 1,2605 | 1,4199 | 1,4866 | 1,6364 | 1,4128 |
| 250 M | 1,1342 | 1,2703 | 1,3304 | 1,4559 | 1,2650 |
| 375 M | 1,0736 | 1,2014 | 1,2596 | 1,3797 | 1,1976 |
| **500 M** | **1,0491** | **1,1735** | **1,2297** | **1,3424** | **1,1688** |

## Pendiente

- [x] [Corpus ordenado](https://huggingface.co/datasets/rubenfb23/parametro-golfo-train), con el script que lo genera
- [x] [Entrenamiento ejecutable](baseline/README.md)
- [x] [Puntuación de referencia del minigolfo](#puntuación-a-mejorar), con su configuración
- [ ] Puntuación de referencia del golfo
- [x] [Pesos de los checkpoints de referencia](https://huggingface.co/rubenfb23/parametro-golfo-baseline)
- [x] [Filtrado de documentos por 13-gramas antes de construir los bloques](evals/bpb_heldout/README.md#repetir-la-comprobación-de-contaminación)
- [x] URL de cada artículo de Wikipedia del examen, para la atribución
- [ ] Forma de contar los FLOPs en arquitecturas que no sean un Transformer denso

## Licencia y contribuciones

El código se publica bajo [Apache-2.0](LICENSE). Conservas los derechos sobre tus aportaciones, que se incorporan por defecto bajo la misma licencia.

Consulta [cómo contribuir](CONTRIBUTING.md) y, si usas un agente para abrir la PR, las [instrucciones para agentes](AGENTS.md).

Los datos de terceros conservan su licencia y su atribución. FineWeb-2 usa ODC-BY, FineWiki y los textos de Wikipedia usan CC BY-SA 4.0 (FineWiki también GFDL), y los boletines oficiales son textos excluidos de propiedad intelectual (art. 13 TRLPI).
