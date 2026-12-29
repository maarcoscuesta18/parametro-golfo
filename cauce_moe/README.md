# Stage 2: Cauce-MoE + 100% NorMuon V5 (MiniGolfo)

Combina la arquitectura de [Cauce Léxico (PR #48, `1,0387` BPB)](https://github.com/cervanteslabs/parametro-golfo/pull/48) con **MoE fino sin pérdida auxiliar**, **GQA-4**, **residuo de valor (`Ve`)**, **saltos U-Net**, **puntero de copia multicabeza (4 × 32)** y **100 % NorMuon V5** sobre todas las matrices 2D del tronco y todos los expertos MoE.

## Arquitectura y presupuesto

| Campo | Valor |
|---|---:|
| Capas / ancho / cabezas Q / cabezas KV | 12 / 768 / 12 / 4 (GQA-4) |
| MLP MoE por capa | 1 compartido (768) + top-2 de 16 expertos (640), `ReLU²` |
| Puntero causal | 4 cabezas × 32 con temperatura aprendida (inicial `1,65`) y mezcla por token |
| Memoria léxica | Pares `65.536 × 64` + `lag` + `mix` + `Ve` + saltos U-Net |
| Parámetros totales / activos | **~251,7 M** totales / **~86,5 M** activos |
| Optimizador | **100 % NorMuon V5** (`strength=0,25`, suelo `1e-4`, `adapt=0,05`, escala `max(1, √(m/n))`) en tronco (`ns=5`) y en los 16 expertos (`ns=3`); AdamW en tablas léxicas/puntero/enrutador/1D |
| Presupuesto MiniGolfo | `500 M` tokens (`20.000` pasos × lote `25`), **`~290 PF < 300 PF`** |

## Comandos

```bash
python cauce_moe/test_cauce_moe.py
python cauce_moe/train.py --plan
python cauce_moe/train.py --semilla 101 --micro 25
```
