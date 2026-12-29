# Cauce Léxico + Muon²-F V6 (Stage 1)

Esta rama parte de [Cauce Léxico (PR #48)](https://github.com/cervanteslabs/parametro-golfo/pull/48) (`1,0387` BPB en MiniGolfo) y sustituye únicamente el optimizador matricial Muon estándar por **Muon²-F V6** vectorizado por capas (`--lexico --muon2f`).

## Qué cambia respecto a Cauce Léxico (PR #48)

- **Arquitectura intacta**: mismo `CauceLM` de `97.989.712` parámetros (`modeling_cauce.py` sin cambios), misma tabla de pares `65.536 × 64`, XSA, atención con puertas, puntero de copia (`× 1,65`), lote global `25` (`20.000` pasos), EMA (`máx(1/paso, 0,005)`) y el mismo AdamW multi-LR para el 30,2 % de parámetros fuera de los bloques.
- **Muon²-F V6 vectorizado en `cauce/optim.py`** (sobre el 69,8 % de parámetros en matrices 2D de los 12 bloques):
  1. **Precondicionamiento factorizado fila/columna antes de Newton–Schulz** (ec. 16 de Muon²-F) con `β₂ = 0,95^(25/64) ≈ 0,9802` para mantener el horizonte de `~1,28M` tokens de V6 al pasar de `batch=64` a `batch=25`.
  2. **Separación de Q, K y V + grupos aleatorios de 6 cabezas en Q/K y V entera** (apilado en lote entre las 12 capas).
  3. **Refinamiento final de Newton–Schulz** (`1,875, -1,25, 0,375` en el 5.º paso).
  4. **Momento Nesterov adaptativo** (`adapt = 0,05`) y **límite relativo por proyección** (`max_ratio = 0,02`).
  5. **Escalado RMS de Moonlight calibrado a Cauce Léxico**: `lr_matriz = 0,0018` (`RMS ≈ 0,00036`, equivalente a `0,010` en Cauce) y `wd_matriz = 0,10`.
- **Menos FLOPs que PR #48**: al dividir QKV `(2304 × 768)` en 4 grupos Q/K `(384 × 768)` + V `(768 × 768)`, los FLOPs totales bajan de `296,88 PF` a **`295,28 PF`** (`4,72 PF` de margen bajo el tope de `300 PF`).

## Ejecución local o en Google Colab

### Inspeccionar plan y FLOPs sin GPU

```bash
python cauce/train.py --lexico --muon2f --plan
```

### Pruebas locales

```bash
python cauce/test_cauce.py
```

### Entrenamiento MiniGolfo (Stage 1)

```bash
python cauce/train.py --lexico --muon2f --semilla 101 --micro 25
```

### Evaluación de los cinco cortes

```bash
run=resultados/cauce-lexico-muon2f/s101
for ck in ck_010 ck_025 ck_050 ck_075 ck_100; do
  python -m lm_eval --model hf --model_args pretrained=$run/$ck,trust_remote_code=True,prefix_token_id=1,dtype=float32 \
    --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks --batch_size 16 --output_path "$run/eval/$ck"
  python evals/bpb_heldout/tools/bpb_ponderado.py "$run/eval/$ck"
done
```
