# NorMuon V4 en Minigolfo

Este experimento mantiene el GPT de [model.py](model.py), el tokenizador y el
orden del corpus del baseline. El punto de entrada independiente conserva la
receta de la ejecución del 29 de diciembre de 2026. El archivo original
`baseline/train.py` se llama aquí `baseline/train_normuon.py` para que siga
disponible el baseline AdamW.

Desde la raíz, con el entorno del proyecto y cuatro GPU NVIDIA, ejecuta

```bash
python baseline/train_normuon.py --diagnostics-every 100 --plan
torchrun --nproc_per_node=4 baseline/train_normuon.py --diagnostics-every 100
python evals/bpb_heldout/tools/evaluar_ejecucion.py resultados/baseline/minigolfo/normuon-v4-s101 --salida resultados/eval-v4 --device cuda:0 --batch-size 1 --model-args-extra dtype=float32
```

La semilla es 101. Se consumen 7.812 lotes de 64 bloques de 1.000 tokens.
La ejecución usa BF16, recorte global de 1 y decaimiento de 0,1 en matrices.
El calentamiento dura el 2 % de los pasos. Ambos optimizadores alcanzan 0,0012
y descienden linealmente hasta el 10 % del máximo durante el último 40 %
(NorMuon) y 50 % (AdamW). AdamW actualiza el embedding compartido y los vectores.

El [optimizador](normuon.py) agrupa seis cabezas para Q y K, restaura su orden
y trata Q, K y V por separado. El momento base sube de 0,90 a 0,95 y puede
disminuir hasta 0,05 puntos ante un gradiente opuesto. La quinta iteración
de Newton–Schulz usa el polinomio (15x − 10x³ + 3x⁵) / 8. La dirección se
divide por la raíz cuarta del segundo momento del gradiente recortado
(β₂ = 0,95), por columnas en la expansión del MLP y por filas en el resto.
Se restaura la norma de cada proyección y se limita el paso al 2 % de la norma
del peso antes del decaimiento, salvo cuando el peso es nulo.

Los cinco cortes guardan pesos directos y tokenizador. Para reanudar, conserva
el código, los argumentos y el equipo y repite la orden de entrenamiento.
El muestreo escribe `diagnostics.jsonl` en el rango cero.
Con pytest instalado, ejecuta `python -m pytest baseline/test_normuon.py -q`.

## Referencias

- [Muon y ajuste de escala RMS](https://arxiv.org/abs/2502.16982)
- [NorMuon](https://arxiv.org/abs/2510.05491)
- [Group Muon](https://arxiv.org/abs/2605.08933)
- [DGA-Muon y elección del eje](https://arxiv.org/abs/2610.06578)
