#!/usr/bin/env python3
"""Crea la carpeta de un envío a partir de una ejecución y de sus evaluaciones.

Uso desde la raíz del repositorio:
  python leaderboard/preparar_envio.py --nombre mi-idea \\
      --run resultados/baseline/minigolfo/mi-idea-s101 --eval resultados/eval

`--eval` contiene una carpeta por checkpoint (ck_010, ck_025, ck_050, ck_075 y ck_100), cada una
con la salida de lm-eval. De cada resultado solo se copia lo necesario para puntuar, sin rutas de
tu máquina ni datos del entorno. Los campos marcados con RELLENAR se completan a mano.
"""
import argparse
import datetime
import json
import sys
from pathlib import Path

from comun import CORTES, NOMBRE, PENDIENTE, RAIZ, SEMANA, datos_ampliados, puntuar


def filtrar(r):
    """Deja del JSON de lm-eval lo que necesita puntuar()."""
    puntuar(r)
    tareas = [f"spanislm_bpb_{l}" for l in ("es", "ca", "gl", "eu")]
    return {
        "results": {t: {"bits_per_byte,none": r["results"][t]["bits_per_byte,none"]} for t in tareas},
        "versions": {t: r["versions"][t] for t in tareas},
        "n-samples": {t: r["n-samples"][t] for t in tareas},
        "config": {"limit": None, "model_args": {"prefix_token_id": 1}},
        "lm_eval_version": r.get("lm_eval_version"),
        "transformers_version": r.get("transformers_version"),
    }


def semana_actual():
    año, semana, _ = datetime.date.today().isocalendar()
    return f"{año}-S{semana:02d}"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nombre", required=True, help="minúsculas, números y guiones")
    ap.add_argument("--run", type=Path, required=True, help="carpeta del entrenamiento, con resumen.json si lo hay")
    ap.add_argument("--eval", type=Path, required=True, dest="evaluaciones")
    ap.add_argument("--semana", default=semana_actual(), help="semana ISO, por ejemplo 2027-S01")
    ap.add_argument("--salida", type=Path, help="carpeta del envío (por defecto leaderboard/envios/SEMANA/NOMBRE)")
    args = ap.parse_args()
    if not NOMBRE.match(args.nombre) or not SEMANA.match(args.semana):
        sys.exit("El nombre usa minúsculas, números y guiones; la semana tiene la forma 2027-S01.")
    carpeta = args.salida or RAIZ / "envios" / args.semana / args.nombre
    if carpeta.exists():
        sys.exit(f"{carpeta} ya existe.")

    resultados = {}
    for corte in CORTES:
        hallados = sorted((args.evaluaciones / corte).rglob("results_*.json"))
        if len(hallados) != 1:
            sys.exit(f"Se espera un único results_*.json en {args.evaluaciones / corte} y hay {len(hallados)}.")
        resultados[corte] = filtrar(json.loads(hallados[0].read_text(encoding="utf-8")))

    resumen = args.run / "resumen.json"
    r = json.loads(resumen.read_text(encoding="utf-8")) if resumen.exists() else {}
    if r.get("parcial"):
        sys.exit("resumen.json es de una prueba corta (--pasos).")
    envio = {
        "nombre": args.nombre,
        "autores": [PENDIENTE],
        "semana": args.semana,
        "base": "baseline",
        "aporta": PENDIENTE + " en una frase",
        "cambios": [PENDIENTE + " un cambio por línea respecto a la base"],
        "codigo": PENDIENTE + " enlace a un commit",
        "pesos": {"repo": PENDIENTE, "revision": PENDIENTE},
        "parametros": {"totales": r.get("parametros", PENDIENTE), "activos": r.get("parametros", PENDIENTE)},
        "tokens": r.get("tokens", PENDIENTE),
        "filas_repetidas": 0 if "tokens" in r and not datos_ampliados(r) else PENDIENTE,
        "flops": r.get("flops_6nd", PENDIENTE),
        "como_se_cuentan_los_flops": "6ND" if "flops_6nd" in r else PENDIENTE,
        "semilla": r.get("semilla", PENDIENTE),
        "revision_datos": r.get("revision", PENDIENTE),
        "gpu": r.get("gpu", PENDIENTE),
        "horas_gpu": r.get("horas_gpu", PENDIENTE),
        "tokens_por_s": r.get("tokens_por_s", PENDIENTE),
        "vram_max_gb": r.get("vram_max_gb", PENDIENTE),
        "hiperparametros": {PENDIENTE: "optimizador, learning rate, lote, contexto, capas, ancho"},
    }
    (carpeta / "bpb").mkdir(parents=True)
    for corte, datos in resultados.items():
        (carpeta / "bpb" / f"{corte}.json").write_text(json.dumps(datos, indent=1) + "\n", encoding="utf-8")
    (carpeta / "envio.json").write_text(json.dumps(envio, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Creado {carpeta}. Completa envio.json y ejecuta:\n  python leaderboard/generar.py --comprobar {carpeta}")


if __name__ == "__main__":
    main()
