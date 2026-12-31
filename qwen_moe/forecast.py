"""Extrapolar BPB desde cortes oficiales sin intervenir en el entrenamiento."""

import argparse
import json
import math
import sys
from decimal import Decimal
from pathlib import Path

TOOLS = Path(__file__).resolve().parents[1] / "evals/bpb_heldout/tools"
sys.path.insert(0, str(TOOLS))
from bpb_ponderado import MANIFEST, PESOS, validar_bpb

CUTS = ("ck_025", "ck_050", "ck_075")
TARGET = 0.9


def validated_score(directory):
    files = list(directory.rglob("results_*.json"))
    if len(files) != 1:
        raise ValueError(f"{directory} requiere exactamente una evaluación completa")
    report = json.loads(files[0].read_bytes(), parse_float=Decimal)
    scores = validar_bpb(report, json.loads(MANIFEST.read_bytes()))
    return float(sum(Decimal(str(PESOS[k])) * score for k, score in scores.items()))


def continuation_factors(directory):
    final = validated_score(directory / "ck_100")
    return {cut: final / validated_score(directory / cut) for cut in CUTS}


def project(score, cut, references):
    """Escenarios relativos independientes. El intervalo no representa una probabilidad."""
    if cut not in CUTS or len(references) != 2 or not math.isfinite(score) or score <= 0:
        raise ValueError("Se necesita un corte válido, BPB positivo y referencias históricas")
    factors = [ref[cut] for ref in references]
    if not all(math.isfinite(f) and f > 0 for f in factors):
        raise ValueError("Factores históricos inválidos")
    low, high = score * min(factors), score * max(factors)
    return {
        "checkpoint": cut,
        "measured_bpb": score,
        "projected_low": low,
        "projected_high": high,
        "target": TARGET,
        "required_below": TARGET / max(factors),
        "both_below_target": high < TARGET,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("references", type=Path, nargs=2, help="Carpetas eval de dos ejecuciones anteriores")
    parser.add_argument("--current", type=Path, help="Carpeta eval de la ejecución que se está midiendo")
    parser.add_argument("--cut", choices=CUTS, default="ck_050")
    args = parser.parse_args()
    factors = [continuation_factors(directory) for directory in args.references]
    if args.current:
        print(json.dumps(project(validated_score(args.current / args.cut), args.cut, factors), indent=2))
    else:
        print(json.dumps(factors, indent=2))
