"""Marcas personales de Minigolfo y procedencia de los envíos fusionados."""
import json
import subprocess
from functools import cache

from comun import CORTES, PESOS, PRESUPUESTO, RAIZ, REVISION_DATOS, datos_ampliados, leer, puntuar

REPO = "cervanteslabs/parametro-golfo"
URL = f"https://github.com/{REPO}"
# Estas dos PR publicaron los resultados de lm-eval en Releases antes del formato común.
ANTERIORES = {"hnet": (36, "H-Net"), "cauce": (37, "Cauce")}


@cache
def pr_fusionada(commit):
    salida = subprocess.check_output(["gh", "api", f"repos/{REPO}/commits/{commit}/pulls"])
    for pr in json.loads(salida):
        if (pr["merged_at"] and pr["base"]["ref"] == "main" and
                pr["base"]["repo"]["full_name"] == REPO and pr["merge_commit_sha"] == commit):
            return pr["number"]
    return None


def procedencia(ruta):
    # La primera línea de ascendencia identifica el merge incluso con varios commits en la PR.
    commit = subprocess.check_output(
        ["git", "log", "-1", "--first-parent", "--format=%H", "--", str(ruta)],
        cwd=RAIZ.parent, text=True,
    ).strip()
    return pr_fusionada(commit) if commit else None


def anterior(nombre, resumen):
    numero, titulo = ANTERIORES[nombre]
    datos = leer(resumen)
    if datos["revision"] != REVISION_DATOS or not 0 < datos["flops"] <= PRESUPUESTO:
        raise ValueError(f"{nombre}: revisión de datos o presupuesto incorrecto")
    resultados = leer(RAIZ / "anteriores" / f"{nombre}.json")
    puntos = {c: puntuar(resultados[c]) for c in CORTES}
    bpb = puntos["ck_100"]
    return {
        "nombre": nombre, "clave": nombre, "referencia": False, "base": "baseline",
        "autores": ["EduardGilM"], "aporta": titulo, "pr": numero,
        "bpb": bpb, "ponderado": sum(PESOS[l] * bpb[l] for l in PESOS),
        "flops": datos["flops"], "parametros": {"totales": datos.get("params") or datos["parametros"]},
        "release": f"https://github.com/EduardGilM/parametro-golfo/releases/tag/{nombre}-minigolfo-s101",
    }


def aceptados(envios):
    resultado = {}
    for clave, envio in envios.items():
        if envio["referencia"]:
            resultado[clave] = envio
            continue
        pr = procedencia(RAIZ / "envios" / clave)
        if pr:
            resultado[clave] = {**envio, "pr": pr}
    for nombre, (numero, _) in ANTERIORES.items():
        resumen = RAIZ.parent / nombre / "resumen_minigolfo.json"
        if resumen.exists() and procedencia(resumen) == numero:
            resultado[nombre] = anterior(nombre, resumen)
    return resultado


def clasificacion(envios):
    mejores = {}
    for d in sorted(envios.values(), key=lambda e: (e["ponderado"], e["clave"])):
        if d["referencia"] or datos_ampliados(d):
            continue
        for autor in d["autores"]:
            login = autor.strip().removeprefix("@")
            mejores.setdefault(login.lower(), (login, d))
    anterior_bpb = None
    filas = []
    for i, (autor, d) in enumerate(mejores.values(), 1):
        if d["ponderado"] != anterior_bpb:
            puesto = i
            anterior_bpb = d["ponderado"]
        filas.append((puesto, autor, d))
    return filas
