#!/usr/bin/env python3
"""Comprueba envíos y genera leaderboard/LEADERBOARD.md.

  python leaderboard/generar.py --comprobar leaderboard/envios/SEMANA/NOMBRE   # quien envía
  python leaderboard/generar.py                                               # quien mantiene

GitHub Actions publica ambas vistas a partir de main.
"""
import argparse
import json
import sys
from pathlib import Path

from comun import RAIZ, SEMANA, comprobar, datos_ampliados
from historico import URL, aceptados, clasificacion
from imagen import discord
from propuestas import incorporar, propuestas

CABECERA = """# Leaderboard de minigolfo

Mejor marca histórica por persona. Cuenta el BPB ponderado del último checkpoint en el examen v1.2. Cuanto más bajo, mejor. La referencia queda fuera del ranking. [Cómo participar](README.md).

«Δ base» es la diferencia con el envío sobre el que parte cada uno, así que mide lo que aportan sus cambios. «Sin verificar» indica que el BPB se calculó con los datos publicados. «Verificado» indica que el equipo ha reproducido y confirmado el resultado. El baseline tiene una sola semilla y todavía no sabemos qué diferencia de BPB se debe al azar.

«Datos ampliados» indica que el envío usó más de 500.000 filas distintas. Sigue visible, pero queda fuera del ranking.
"""


def num(x, d=4, signo=False):
    return f"{x:{'+' if signo else ''}.{d}f}".replace(".", ",")


def celda(texto, largo=160):
    texto = " ".join(str(texto).split())
    if len(texto) > largo:
        texto = texto[: largo - 1] + "…"
    for c in "\\`*_[]<>|":
        texto = texto.replace(c, "\\" + c)
    return texto.replace("@", "@​")


def cumplen_reglas(envios):
    """Quita los envíos que el equipo ha apuntado en excluidos.json por incumplir las reglas."""
    excluidos = json.loads((RAIZ / "excluidos.json").read_text(encoding="utf-8"))
    return {k: d for k, d in envios.items() if str(d.get("pr")) not in excluidos}


def cargar():
    envios, fallos = {}, []
    carpetas = sorted((RAIZ / "envios").glob("*/*")) + sorted((RAIZ / "referencia").glob("*"))
    for carpeta in carpetas:
        if not carpeta.is_dir():
            continue
        referencia = carpeta.parent.name == "referencia"
        clave = carpeta.name if referencia else f"{carpeta.parent.name}/{carpeta.name}"
        try:
            d = comprobar(carpeta)
            if not referencia and (not SEMANA.match(carpeta.parent.name) or d.get("semana") != carpeta.parent.name):
                raise ValueError("`semana` debe coincidir con la carpeta")
            envios[clave] = {**d, "clave": clave, "referencia": referencia}
        except ValueError as error:
            fallos.append(f"{clave}: {error}")
    for d in envios.values():
        if not d["referencia"] and d.get("base") not in envios:
            fallos.append(f"{d['clave']}: la base `{d.get('base')}` no existe")
    return envios, fallos


def id_marca(d):
    # La identidad se conserva al fusionar, pero cambia si se actualiza la puntuación.
    return f"pr-{d['pr']}@{d['ponderado']}"


def estado(d, verificados):
    if d["referencia"]:
        return "—"
    if datos_ampliados(d):
        texto = "Datos ampliados"
    else:
        texto = "Verificado" if "pr" in d and id_marca(d) in verificados else "Sin verificar"
    if d.get("cortes", 5) < 5:
        texto += f" ({d['cortes']}/5 cortes)"
    return texto


def tabla(filas, envios, verificados):
    lineas = ["| # | Envío | Estado | BPB | ES | CA | GL | EU | Δ base | Qué aporta | Parámetros | FLOPs | Pesos |",
              "|---:|---|---|---:|---:|---:|---:|---:|---:|---|---:|---:|---|"]
    for puesto, d in enumerate(sorted(filas, key=lambda d: (d["ponderado"], d["clave"])), 1):
        base = envios.get(d.get("base"))
        delta = "" if d["referencia"] or not base else num(d["ponderado"] - base["ponderado"], signo=True)
        ruta = f"referencia/{d['nombre']}" if d["referencia"] else f"envios/{d['clave']}"
        nombre = f"[{d['nombre']}]({ruta}/envio.json)" + (" (referencia)" if d["referencia"] else "")
        if not d["referencia"] and "pr" in d:
            nombre = f"[{d['nombre']}]({URL}/pull/{d['pr']})"
        nombre += f" | {estado(d, verificados)}"
        if "resultado" in d:
            puntuaciones = " | ".join(num(d["bpb"][l]) for l in ("es", "ca", "gl", "eu"))
            lineas.append(f"| {puesto} | {nombre} | **{num(d['ponderado'])}** | {puntuaciones} | "
                          f"— | [Evaluación final]({d['resultado']}) | — | — | — |")
            continue
        if "release" in d:
            pesos = f"[Release]({d['release']})"
        else:
            pesos = f"[HF](https://huggingface.co/{d['pesos']['repo']}/tree/{d['pesos']['revision']})"
        lineas.append(
            f"| {'—' if d['referencia'] else puesto} | {nombre} | **{num(d['ponderado'])}** | " + " | ".join(num(d["bpb"][l]) for l in ("es", "ca", "gl", "eu"))
            + f" | {delta} | {celda(d['aporta'])} | {num(d['parametros']['totales'] / 1e6, 1)} M"
            + f" | {num(d['flops'] / 1e17, 3)}e17 | {pesos} |")
    return "\n".join(lineas)


def generar(envios, verificados):
    referencias = [d for d in envios.values() if d["referencia"]]
    ranking = clasificacion(envios)
    partes = [CABECERA, "## Clasificación histórica", ""]
    if ranking:
        partes += ["| # | Participante | Envío | BPB | Mejora frente al baseline | Estado |", "|---:|---|---|---:|---:|---|"]
        for puesto, autor, d in ranking:
            mejora = 100 * (1 - d["ponderado"] / envios["baseline"]["ponderado"])
            enlace = f"[{d['nombre']}]({URL}/pull/{d['pr']})" if "pr" in d else d["nombre"]
            partes.append(f"| {puesto} | [{autor}](https://github.com/{autor}) | {enlace} | "
                          f"**{num(d['ponderado'])}** | {num(mejora, 2, True)} % | {estado(d, verificados)} |")
    else:
        partes += ["Todavía no hay marcas válidas."]
    enviados = [d for d in envios.values() if not d["referencia"]]
    if enviados:
        partes += ["", "## Todos los envíos", "", tabla(enviados, envios, verificados)]
    partes += [""]
    partes += ["## Referencia", "", tabla(referencias, envios, verificados), ""]
    return "\n".join(partes)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comprobar", type=Path, help="solo comprueba la carpeta de un envío")
    ap.add_argument("--discord", type=Path, help="escribe también el mensaje de Discord en JSON y PNG")
    args = ap.parse_args()
    if args.comprobar:
        try:
            d = comprobar(args.comprobar.resolve())
        except ValueError as error:
            sys.exit(f"El envío no es válido. {error}")
        print(f"Envío válido. BPB ponderado {num(d['ponderado'])}")
        return
    envios, fallos = cargar()
    if fallos:
        sys.exit("No se genera la tabla.\n" + "\n".join(fallos))
    envios = cumplen_reglas(incorporar(aceptados(envios), propuestas()))
    for d in envios.values():
        if not d["referencia"]:
            print(id_marca(d))
    if args.discord:
        mensaje = discord(envios, args.discord.with_suffix(".png"))
        args.discord.write_text(json.dumps(mensaje, ensure_ascii=False), encoding="utf-8")
    verificados = set(json.loads((RAIZ / "verificados.json").read_text(encoding="utf-8")))
    (RAIZ / "LEADERBOARD.md").write_text(generar(envios, verificados), encoding="utf-8")
    print(f"Escrito leaderboard/LEADERBOARD.md con {len(envios)} entradas.")


if __name__ == "__main__":
    main()
