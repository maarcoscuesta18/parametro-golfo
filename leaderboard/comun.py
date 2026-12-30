"""Formato de un envío al leaderboard y sus comprobaciones."""
import json
import re
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent
sys.path.insert(0, str(RAIZ.parent / "evals" / "bpb_heldout" / "tools"))
from bpb_ponderado import MANIFEST, PESOS, validar_bpb  # noqa: E402

CORTES = ("ck_010", "ck_025", "ck_050", "ck_075", "ck_100")
PRESUPUESTO = 3 * 10**17
VENTANA = 1000
FILAS_MINIGOLFO = 500_000
TOKENS_POR_FILA = 1000
REVISION_DATOS = "afaac338583a34e7437504a26f2bfb12f7424285"
PENDIENTE = "RELLENAR"
SEMANA = re.compile(r"^\d{4}-S\d{2}$")
NOMBRE = re.compile(r"^[a-z0-9][a-z0-9-]{1,40}$")
TEXTOS = ("aporta", "como_se_cuentan_los_flops", "gpu", "revision_datos")
NUMEROS = ("semilla", "tokens", "flops", "horas_gpu", "tokens_por_s", "vram_max_gb")


def leer(ruta):
    try:
        return json.loads(ruta.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        raise ValueError(f"no se pudo leer {ruta.name} ({error})") from error


def puntuar(resultado):
    """BPB de cada lengua, con las mismas comprobaciones que la puntuación oficial."""
    puntos = validar_bpb(resultado, leer(MANIFEST))
    # No todos los JSON registran la ventana. Los que no cumplen y no la registran van en excluidos.json.
    args = (resultado.get("config") or {}).get("model_args")
    for ventana in (resultado.get("max_length"), args.get("max_length") if isinstance(args, dict) else None):
        if ventana is not None and str(ventana) != str(VENTANA):
            raise ValueError(f"se evaluó con una ventana de {ventana} tokens y la regla fija {VENTANA}")
    return puntos


def es_numero(x):
    return type(x) in (int, float) and x >= 0 and x != float("inf")


def url(x):
    return isinstance(x, str) and x.startswith("https://") and not set(x) & set(" <>()|\n")


def datos_ampliados(d):
    """Indica si un envío usó más filas distintas de las que permite Minigolfo."""
    distintos = d.get("tokens", 0) - TOKENS_POR_FILA * d.get("filas_repetidas", 0)
    return distintos > TOKENS_POR_FILA * FILAS_MINIGOLFO


def comprobar(carpeta):
    """Devuelve el envío con sus puntuaciones o lanza ValueError con todos los fallos."""
    d = leer(carpeta / "envio.json")
    fallos = []
    if not isinstance(d, dict):
        raise ValueError("envio.json no es un objeto")
    # El estado y los enlaces de publicación solo los asigna el generador.
    for campo in ("pr", "provisional", "resultado", "cortes", "release"):
        d.pop(campo, None)
    if d.get("nombre") != carpeta.name or not NOMBRE.fullmatch(carpeta.name):
        fallos.append("`nombre` debe coincidir con la carpeta y usar minúsculas, números y guiones")
    for campo in TEXTOS:
        x = d.get(campo)
        if not isinstance(x, str) or not x.strip() or PENDIENTE in x:
            fallos.append(f"falta `{campo}`")
    for campo in NUMEROS:
        if not es_numero(d.get(campo)):
            fallos.append(f"`{campo}` debe ser un número")
    repetidas = d.get("filas_repetidas", 0)
    if not es_numero(repetidas) or (es_numero(d.get("tokens")) and TOKENS_POR_FILA * repetidas > d["tokens"]):
        fallos.append("`filas_repetidas` debe ser un número de filas entre 0 y tokens / 1000")
    for campo in ("autores", "cambios"):
        x = d.get(campo)
        if not isinstance(x, list) or not x or not all(isinstance(v, str) and v and PENDIENTE not in v for v in x):
            fallos.append(f"`{campo}` debe ser una lista con al menos un texto")
    if isinstance(d.get("autores"), list) and any(
        not isinstance(a, str) or not re.fullmatch(r"@?[a-zA-Z0-9][a-zA-Z0-9-]{0,38}", a.strip())
        for a in d["autores"]
    ):
        fallos.append("Usa un usuario de GitHub por autor")
    params = d.get("parametros")
    if not isinstance(params, dict) or not all(es_numero(params.get(k)) for k in ("totales", "activos")):
        fallos.append("`parametros` necesita `totales` y `activos`")
        params = None
    if not isinstance(d.get("hiperparametros"), dict) or not d["hiperparametros"]:
        fallos.append("falta `hiperparametros`")
    if not url(d.get("codigo")):
        fallos.append("`codigo` debe ser un enlace https a un commit")
    pesos = d.get("pesos")
    if (not isinstance(pesos, dict) or not isinstance(pesos.get("repo"), str) or not re.match(r"^[\w.-]+/[\w.-]+$", pesos["repo"])
            or not re.match(r"^[0-9a-f]{40}$", str(pesos.get("revision")))):
        fallos.append("`pesos` necesita `repo` de Hugging Face y `revision` con sus 40 caracteres")
    if d.get("revision_datos") != REVISION_DATOS:
        fallos.append(f"`revision_datos` debe ser {REVISION_DATOS}")
    if es_numero(d.get("flops")):
        if d["flops"] > PRESUPUESTO:
            fallos.append(f"los FLOPs ({d['flops']:.4g}) pasan del presupuesto de {PRESUPUESTO:.4g}")
        if d.get("como_se_cuentan_los_flops") == "6ND" and params and es_numero(d.get("tokens")):
            if d["flops"] < 0.999 * 6 * params["activos"] * d["tokens"]:
                fallos.append("los FLOPs declarados son menores que 6 × parámetros activos × tokens")
    puntos = {}
    for corte in CORTES:
        try:
            puntos[corte] = puntuar(leer(carpeta / "bpb" / f"{corte}.json"))
        except (ValueError, AttributeError, TypeError) as error:
            fallos.append(f"{corte}: {error}")
    if fallos:
        raise ValueError("; ".join(fallos))
    d["bpb"] = puntos["ck_100"]
    d["ponderado"] = sum(PESOS[l] * puntos["ck_100"][l] for l in PESOS)
    return d
