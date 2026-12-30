import io
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "leaderboard"))
import comun  # noqa: E402
import generar  # noqa: E402
import historico  # noqa: E402
import propuestas  # noqa: E402
import revisar_pr  # noqa: E402
import verificar  # noqa: E402

BASE = ROOT / "leaderboard" / "referencia" / "baseline"


class LeaderboardTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.envio = self.tmp / "prueba"
        shutil.copytree(BASE, self.envio)
        self.cambiar(nombre="prueba")

    def cambiar(self, **campos):
        ruta = self.envio / "envio.json"
        d = json.loads(ruta.read_text(encoding="utf-8"))
        d.update(campos)
        ruta.write_text(json.dumps(d), encoding="utf-8")

    def falla(self, texto):
        with self.assertRaisesRegex(ValueError, texto):
            comun.comprobar(self.envio)

    def test_baseline_publicado(self):
        self.assertAlmostEqual(comun.comprobar(BASE)["ponderado"], 1.1688, places=4)

    def test_campo_sin_rellenar(self):
        self.cambiar(aporta="RELLENAR en una frase")
        self.falla("aporta")

    def test_autor_sin_usuario_de_github(self):
        self.cambiar(autores=["Ada", "Nombre con espacios"])
        self.falla("usuario de GitHub")

    def test_presupuesto(self):
        self.cambiar(flops=4 * 10**17)
        self.falla("presupuesto")

    def test_flops_por_debajo_de_6nd(self):
        self.cambiar(flops=10**17)
        self.falla("menores que")

    def test_filas_repetidas_no_pueden_superar_las_leidas(self):
        self.cambiar(filas_repetidas=10**9)
        self.falla("filas_repetidas")

    def test_ventana_distinta_de_1000(self):
        ruta = self.envio / "bpb" / "ck_100.json"
        d = json.loads(ruta.read_text(encoding="utf-8"))
        d["max_length"] = 8192
        ruta.write_text(json.dumps(d), encoding="utf-8")
        self.falla("ventana")

    def test_evaluacion_parcial(self):
        ruta = self.envio / "bpb" / "ck_100.json"
        d = json.loads(ruta.read_text(encoding="utf-8"))
        d["config"]["limit"] = 2
        ruta.write_text(json.dumps(d), encoding="utf-8")
        self.falla("parcial")

    def test_falta_un_checkpoint(self):
        (self.envio / "bpb" / "ck_050.json").unlink()
        self.falla("ck_050")

    def test_la_tabla_ordena_y_escapa(self):
        base = {**comun.comprobar(BASE), "clave": "baseline", "referencia": True}
        otro = {**base, "clave": "2027-S01/otro", "nombre": "otro", "referencia": False, "semana": "2027-S01",
                "base": "baseline", "ponderado": base["ponderado"] - 0.01, "aporta": "a | b\n<img> @alguien"}
        texto = generar.generar({"baseline": base, "2027-S01/otro": otro}, set())
        filas = [l for l in texto.split("## Todos los envíos")[1].splitlines() if l.startswith("| 1 ") or l.startswith("| 2 ")]
        self.assertIn("otro", filas[0])
        self.assertIn("-0,0100", filas[0])
        self.assertIn(r"a \| b \<img\>", filas[0])
        self.assertNotIn(" @alguien", filas[0])

    def test_entradas_publicadas_validas(self):
        envios, fallos = generar.cargar()
        self.assertEqual(fallos, [])
        self.assertIn("baseline", envios)

    def test_verificar_detecta_cifras_cambiadas(self):
        declarado = {"es": 1.0, "ca": 1.1, "gl": 1.2, "eu": 1.3}
        self.assertEqual(verificar.diferencias(declarado, {**declarado, "es": 1.0004}), [])
        self.assertEqual(len(verificar.diferencias(declarado, {**declarado, "eu": 1.32})), 1)

    def test_verificar_pone_el_tokenizador_oficial_y_rechaza_codigo(self):
        modelo = self.tmp / "ck_100"
        modelo.mkdir()
        (modelo / "config.json").write_text("{}", encoding="utf-8")
        (modelo / "tokenizer.json").write_text("otro", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "safetensors"):
            verificar.preparar_modelo(modelo)
        (modelo / "model.safetensors").write_bytes(b"")
        verificar.preparar_modelo(modelo)
        self.assertEqual((modelo / "tokenizer.json").read_bytes(), verificar.TOKENIZADOR.read_bytes())
        (modelo / "config.json").write_text('{"auto_map": {"AutoConfig": "m.C"}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "código propio"):
            verificar.preparar_modelo(modelo)
        self.assertTrue(verificar.preparar_modelo(modelo, codigo_revisado=True))
        (modelo / "config.json").write_text('{"auto_map": {"AutoConfig": "otro/repo--m.C"}}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "otro repositorio"):
            verificar.preparar_modelo(modelo, codigo_revisado=True)

    def test_preparar_quita_las_rutas(self):
        evals = self.tmp / "eval"
        for corte in comun.CORTES:
            d = json.loads((BASE / "bpb" / f"{corte}.json").read_text(encoding="utf-8"))
            d["config"]["model_args"] = {"pretrained": "/home/alguien/modelo", "prefix_token_id": 1}
            d["pretty_env_info"] = "datos del entorno"
            (evals / corte).mkdir(parents=True)
            (evals / corte / "results_1.json").write_text(json.dumps(d), encoding="utf-8")
        salida = self.tmp / "nuevo"
        subprocess.run([sys.executable, str(ROOT / "leaderboard" / "preparar_envio.py"), "--nombre", "nuevo",
                        "--run", str(self.tmp), "--eval", str(evals), "--salida", str(salida)],
                       check=True, capture_output=True)
        todo = "".join(p.read_text(encoding="utf-8") for p in salida.rglob("*.json"))
        self.assertNotIn("/home/alguien", todo)
        self.assertNotIn("datos del entorno", todo)


if __name__ == "__main__":
    unittest.main()


class HistoricoTest(unittest.TestCase):
    def setUp(self):
        self.base = {**comun.comprobar(BASE), "clave": "baseline", "referencia": True}
        self.envios = {"baseline": self.base}

    def agregar(self, clave, autores, bpb, pr):
        self.envios[clave] = {
            **self.base, "clave": clave, "nombre": clave.split("/")[-1], "base": "baseline",
            "referencia": False, "autores": autores, "ponderado": bpb, "pr": pr,
        }

    def test_mejor_historica_coautores_empate_y_referencia(self):
        self.agregar("2026-S53/primero", ["Ada", "Lin", "@ada"], 1.12, 41)
        self.agregar("2027-S01/segundo", ["ADA", "Kai"], 1.10, 42)
        self.agregar("2027-S02/tercero", ["lin"], 1.14, 43)
        filas = generar.clasificacion(self.envios)
        self.assertEqual([(n, a, d["pr"]) for n, a, d in filas], [(1, "ADA", 42), (1, "Kai", 42), (3, "Lin", 41)])
        texto = generar.generar(self.envios, set())
        self.assertNotIn("## Semana", texto)
        self.assertIn("/pull/42", texto)
        mensaje = self.mensaje()
        self.assertEqual(mensaje["allowed_mentions"], {"parse": []})
        self.assertEqual(mensaje["embeds"], [])
        alt = mensaje["attachments"][0]["description"]
        self.assertIn("1. ADA  1,1000", alt)
        self.assertIn("1. Kai  1,1000", alt)
        self.assertIn("3. Lin  1,1200", alt)

    def mensaje(self):
        from PIL import Image
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "discord.png"
            mensaje = generar.discord(self.envios, ruta)
            self.assertEqual(len(mensaje["attachments"]), 1)
            self.assertEqual(mensaje["attachments"][0]["filename"], ruta.name)
            with Image.open(ruta) as imagen:
                self.assertEqual(imagen.format, "PNG")
                imagen.verify()
            return mensaje

    def test_datos_ampliados_visibles_pero_fuera_del_ranking(self):
        self.agregar("2026-S53/largo", ["Ada"], 1.00, 41)
        self.agregar("2026-S53/corto", ["Ada"], 1.10, 42)
        self.envios["2026-S53/largo"]["tokens"] = 900_000_000
        self.assertEqual([d["pr"] for _, _, d in generar.clasificacion(self.envios)], [42])
        texto = generar.generar(self.envios, set())
        self.assertIn("/pull/41) | Datos ampliados |", texto)
        # Con las filas de más declaradas como repetidas vuelve a contar.
        self.envios["2026-S53/largo"]["filas_repetidas"] = 400_000
        self.assertEqual([d["pr"] for _, _, d in generar.clasificacion(self.envios)], [41])

    def test_los_excluidos_no_aparecen(self):
        self.agregar("2026-S53/ventana", ["Ada"], 1.00, 102)
        self.agregar("2026-S53/corto", ["Ada"], 1.10, 42)
        quedan = generar.cumplen_reglas(self.envios)
        self.assertEqual(sorted(d["pr"] for d in quedan.values() if not d["referencia"]), [42])
        self.assertNotIn("/pull/102", generar.generar(quedan, set()))

    def test_discord_acota_el_mensaje_y_enlaza_el_historico(self):
        for i in range(25):
            self.agregar(f"2027-S01/prueba{i}", [f"user{i}"], 1 + i/100, 100+i)
        mensaje = self.mensaje()
        alt = mensaje["attachments"][0]["description"]
        self.assertIn("10. user9", alt)
        self.assertIn("11. user10", alt)
        self.assertNotIn("12. user11", alt)
        self.assertIn("11 de 25 participantes", alt)
        self.assertIn("LEADERBOARD.md", mensaje["content"])

    def test_discord_solo_indica_continuacion_si_quedan_personas(self):
        for i in range(10):
            self.agregar(f"2027-S01/prueba{i}", [f"user{i}"], 1 + i/100, 100+i)
        self.assertNotIn("participantes", self.mensaje()["attachments"][0]["description"])
        self.agregar("2027-S01/otra", ["user0", "extra"], 1.2, 110)
        self.assertNotIn("participantes", self.mensaje()["attachments"][0]["description"])
        self.agregar("2027-S01/mas", ["extra2"], 1.3, 111)
        self.assertIn("11 de 12 participantes", self.mensaje()["attachments"][0]["description"])

    def test_discord_vacio_y_nombres_largos(self):
        self.assertIn("Todavía no hay marcas", self.mensaje()["attachments"][0]["description"])
        for i in range(20):
            self.agregar(f"2027-S01/prueba{i}", ["W"*37 + str(i)], 1.2 + i/100, 100+i)
        alt = self.mensaje()["attachments"][0]["description"]
        self.assertLessEqual(len(alt), 1024)
        self.assertIn("W"*37 + "0  1,2000  -", alt)

    def test_sin_pr_fusionada_no_puntua(self):
        self.agregar("2027-S01/primero", ["Ada"], 1.1, 41)
        with patch("historico.procedencia", return_value=None):
            self.assertEqual(list(generar.aceptados(self.envios)), ["baseline"])

    def test_solo_merge_del_commit_correcto_en_main(self):
        pr = {"number": 41, "base": {"ref": "main", "repo": {"full_name": historico.REPO}},
              "merged_at": "2026-12-29", "merge_commit_sha": "abc"}
        for cambio in ({"merged_at": None}, {"base": dict(pr["base"], ref="otra")}, {"merge_commit_sha": "def"}, {}):
            historico.pr_fusionada.cache_clear()
            with patch("historico.subprocess.check_output", return_value=json.dumps([{**pr, **cambio}])):
                self.assertEqual(historico.pr_fusionada("abc"), None if cambio else 41)
        historico.pr_fusionada.cache_clear()

    def test_anteriores_se_recalculan_con_el_examen_oficial(self):
        with tempfile.TemporaryDirectory() as tmp:
            ruta = Path(tmp) / "resumen_minigolfo.json"
            ruta.write_text(json.dumps({"revision": comun.REVISION_DATOS, "flops": 2.93e17, "params": 100000000}))
            for nombre, bpb in [("hnet", 1.0698), ("cauce", 1.0765)]:
                d = historico.anterior(nombre, ruta)
                self.assertAlmostEqual(d["ponderado"], bpb, places=4)
                self.envios[nombre] = d
        self.assertEqual(generar.clasificacion(self.envios)[0][2]["pr"], 36)
        self.assertEqual(len(generar.clasificacion(self.envios)), 1)


class PropuestasTest(unittest.TestCase):
    def setUp(self):
        self.pr = dict(number=88, state="OPEN", isDraft=False, headRefOid="a" * 40,
                       author={"login": "Ada"}, body="Autores: @Ada, Kai", rutas=["modelo/results_ck_100.json"])
        self.final = comun.leer(BASE / "bpb/ck_100.json")
        self.base = dict(comun.comprobar(BASE), clave="baseline", referencia=True)

    def resultados(self, **cambios):
        with patch("propuestas.descargar", side_effect=lambda url: self.final if "ck_100" in url else None):
            return propuestas.incorporar({"baseline": self.base}, [{**self.pr, **cambios}])

    def test_cierre_borrador_reapertura_y_fusion(self):
        for estado, borrador, cuenta in [("OPEN", False, True), ("CLOSED", False, False),
                                         ("OPEN", True, False), ("OPEN", False, True), ("MERGED", False, True)]:
            datos = self.resultados(state=estado, isDraft=borrador)
            self.assertEqual("pr-88" in datos, cuenta)
            if cuenta:
                self.assertEqual([a for _, a, _ in generar.clasificacion(datos)], ["Ada", "Kai"])
                self.assertIn("Sin verificar (1/5 cortes)", generar.generar(datos, set()))
                with tempfile.TemporaryDirectory() as tmp:
                    mensaje = generar.discord(datos, Path(tmp) / "discord.png")["attachments"][0]
                for etiqueta in ("Provisional", "Fusionada", "verificar", "cortes"):
                    self.assertNotIn(etiqueta, mensaje["description"])

    def test_verificacion_corresponde_a_la_marca_y_no_al_merge(self):
        datos = self.resultados()
        registro = {generar.id_marca(datos["pr-88"])}
        for estado in ("OPEN", "MERGED"):
            datos = self.resultados(state=estado)
            self.assertIn("Verificado (1/5 cortes)", generar.generar(datos, registro))
            datos["pr-88"]["ponderado"] -= 0.001
            self.assertIn("Sin verificar", generar.generar(datos, registro))

    def test_puntuacion_inventada_o_examen_parcial_no_valen(self):
        self.assertNotIn("pr-88", self.resultados(body="0,001 BPB", rutas=[]))
        self.final["config"]["limit"] = 2
        self.assertNotIn("pr-88", self.resultados())

    def test_release_del_autor_y_no_de_otra_persona(self):
        url = "https://github.com/Ada/parametro-golfo/releases/download/prueba-s101/ck_010.zip"
        d = self.resultados(body=url, rutas=[])["pr-88"]
        self.assertEqual(d["autores"], ["Ada"])
        self.assertAlmostEqual(d["ponderado"], self.base["ponderado"])
        self.assertNotIn("pr-88", self.resultados(body=url.replace("Ada", "Otra"), rutas=[]))

    def test_la_consulta_de_publicaciones_usa_el_token_si_existe(self):
        for entorno, esperado in (({"GH_TOKEN": "secreto"}, "Bearer secreto"), ({}, None)):
            with patch.dict("os.environ", entorno, clear=True), \
                    patch("propuestas.urlopen", return_value=io.BytesIO(b"[]")) as abrir:
                self.assertEqual(propuestas.publicaciones("Ada/parametro-golfo"), [])
            self.assertEqual(abrir.call_args[0][0].unredirected_hdrs.get("Authorization"), esperado)

    def test_envio_formal_en_rama_encadenada(self):
        carpeta = "leaderboard/envios/2026-S53/prueba"
        def datos(url):
            if url.endswith("/envio.json"):
                return dict(comun.leer(BASE / "envio.json"), nombre="prueba", base="baseline", autores=["Kai", "Lin"])
            return comun.leer(BASE / "bpb" / url.split("/")[-1])
        pr = dict(self.pr, rutas=[carpeta + "/envio.json"], baseRefName="experimento/otra")
        with patch("propuestas.descargar", side_effect=datos):
            self.assertIsNone(revisar_pr.revisar(pr))
            d = propuestas.incorporar({"baseline": self.base}, [pr])["pr-88"]
        self.assertEqual(d["autores"], ["Kai", "Lin"])
        self.assertEqual(generar.estado(d, set()), "Sin verificar")

    def test_aviso_de_cortes_faltantes_sin_excluir_el_bpb(self):
        with patch("propuestas.descargar", side_effect=lambda url: self.final if "ck_100" in url else None):
            aviso = revisar_pr.revisar(self.pr)
        for corte in comun.CORTES[:-1]:
            self.assertIn(corte, aviso)
        self.assertNotIn("ck_100", aviso)
        self.assertIn("pr-88", self.resultados())

    def test_aviso_solo_si_hay_resultados(self):
        plantilla = (ROOT / ".github/PULL_REQUEST_TEMPLATE.md").read_text()
        pr = dict(self.pr, rutas=["README.md"], title="Documentación", body=plantilla)
        self.assertIsNone(revisar_pr.revisar(pr))
        self.assertIn("results_ck_100.json", revisar_pr.revisar(dict(pr, title="1,05 BPB")))
        with patch("propuestas.descargar", return_value=self.final):
            self.assertIsNone(revisar_pr.revisar(self.pr))

    def test_aviso_de_envio_formal_incompleto(self):
        ruta = "leaderboard/envios/2026-S53/prueba/envio.json"
        with patch("propuestas.descargar", return_value=None):
            aviso = revisar_pr.revisar(dict(self.pr, rutas=[ruta]))
        self.assertIn("envio.json", aviso)
        self.assertIn("bpb/ck_100.json", aviso)

    def test_aviso_de_fork_usa_el_commit_del_evento_y_pagina_las_rutas(self):
        evento = dict(number=88, head={"sha": self.pr["headRefOid"]}, user=self.pr["author"],
                      title="Prueba", body=None)
        archivos = [[{"filename": "borrado", "status": "removed"}],
                    [{"filename": "modelo/results_ck_100.json", "status": "added"}]]
        with patch("revisar_pr.paginas", return_value=archivos) as consulta:
            pr = revisar_pr.datos_pr(evento)
        consulta.assert_called_once_with(f"repos/{propuestas.REPO}/pulls/88/files?per_page=100")
        self.assertEqual(pr["rutas"], self.pr["rutas"])
        self.assertEqual(pr["headRefOid"], evento["head"]["sha"])
        self.assertEqual(pr["body"], "")
