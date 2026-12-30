# Clasificación histórica de minigolfo

Se comparan propuestas de minigolfo con el mismo cómputo, los mismos datos y el mismo examen. La tabla está en [LEADERBOARD.md](LEADERBOARD.md). Lo que mejor funcione se combinará después para lanzar el golfo.

## Reglas

- Cada persona conserva su BPB final más bajo entre las PR abiertas y fusionadas, incluidas las encadenadas. Los borradores y las cerradas sin fusionar quedan fuera. Al reabrir se vuelve a calcular la marca. Los empates exactos comparten puesto. El baseline es solo una referencia.
- Incluye en `autores` los usuarios de GitHub de todas las personas que participaron. Cada una recibe la misma marca. Se ignoran las mayúsculas y la arroba inicial.
- La semana ISO (por ejemplo `2026-S53`) organiza las carpetas para conservar la compatibilidad con los envíos. No hay reinicios semanales.
- Se aplican las [reglas del proyecto](../README.md#reglas), con 3 × 10¹⁷ FLOPs, el [dataset común](../README.md#datos) en su orden y el tokenizador oficial. Se entrena como máximo con las primeras 500.000 filas. Si sobran FLOPs, se vuelve a empezar desde la primera y se declaran las filas repetidas en `filas_repetidas`. Los envíos con más de 500.000 filas distintas aparecen como «Datos ampliados» y no cuentan para el ranking.
- Los envíos que incumplen las demás reglas no aparecen. Quien mantiene el proyecto los apunta en [excluidos.json](excluidos.json) con el número de PR y el motivo. Los resultados que registran una ventana distinta de 1.000 tokens se rechazan solos. La ventana de contexto se mantiene fija en 1.000 tokens al entrenar y al evaluar. El examen no se usa para entrenar ni para elegir datos.
- Cada envío formal va en su propia PR y solo añade su carpeta. No edites `LEADERBOARD.md`.
- Cada envío parte de una base (el baseline u otro envío ya fusionado) y dice qué cambia. Conviene un cambio por envío, porque así se sabe cuánto aporta cada uno.
- Los pesos se publican en Hugging Face, en safetensors y con una carpeta por checkpoint (`ck_010` … `ck_100`), y el código se enlaza a un commit concreto.
- Las PR se revisan y se fusionan a mano.

## Experimentos en PR de código

También puntúan las PR con un JSON final de lm-eval válido. Añade `results_ck_100.json` a la PR o enlaza la publicación de GitHub del autor o del proyecto que contiene ese archivo. Si hay réplicas, enlaza primero la principal. También se busca la publicación del fork del autor cuyo commit coincide con la PR cuando se incluye un resumen de entrenamiento. Para indicar coautores usa una línea `Autores: @usuario1, @usuario2` en la descripción. Por defecto se atribuye a quien abre la PR.

El generador recalcula el BPB y muestra cuántos cortes hay si faltan evaluaciones intermedias. Las cifras del título o de una tabla por sí solas no puntúan. La revisión de pesos, datos y cómputo sigue siendo manual. Los agentes deben preparar el envío completo según [AGENTS.md](../AGENTS.md).

## Cómo enviar

1. Entrena y evalúa los cinco checkpoints, cada uno en su carpeta.

```bash
RUN=resultados/baseline/minigolfo/mi-idea-s101
python evals/bpb_heldout/tools/evaluar_ejecucion.py $RUN --salida resultados/eval-mi-idea
```

2. Crea la carpeta del envío.

```bash
python leaderboard/preparar_envio.py --nombre mi-idea --run $RUN --eval resultados/eval-mi-idea
```

3. Completa los campos `RELLENAR` de `envio.json` y compruébalo.

```bash
python leaderboard/generar.py --comprobar leaderboard/envios/SEMANA/mi-idea
```

4. Abre la PR con la [plantilla de envío](../.github/PULL_REQUEST_TEMPLATE/envio.md). En el navegador se carga añadiendo `?quick_pull=1&template=envio.md` a la URL de comparación de tu rama.

Si no usas `baseline/train.py`, no habrá `resumen.json` y esos campos se rellenan a mano. Las arquitecturas que no son un Transformer denso explican en `como_se_cuentan_los_flops` qué operaciones han contado.

## Para quien mantiene el proyecto

1. Revisa la PR. Debe tocar solo su carpeta.
2. Vuelve a evaluar sus pesos, porque los JSON del envío se pueden editar a mano. El script descarga el checkpoint final, lo evalúa con el tokenizador oficial y compara. Con `--todos` revisa los cinco.

```bash
python leaderboard/verificar.py leaderboard/envios/SEMANA/nombre
```

   Si el modelo trae código propio, el script se detiene. Léelo en la revisión declarada y repite con `--codigo-revisado`, sabiendo que se ejecuta en tu máquina sin aislamiento.

3. Si coincide, registra la revisión. Reserva la fusión para cuando se decida el ganador.
4. GitHub Actions regenera la tabla y actualiza el mensaje fijado en Discord. Comprueba el resultado en la pestaña Actions.
5. Cuando el equipo reproduzca y confirme la marca, copia el identificador `pr-NÚMERO@BPB` que imprime el generador en `verificados.json` mediante una PR. Usa la precisión completa. Si cambia el BPB, habrá que verificarlo de nuevo. Fusionar una PR no verifica su marca. Solo GitHub muestra este estado.

`verificar.py` no comprueba con qué datos ni con cuánto cómputo se entrenó el modelo, que solo se ve leyendo el código y reentrenando.

El código de un envío es de terceros, así que léelo antes de ejecutarlo.

## Publicación

El [workflow](../.github/workflows/leaderboard.yml) se ejecuta en `main` y también se puede relanzar desde Actions. Necesita el historial completo, la CLI `gh` autenticada y el permiso de escritura de contenidos para actualizar solo `LEADERBOARD.md`. Al abrir, editar, actualizar, cerrar, reabrir o cambiar el estado de borrador de una PR, se lanza el generador de `main`. El [aviso de cambios](../.github/workflows/actualizar-marcas.yml) usa `pull_request_target` con permisos de lectura. Consulta las rutas y los JSON del envío desde el código de `main`, también en la primera PR de un fork. La clasificación se actualiza al terminar el aviso, sin tener que aprobar la ejecución de código del participante. Cada hora se vuelven a buscar evaluaciones publicadas después. Solo se leen JSON, sin ejecutar código de las ramas propuestas. Los cambios directos sin PR no puntúan.

Para previsualizar desde la raíz con un clon completo y `gh` autenticado, instala `Pillow==13.0.0` y la fuente DejaVu Sans (Arial en macOS). Ejecuta `python leaderboard/generar.py --discord /tmp/minigolfo.json`. Esto escribe el Markdown, el JSON y la tabla PNG localmente. Solo el workflow publica. Discord muestra las primeras 11 personas y enlaza la tabla completa. Si hay más, la última fila se desvanece y el pie de la imagen indica el total de participantes.

El entorno de GitHub `leaderboard` está limitado a la rama `main`. Su secreto `DISCORD_MESSAGE_URL` es la URL de edición de un único mensaje de un webhook del canal, con el sufijo `/messages/ID`. Si se borra el mensaje, crea y fija otro con el webhook, actualiza el secreto y relanza el workflow.

### Resultados anteriores al formato común

[H-Net](https://github.com/EduardGilM/parametro-golfo/releases/tag/hnet-minigolfo-s101) y [Cauce](https://github.com/EduardGilM/parametro-golfo/releases/tag/cauce-minigolfo-s101) de EduardGilM publicaron sus cinco evaluaciones en GitHub Releases. Los archivos de `anteriores/` conservan de cada `results_ck_*.json` solo los campos de evaluación extraídos con `preparar_envio.filtrar`. Mientras las PR estén abiertas se consultan sus publicaciones. El generador usa las copias guardadas cuando el resumen del entrenamiento entra en `main` por la PR correspondiente (#36 o #37). No descarga pesos ni ejecuta código de los participantes.
