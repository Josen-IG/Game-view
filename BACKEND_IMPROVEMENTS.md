# Mejoras del motor de análisis de Match_view

Esta fase modifica el **backend**, no la interfaz. Ninguna métrica de
detección, identificación ni reconocimiento de eventos se considera
validada sin comparar con anotaciones humanas de partidos no vistos.

## 1. Detección YOLO y reentrenamiento

- `modelo_propio.pt` sigue siendo el peso activo. **No se han entrenado
  ni desplegado nuevos pesos**.
- `training_pipeline.py --audit` verifica que existan imágenes, etiquetas
  compatibles y divisiones de entrenamiento/validación.
- `hard_example_mining.py` crea una cola de fotogramas difíciles:
  desapariciones del balón, oclusiones de IDs y mala calibración. La cola
  **no asigna etiquetas automáticamente**.
- `training_pipeline.py --train` puede ejecutar un nuevo ajuste fino
  **únicamente cuando las imágenes originales estén disponibles**.
- Reservar partidos completos que no intervengan en entrenamiento ni
  validación. Evitar dividir fotogramas adyacentes del mismo partido entre
  conjuntos usados para afirmar generalización.

Comandos opcionales desde la raíz del repositorio:

```powershell
py training_pipeline.py --audit
py hard_example_mining.py --tracking "partido_tracking.json" --video "C:\Videos\partido.mp4" --output hard_examples
# Después de corregir las etiquetas y disponer de images/train y images/val:
py training_pipeline.py --train --dataset dataset --weights modelo_propio.pt --epochs 60 --device 0
```

El último comando requiere una instalación de Ultralytics y una GPU
compatible si se usa `--device 0`. En CPU se puede indicar
`--device cpu`, aunque resulta mucho más lento. Los pesos resultantes
son **candidatos**, no reemplazan el modelo activo automáticamente.

## 2. Asociación de jugadores / reidentificación

`video_track.py` extrae histogramas HSV del torso como descriptor de
apariencia. `player_tracking.py` utiliza esta señal con la trayectoria,
altura, color y equipo; actualiza lentamente la apariencia para limitar
contaminación entre jugadores. Es **ReID clásico por apariencia**, no un
modelo neuronal de reidentificación entrenado ni reconocimiento de dorsales.
Se mantiene un ID oculto por periodos cortos, como hipótesis separada de
la detección. No se inventa un portero fuera de cámara.

## 3. Balón y predicción

La tubería conserva diferencias explícitas entre
`yolo` (medición aceptada), `interpolado` (estimación retrospectiva)
y `kalman` (predicción temporal). Las predicciones no deben
considerarse detecciones nuevas ni alimentar métricas de precisión del
detector. Se guarda edad desde última medida e incertidumbre del filtro.
Después de un hueco superior a 1 s la posición deja de considerarse
conocida sin nueva observación.

## 4. Campo y homografía

`radar_quality.py` exige calibraciones recientes y consistentes.
`reject_collective_pitch_jumps` anula coordenadas métricas cuando varios
jugadores con IDs coincidentes sufren un salto físicamente imposible
al mismo tiempo; la detección YOLO en píxeles se conserva. Este control
no sustituye a una evaluación con marcas del campo anotadas.

## 5. Eventos y jugadas

`temporal_event_evidence.py` contiene **hipótesis experimentales**.
Exige jugador cercano antes de un desplazamiento de balón, varias
observaciones YOLO consecutivas y trayectoria hacia una portería.
Un pase, centro o despeje puede seguir dando un falso positivo.

Por eso **NO se activa la clasificación automática de tiros en producción**
ni se añaden candidatos experimentales a la línea de tiempo. Solo se
reactivará cuando un clasificador temporal evaluado supere umbrales de
precisión/recall medidos en un conjunto etiquetado.

## 6. Evaluación de precisión

`model_evaluation.py` compara un JSON de anotaciones humanas con el
tracking exportado. El formato de referencia es:

```json
{
  "frames": [
    {
      "t": 900.0,
      "players": [{"id": "local_7", "x": 43.5, "y": 51.0}],
      "ball": [48.0, 54.0],
      "pitch": {"local_7": [45.0, 26.0]}
    }
  ],
  "events": [{"type": "shot", "t": 912.4}]
}
```

Las posiciones de la imagen usan 0–100 y las de campo, metros. Se generan:
TP/FP/FN, precisión/recall, cambios de ID observados en fotogramas
etiquetados, error de posición del balón y error de posición métrica
cuando existe referencia. **No son HOTA/IDF1 oficiales**; son métricas
descriptivas de muestras etiquetadas.

```powershell
py model_evaluation.py --ground-truth "anotaciones.json" --tracking "partido_tracking.json" --output "evaluacion.json"
py -m unittest discover -s tests -v
```

## 7. Paso 1 — Fidelidad del balón (2026-12-09, Game-view)

El balón era el cuello de botella: precisión 0,652, recall 0,70,
mAP50 0,685, 138 falsos positivos en 876 imágenes, recall 0,668 en
balones diminutos (medición con etiquetas automáticas, no humanas).
Este paso no cambia el modelo: añade un filtro de fidelidad en
`ball_fidelity.py`, aplicado en `_analizar_impl` después del Kalman
y antes de compensar la cámara.

- Persistencia temporal: una detección YOLO del balón solo se marca
  como confirmada (`ball_confirmed`) si forma parte de una racha de
  al menos 3 detecciones YOLO aceptadas, compatibles en posición y
  velocidad (paso <= 25 alturas/s), cuyas 3 primeras están dentro de
  0,5 s. Las detecciones aisladas no se exportan como `bf="yolo"`.
- Saltos imposibles: un paso > 25 alturas/s rompe la racha y se
  cuenta en `rejected_impossible_jumps`. El filtro de saltos de
  `_suavizar_balon` y el rechazo por innovación del Kalman siguen
  siendo la primera defensa.
- Confianzas separadas: el YOLO corre con un único `conf=0,10` en
  `predict` para jugadores y balón; la separación se aplica después.
  El balón usa `BALL_YOLO_CONF = 0,10` en bruto, sin bajarlo (a 0,25
  el balón casi desaparece). Los jugadores usan
  `PLAYER_MIN_CONFIDENCE = 0,65` como umbral documentado; en este
  paso no se aplica a su tracking, para no cambiar su recall sin
  medirlo.
- Posesión: solo se calcula con balón confirmado YOLO. Un balón
  interpolado o predicho por Kalman, o una detección aislada, no
  cambia la posesión (la dura se congela, la suave rompe su racha).
- Bloque de fidelidad: en el tracking JSON (`ball_fidelity`), en las
  estadísticas y en el informe: % de muestras con balón YOLO
  confirmado / interpolado / Kalman, % sin balón, huecos > 1 s sin
  balón confirmado, detecciones aisladas rechazadas y cobertura.
  Cobertura no es precisión.
- Tiros, goles y córners siguen sin reactivarse.
- Validación pendiente: ejecutar el baseline y esta versión sobre los
  mismos 10 minutos de VEO con anotación humana y comparar con
  `model_evaluation.py` antes de afirmar mejora porcentual. Tests:
  `tests/test_ball_fidelity.py` (16 tests sintéticos).

La pestaña Vídeo y `match.py` permanecen sin cambios.

## 8. Paso 2 — YOLOv9 como segundo voto del balón (2026-12-09, Game-view)

Veredicto de Josenrique tras probar el Paso 1 en local: el balón ya
no se pierde tanto, pero puede mejorar aún más. El límite del Paso 1
era que YOLOv9 solo corría cuando el base no daba ninguna candidata:
nunca corregía una candidata base incorrecta (línea blanca, pie).
Este paso lo usa como segundo voto en los fotogramas dudosos, sin
reentrenar y sin tocar `modelo_propio.pt`.

- Nuevo módulo puro (solo stdlib, como `ball_fidelity.py`):
  `ball_second_vote.py`, con la decisión testeable sin vídeo ni pesos.
- Invocación selectiva: YOLOv9 NO corre en todos los fotogramas.
  Solo se invoca si no hay balón base, si el base es de confianza
  baja (< 0,25, el valor que el Paso 1 documenta como el punto en el
  que el balón casi desaparece) o si el base es incompatible con la
  trayectoria prevista. La tasa se cuenta en
  `yolov9_invocation_rate_pct`. Con base confiado y compatible no se
  invoca: eso es lo que mantiene el coste bajo.
- Acuerdo: base y YOLOv9 a <= 4,0 unidades de plano entre sí (una
  sigma base de `_elegir_balon`, `BALL_SEL_SIGMA_0`). Se queda el
  base y se marca `ball_detector="both"` (`"bd": "both"` en el JSON).
- Compatibilidad con la predicción: se reutiliza el criterio de
  `_elegir_balon` (posición prevista por velocidad constante,
  `sigma = 4,0 + 6,0 * dt`, proximidad gaussiana, tamaño plausible
  con balón ~12% de la altura mediana de un jugador y ratio 0,4-2,5,
  umbral 0,15, velocidad <= 25 alturas/s), con una diferencia
  deliberada: la confianza NO entra en la puntuación, porque las
  confianzas de dos modelos no son comparables.
- Recuperación: base ausente, o base incompatible / de confianza
  baja, y YOLOv9 compatible con la predicción (o de tamaño plausible
  sin predicción). Se acepta como balón YOLO con
  `detector="yolov9_soccer_ball"`. Para recuperar se exige tamaño
  plausible estricto, porque YOLOv9 crea un balón donde el base no
  vio ninguno.
- Desacuerdo: ambas presentes, lejos entre sí y ninguna compatible
  con la predicción. NO se elige a ciegas la de más confianza: la
  muestra queda sin balón y el Kalman / la interpolación gestionan
  el hueco. Se cuenta en `yolov9_disagreement_rejected`.
- Predictor propio: el segundo voto mantiene su propio predictor de
  velocidad constante (`update_prediction`, EMA 0,5 como
  `BALL_SEL_VEL_EMA`), porque la UI corre con `ball_sel=False` y
  `balon_pred` de `_elegir_balon` no se actualiza en ese camino.
- Sin atajo a la persistencia: un balón recuperado por YOLOv9 pasa
  por `apply_ball_fidelity` (3 detecciones YOLO compatibles en
  0,5 s) como cualquier balón YOLO antes de confirmarse y alimentar
  la posesión. Una recuperación aislada no se confirma.
- Bloque de fidelidad (versión 2): añade `yolov9_invoked`,
  `yolov9_agreement`, `yolov9_recovered`,
  `yolov9_disagreement_rejected` y `yolov9_invocation_rate_pct`,
  en el tracking JSON, en las estadísticas y en el informe `.md`.
  Cobertura sigue sin ser precisión.
- RF-DETR no se toca: sigue siendo el segundo respaldo, pero ahora
  solo revisa fotogramas sin ninguna candidata a balón (ni base ni
  YOLOv9). Un desacuerdo rechazado por el segundo voto no se reabre
  con RF-DETR.
- Tiros, goles y córners siguen sin reactivarse. Match_view no se toca.
- Validación pendiente: mismo clip de 10 minutos de VEO en Colab
  con GPU, con y sin `--ball-model hf`, y comparar el bloque
  `ball_fidelity` (cobertura confirmada, huecos > 1 s,
  `yolov9_recovered`, desacuerdos). En CPU local la doble
  inferencia es mucho más lenta y el disco C: estaba lleno
  (0 GB libres, 2026-12-09): no correr el análisis completo en local.
  Tests: `tests/test_ball_second_vote.py` (25 tests sintéticos +
  integración con detectores simulados).

## 9. Paso 3 — Minado de ejemplos difíciles (2026-12-09, Game-view)

**Estado:** implementado solo en local (`~/workspace/game-view-work/`).
No se ha subido a GitHub, no se toca Match_view, no se toca
`modelo_propio.pt`, no hay reentrenamiento, no hay RF-DETR ni eventos
automáticos (tiros/goles/córners).

**Archivos:** `hard_example_mining.py` (ampliado),
`tests/test_hard_example_mining_paso3.py` (nuevo, 20 tests).
No se modifican `video_track.py`, `ball_fidelity.py`,
`ball_second_vote.py`, `YOLOV9_BALL_INTEGRATION.md`, `tests/test_ball_fidelity.py`,
`tests/test_ball_second_vote.py` ni `tests/test_hard_examples.py`.

### Qué hace

`mine_hard_moments()` sigue aceptando la llamada actual
`mine_hard_moments(samples, ...)` y además acepta opcionalmente el
dict completo del tracking (como primer argumento o con
`tracking=`) o el bloque `ball_fidelity` (con `ball_fidelity=`).
El bloque no cambia el minado por muestra: solo alimenta el resumen
del manifiesto (ver la limitación del desacuerdo más abajo).

### Nuevos tipos de momento (`reason`)

Todos llevan `t`, `reason`, `severity`, `action: "anotar_a_mano"` y
`ffmpeg_cmd` (null si no se pasa vídeo). Señales usadas, todas del
tracking exportado (`video_track.py`): `bc` (balón YOLO confirmado
por persistencia, Paso 1), `bf` (`"yolo"`/`"kalman"`/`"interpolado"`),
`bd` (`"base"`/`"yolov9_soccer_ball"`/`"both"`), `b` (`[x, y]` 0-100)
y `p` (`[x, y, w, h, team, track_id, conf]`, altura en índice 3).

| reason | Definición | severity |
|---|---|---|
| `ball_gap_no_confirmed` | Hueco > 1 s entre dos muestras consecutivas con `bc=True`. Instante: midpoint del hueco (muestra más cercana). | Duración del hueco en s |
| `ball_isolated_rejected` | Muestra con `bf=="yolo"` y balón pero sin `bc`: detección YOLO aceptada que la persistencia del Paso 1 rechazó como aislada. | 1.0 (el tracking exportado no lleva confianza del balón por muestra) |
| `ball_impossible_jump` | Paso entre dos muestras consecutivas con `bf=="yolo"` cuya velocidad implícita supera 25 alturas/s (misma referencia que `BALL_MAX_SPEED_BH` en `ball_fidelity.py`: altura mediana de los jugadores de la muestra; si no hay jugadores en ninguna de las dos, no se marca). Instante: muestra de llegada. | Velocidad en alturas/s |
| `yolov9_recovered_unconfirmed` | Muestra con `bd=="yolov9_soccer_ball"`, `bf=="yolo"` y sin `bc`: recuperada por YOLOv9 (Paso 2) pero no confirmada por persistencia. | 1.0 |

Los tipos antiguos siguen funcionando sin cambios:
`ball_missing`, `player_occlusion`, `pitch_uncalibrated`,
`many_people_detected`.

### Prioridad y deduplicado

Se mantiene el deduplicado por espaciamiento mínimo
(`min_spacing_s`, por defecto 3 s) y la selección por prioridad,
severidad descendente y `t`. Orden de prioridad elegido (mayor =
se queda antes): `ball_gap_no_confirmed` (6) >
`ball_impossible_jump` (5) = `yolov9_recovered_unconfirmed` (5) >
`ball_isolated_rejected` (4) = `ball_missing` (4) >
`player_occlusion` (3) > `pitch_uncalibrated` (2) >
`many_people_detected` (1). Primero lo que más ayuda a corregir el
balón (huecos sin confirmado, saltos imposibles y recuperaciones
YOLOv9 sin confirmar); una muestra recuperada por YOLOv9 es también
una aislada, y se queda la razón recuperada por ser más informativa.
El orden relativo de los tipos antiguos no cambia.

### Guarda de confirmación desconocida

En el formato exportado `bc` solo aparece cuando es True, así que
"sin `bc` en ninguna muestra y sin bloque `ball_fidelity`" significa
tracking anterior al Paso 1: ahí un `bf="yolo"` sin `bc` NO es una
aislada rechazada, es confirmación desconocida. En ese caso los
tipos que dependen de `bc` (`ball_gap_no_confirmed`,
`ball_isolated_rejected`, `yolov9_recovered_unconfirmed`) no se
marcan, para no inventar rechazos ni desplazar a `ball_missing`.
La confirmación se considera conocida si hay bloque `ball_fidelity`
o alguna muestra con `bc`.

### Limitación del desacuerdo YOLOv9 (no se inventan instantes)

No existe ningún momento `yolov9_disagreement`. Los desacuerdos
YOLOv9 solo existen como contador agregado
(`yolov9_disagreement_rejected`) en el bloque `ball_fidelity`; el
tracking no exporta el instante por muestra de cada desacuerdo. El
manifiesto incluye `second_vote_summary` con los contadores
`yolov9_*` del bloque y la advertencia explícita de que los
instantes no se exportan; sin bloque, el resumen es
`{"status": "unknown"}`, nunca un 0 inventado. Los huecos largos
sin balón confirmado (`ball_gap_no_confirmed`) son los primeros
lugares a revisar cuando hay desacuerdos.

### Comando ffmpeg y manifiesto

Nueva función `build_extract_command(video_path, t,
output_path=None)`:

```
ffmpeg -ss <t> -i "<video>" -frames:v 1 "<salida>.jpg"
```

con `t` en segundos y 2 decimales; sin `output_path`, la salida es
`<nombre_video>_<t>.jpg`. En `main()`, con `--video`, cada momento
del manifiesto lleva su `ffmpeg_cmd` apuntando al fotograma que se
extraería en `<output>/images/review_<idx>_<t_ms>.jpg` (la misma
ruta que `extract_review_frames`). Sin `--video`, `ffmpeg_cmd` es
null.

El manifiesto `review_manifest.json` incluye además:
`ball_fidelity` (el bloque tal cual si existe, o null),
`second_vote_summary` (contadores `yolov9_*` o
`{"status": "unknown"}`) y `note` recordando que los candidatos
necesitan etiquetas humanas y que ninguna caja auto-generada es
ground truth.

Ejemplo (tracking sintético):

```json
{
  "t": 101.3,
  "reason": "ball_gap_no_confirmed",
  "severity": 2.3,
  "action": "anotar_a_mano",
  "ffmpeg_cmd": "ffmpeg -ss 101.30 -i \"partido.mp4\" -frames:v 1 \"hard_examples/images/review_0000_000101300.jpg\""
}
```

### Nada se autoetiqueta

Cada momento lleva `action: "anotar_a_mano"`. El minado solo
propone fotogramas a revisar; ninguna detección, interpolación o
recuperación YOLOv9 se convierte en etiqueta ni en ground truth.
`extract_review_frames` sigue sin probarse con vídeo real, como
antes: los tests usan tracking sintético y no necesitan vídeo ni
cv2.

### Tests

`tests/test_hard_example_mining_paso3.py`: 20 tests nuevos
(hueco > 1 s sin confirmado, hueco corto no marcado, hueco solo
con confirmados, aislada rechazada, salto imposible > 25 alturas/s,
paso creíble no marcado, salto sin jugadores no marcado,
recuperada YOLOv9 no confirmada, recuperada confirmada no marcada,
desacuerdo agregado sin instantes inventados, resumen `unknown`
sin bloque, `build_extract_command` exacto y con salida por
defecto, manifiesto con `ball_fidelity` y `second_vote_summary`,
manifiesto sin bloque, `mine_hard_moments` con dict de tracking
completo, `ffmpeg_cmd` con `--video`, tipos antiguos intactos,
multitud, y guarda de confirmación desconocida).
Suite completa: **208 tests OK** (antes 188; +20 nuevos, 0
regresiones).

(Sección fusionada en `BACKEND_IMPROVEMENTS.md` el 2026-12-09; se eliminó `BACKEND_IMPROVEMENTS_PASO3_DRAFT.md`.)


## 10. Paso 4 — Preparación del reentrenamiento (2026-12-09, Game-view, sin entrenar)

**Estado:** preparado solo en local (`~/workspace/game-view-work/`).
No se ha subido a GitHub, no se toca Match_view, no se toca
`modelo_propio.pt`, **no se ha entrenado nada** (no hay GPU ni
imágenes en este entorno), no hay RF-DETR ni eventos automáticos
(tiros/goles/córners).

**Archivos:** `retrain_prep.py` (nuevo, solo stdlib),
`tests/test_retrain_prep_paso4.py` (nuevo, 35 tests),
`Game-view_Paso4_Retrain.ipynb` (nuevo, Colab T4). No se modifican
`training_pipeline.py`, `retrain_experiment.py`,
`hard_example_mining.py` ni `modelo_propio.pt`.

### Qué está preparado

- `build_retrain_plan()` → dict JSON-serializable con los
  hiperparámetros exactos del experimento 2026-11-17 (ver abajo),
  los modelos a comparar (YOLO11n fine-tune desde `modelo_propio.pt`
  vs YOLO11s preentrenado), el holdout provisional, el split por
  partido, el oversampling del balón (duplicar x1 las imágenes con
  balón; 4.887 entradas de train en 2026-11-17) y los criterios de
  aceptación propuestos.
- `choose_holdout_match(match_counts, exclude=None,
  preferred=...)`: elige UN partido completo como holdout y devuelve
  su id. Falla con `ValueError` si no existe en el manifiesto, si
  tiene menos de 50 fotogramas (umbral documentado en
  `MIN_HOLDOUT_FRAMES`), si está en `exclude` o si aparece también
  en train. Criterio: partido completo fuera de train Y de val,
  nunca fotogramas adyacentes del mismo partido repartidos entre
  splits.
- `validate_retrain_plan(plan, available)` /
  `check_missing_data(available)`: dado lo disponible (dict de
  artefactos o resultado de `audit_dataset`), devuelven la lista
  exacta de lo que falta, con rutas esperadas. Si faltan las
  imágenes, el plan lo dice explícitamente y no intenta entrenar.
- `incorporate_hard_examples(plan, manifest)`: decide qué fotogramas
  del Paso 3 entrarían al dataset. Solo incorpora fotogramas con
  etiqueta humana ya corregida (`{stem o frame, label_path}`),
  validando que la etiqueta exista y sea YOLO válida (clases 0/1,
  5 campos), que el fotograma exista y que el stem no duplique uno
  ya presente. Sin etiquetas corregidas devuelve 0 incorporados y
  lo dice. **Nunca autoetiqueta a partir del tracking.**
- `apply_holdout_exclusion(data_dir, holdout_match_id)` +
  `rebuild_oversampled_train_list(data_dir)`: `prepare()` no acepta
  holdout (incluye los 18 partidos en train y val, como en
  2026-11-17), así que la exclusión se hace después: mueve (no
  borra) las imágenes y etiquetas del holdout a
  `holdout_excluded/{split}/`, regenera `train_oversampled.txt` y
  escribe `holdout_exclusion.json`. `audit.json` sigue describiendo
  el dataset previo a la exclusión; el registro autoritativo es
  `holdout_exclusion.json`. Falla si ningún stem corresponde al
  holdout (id equivocado: mejor fallar que entrenar con el holdout
  dentro).

### Auditoría sin imágenes (resultado esperado, verificado en local)

`python training_pipeline.py --dataset dataset --audit` en este
entorno (sin carpeta `dataset/`):

```json
{
  "ready": false,
  "issues": [
    "data.yaml missing",
    "images/train: no images found",
    "images/val: no images found"
  ],
  "splits": {"train": {"images": 0, "labels": 0},
             "val": {"images": 0, "labels": 0}}
}
```

El audit reporta `not ready` sin inventar datos. Los tests añaden
un dataset sintético mínimo en un directorio temporal que demuestra
que `audit_dataset` detecta ready / missing / duplicados entre
splits.

### Qué falta exactamente (lista de datos con rutas)

- `Drive / Git Hub / dataset_yolo_propio_images.zip` (580.967.795
  bytes esperados, los del 2026-11-17).
- `images/train` e `images/val` (descomprimidos del ZIP; 3.502 /
  876 en 2026-11-17; faltan 397 / 99 `cirbonero_r2`).
- `dataset/labels/train` y `dataset/labels/val` (del repo
  Game-view; 4.874 etiquetas en total).
- `modelo_propio.pt` (repo Game-view; NO se modifica).
- `yolo11s.pt` (Ultralytics / repo; el notebook lo descarga si
  falta).
- `hard_examples/` con las etiquetas corregidas a mano del Paso 3
  (nunca autoetiquetas; es el único dato no bloqueante: sin ellas
  se entrena igual y se avisa).
- `dataset/data.yaml` (lo genera `prepare()`; sin él el audit da
  `not ready`).
- Confirmación de Josenrique del holdout provisional (o de un 19º
  partido no visto).

### Holdout provisional y por qué

**Sevilla Atlético vs Betis Deportivo** (una sola línea en
`retrain_prep.py`: `DEFAULT_HOLDOUT_MATCH`, y en el notebook:
`HOLDOUT_MATCH`). No es Cirbonero B vs Milagres: es el equipo de
Josenrique, la ronda 2 de ejemplos difíciles del Paso 3 y candidato
al vídeo VEO de prueba de 10 minutos; reservarlo lo sacaría del
entrenamiento y podría solaparse con ese vídeo. Es un derbi de
filiales, partido completo y representativo del nivel del dataset.
Es **provisional**: Josenrique debe confirmarlo y lo ideal sería un
19º partido no visto, no uno de los 18. El `match_id` real
(derivado de los stems con `retrain_experiment.match_id`) se fija
en Colab a partir del manifiesto de `audit.json`, porque aquí no
hay dataset; si el id no está en el manifiesto, el notebook falla
mostrando la lista de ids disponibles.

### Hiperparámetros (los del experimento 2026-11-17)

Resolución 960, batch 8, semilla 42, AdamW, máx 60 épocas,
paciencia 12, lr0 0,001, lrf 0,01, weight_decay 0,0005,
warmup 3 épocas, close_mosaic 10, mosaic 0,5, mixup 0,
degrees 2, translate 0,05, scale 0,3, shear 0, perspective 0,
hsv_h 0,015, hsv_s 0,5, hsv_v 0,3, flipud 0, fliplr 0,5, amp,
determinista. Validación: conf 0,001 / IoU 0,7. Umbral fijo:
conf 0,25 / matching IoU 0,5 / NMS 0,7. CPU benchmark: 40
muestras, 2 hilos.

### Criterios de aceptación propuestos (no resultados medidos)

Sobre el baseline del 2026-11-17 (balón precisión 0,652, recall
0,70, mAP50 0,685, FP balón 138, recall balón diminuto 0,668 con
193 cajas; jugadores precisión 0,860, recall 0,921): precisión del
balón claramente > 0,652, recall no < 0,70, FP del balón -30% o
más (≤ 96), mejor recall del balón diminuto y sin empeorar
jugadores. Se evalúan en el Paso 5 contra anotación humana, no
sobre autoetiquetas.

### Advertencia: no desplegar sin Paso 5

No desplegar por mAP global sobre autoetiquetas. Antes de
sustituir pesos, exigir evaluación contra anotaciones humanas
verificadas de partidos inéditos con `model_evaluation.py`
(Paso 5, validación A/B baseline contra candidato). Los pesos
resultantes son candidatos; `modelo_propio.pt` queda intacto.

### Cómo lo corre Josenrique en Colab

`Game-view_Paso4_Retrain.ipynb` (T4), celdas en orden: 0 GPU,
1 montar Drive, 2 clonar Game-view main (registra el hash de
`modelo_propio.pt`), 3 requirements + `yolo11s.pt`, 4 copiar el
ZIP de Drive y descomprimir, 5 `audit_dataset`, 6 plan y qué
falta (poner `HOLDOUT_CONFIRMADO = True` solo tras confirmar el
holdout), 7 `prepare()`, 8 resolver el holdout y excluirlo +
re-audit, 9 incorporar los ejemplos difíciles corregidos (si
existen), 10 poner `EJECUTAR_ENTRENAMIENTO = True` y entrenar
ambos candidatos (artefactos en una carpeta nueva de Drive
`Match_view_retraining_<timestamp>Z`, sin sobrescribir la del
2026-11-17), 11 cierre: verifica `modelo_propio.pt` intacto y
lista los pesos candidatos, NO desplegados.

### Tests

`tests/test_retrain_prep_paso4.py`: 35 tests nuevos (plan con
hiperparámetros exactos y JSON-serializable, holdout completo y
fuera de train, holdout inexistente / con pocos fotogramas /
en train / excluido, `check_missing_data` con fixtures temporales,
`incorporate_hard_examples` con etiquetas válidas e inválidas y
sin etiquetas humanas, audit sobre dataset inexistente y sobre
dataset sintético mínimo, exclusión del holdout con regeneración
de la lista sobremuestreada). Suite completa: **243 tests OK**
(antes 208; +35 nuevos, 0 regresiones). Ningún test entrena ni
mockea un entrenamiento como si hubiera ocurrido.

## 11. Paso 5 — Validación A/B y medición del baseline (2026-12-09, Game-view)

**Estado:** implementado solo en local
(`~/workspace/game-view-work/`). No se ha subido a GitHub, no se
toca Match_view, no se toca `modelo_propio.pt`, **no se ha
reentrenado nada**, no hay RF-DETR ni eventos automáticos
(tiros/goles/córners). No hay resultados en vídeo real: no existe
aún anotación humana del clip de 10 minutos, así que no se puede
afirmar ninguna mejora porcentual.

**Archivos:** `ab_validation.py` (nuevo, solo stdlib salvo
`model_evaluation`), `tests/test_ab_validation_paso5.py` (nuevo,
24 tests sintéticos), `Game-view_Paso5_Validacion_AB.ipynb`
(nuevo, Colab T4). No se modifican `model_evaluation.py`,
`ball_fidelity.py`, `retrain_experiment.py`, `video_track.py` ni
`modelo_propio.pt`.

### Qué compara

Tres corridas de `video_track.py` sobre el **mismo vídeo VEO de
10 minutos** y con el **mismo saque inicial** y los mismos
parámetros (`--device cuda --max-minutes 10 --imgsz 1280 --conf
0.10 --ball-conf 0.2 --camera-mode seguimiento`):

- **baseline**: código anterior al Paso 1 (sin fidelidad ni
  segundo voto), con `modelo_propio.pt`.
- **candidate**: main actual con Paso 1+2, con
  `modelo_propio.pt` y `--ball-model hf`.
- **retrained** (opcional): main actual con los pesos candidatos
  del Paso 4 (`--yolo-model <pesos candidatos>`, nunca
  `modelo_propio.pt` sobrescrito) y `--ball-model hf`.

Las 3 se comparan contra la **misma anotación humana**
(`anotaciones_balon.json`, 60 fotogramas, 1 cada 10 s, formato
de la plantilla; `t` en tiempo absoluto del vídeo, igual que la
`t` del tracking JSON). `compare_runs(ground_truth, trackings,
fp_types=None, tiny_report=None)` devuelve por corrida las
métricas, el bloque de fidelidad, el desglose de FP por tipo, el
balón diminuto y, por candidato, el veredicto por criterio.

### Qué métricas salen de model_evaluation.py

`ab_validation.py` reutiliza `evaluate_tracking` (y
`evaluate_events`) sin reimplementar el matching ni inventar
métricas HOTA/IDF1. Por corrida: balón TP/FP/FN, precisión,
recall y F1; jugadores TP/FP/FN, precisión y recall; error medio
de posición del balón; cambios de ID observados (solo en los
instantes anotados); fotogramas anotados emparejados. El bloque
`ball_fidelity` se reporta tal cual viene en el tracking:
cobertura de balón YOLO confirmado (%), huecos > 1 s,
aislados rechazados, saltos imposibles rechazados, YOLOv9
recuperados, desacuerdos rechazados y tasa de invocación YOLOv9.
Un tracking anterior al Paso 1 no trae ese bloque: se reporta
como no disponible, no se inventan ceros.

### Qué NO mide (sin datos opcionales de Josenrique)

- **FP por tipo** (logo, línea blanca, pie, duplicado, salto
  imposible, otro): `evaluate_tracking` no lo da. Solo existe si
  Josenrique clasifica a mano cada FP (como pide el kit del Paso
  1) y se pasa como `fp_types` (dict `{corrida: [{t, type}, ...]}`)
  o `--fp-types fp_types.json`. Sin él, el campo es
  `{"status": "not_available", "reason": "requiere clasificación
  manual de Josenrique"}`. Los FP sin clasificar se cuentan como
  `unclassified_fp`, nunca se les inventa un tipo.
- **Recall de balón diminuto**: el balón anotado es un punto
  [x, y] sin tamaño, así que `evaluate_tracking` no lo da. Solo
  existe (a) a nivel de imagen con tamaño de caja, como en
  `fixed_threshold_counts` de `retrain_experiment.py`
  (`tiny_tp`/`tiny_total` de la clase 0, diminuto = lado máximo
  <= 10 px tras reescalar el lado mayor a 960), pasado como
  `tiny_report` (dict `{corrida: informe}` o un único informe
  con campo `"run"`; un único informe sin `"run"` es ambiguo y
  falla), o (b) si la anotación trae un tamaño opcional del balón
  (`ball_size`, en píxeles a 960, mismo umbral de 10 px): en ese
  caso se reutiliza `evaluate_tracking` sobre el subconjunto de
  fotogramas diminutos. Sin ninguno de los dos, el campo es
  `{"status": "not_available"}`.

### Criterios de aceptación propuestos (no resultados medidos)

Sobre el baseline del 2026-11-17 (balón precisión 0,652, recall
0,70, FP balón 138, recall balón diminuto 0,668): precisión del
balón claramente > 0,652; recall del balón no < 0,70; FP del
balón -30% o más frente al baseline; mejor recall de balón
diminuto que el baseline. Cada criterio es "pass" / "fail" /
"unknown" (sin datos para medirlo). El veredicto global es
"accepted" solo si TODOS los criterios medibles pasan;
"rejected" si alguno medible falla; "blocked" si falta el ground
truth o falta alguna corrida (la corrida "baseline" es
obligatoria; sin ella no hay comparación A/B). Los jugadores se
comparan en la tabla pero no son un criterio de veredicto.

### Cómo obtener el baseline

No existe ningún flag para desactivar Paso 1/2:
`_analizar_impl` en `video_track.py` llama a
`apply_ball_fidelity` siempre, y la CLI no trae ninguna opción
para apagarlo, así que **no se añade un flag nuevo**. El método
es por git:

1. Clonar Game-view en una carpeta aparte
   (`/content/Game-view-baseline` en Colab).
2. Calcular el padre del Paso 1 (commit `737f9b1`, que subió
   `ball_fidelity.py`): `git rev-parse
   737f9b1c77e010be7ce03d0ba7af24cd19323bb6^`. El hash del padre
   no se inventa: se calcula desde ese commit conocido. (En
   local, `~/workspace/game-view-work/.git` no tiene ningún
   commit — todo el trabajo está sin commitear — así que este
   paso solo se puede hacer tras clonar desde GitHub.)
3. Hacer checkout de ese commit y verificar que no existen
   `ball_fidelity.py` ni `ball_second_vote.py`.
4. Copiar `modelo_propio.pt` junto a ese código y correr **sin**
   `--ball-model` (el segundo voto no existía antes del Paso 2),
   con los mismos parámetros que las demás corridas.
5. Volver a main para las corridas de candidato y reentrenado.

Cada corrida escribe su tracking en `<vídeo>_clips/
<vídeo>_tracking.json` junto al vídeo, así que las 3 corridas
usan **copias separadas del vídeo** en carpetas separadas
(`runs/baseline/`, `runs/candidato/`, `runs/reentrenado/`); si
no, cada corrida sobrescribiría el tracking de la anterior.

### Uso

```bash
python ab_validation.py --ground-truth anotaciones_balon.json \
  --baseline tracking_baseline.json \
  --candidate tracking_candidato.json \
  [--retrained tracking_reentrenado.json] \
  [--fp-types fp_types.json] \
  [--tiny-report tiny_reports.json] \
  --output evaluacion_ab.json [--report evaluacion_ab.md]
```

Falla con un error claro (código 2, sin escribir informe) si
falta el ground truth o el baseline. El informe `.md` incluye
la advertencia: sin anotación humana no se puede afirmar mejora
porcentual; cobertura no es precisión.

### Cómo lo corre Josenrique en Colab

`Game-view_Paso5_Validacion_AB.ipynb` (T4), celdas en orden:
0 GPU, 1 montar Drive, 2 clonar Game-view main (registra el
hash de `modelo_propio.pt`), 3 configuración (vídeo, saque en
MM:SS, anotación, pesos reentrenados opcionales) — si falta el
vídeo, el saque, `modelo_propio.pt` o la anotación, la celda se
detiene diciendo exactamente qué falta; 4 copiar los modelos y
preparar las 3 carpetas de corrida con copias separadas del
vídeo; 5 baseline por git (padre del Paso 1, sin `--ball-model`);
6 candidato (main, `--ball-model hf`); 7 reentrenado (opcional,
se salta si no hay pesos); 8 `ab_validation.py` (vuelve a
comprobar la anotación antes de comparar); 9 tabla comparativa
y veredicto; 10 cierre: verifica `modelo_propio.pt` intacto.
Los informes quedan en Drive en
`Game-view-Colab/paso5_validacion_ab/` (`evaluacion_ab.json`,
`evaluacion_ab.md`).

### Tests

`tests/test_ab_validation_paso5.py`: 24 tests nuevos, todos
sintéticos con resultados calculados a mano (sin vídeo real ni
anotaciones reales): candidato con menos FP y recall igual o
mejor → accepted; candidato con recall < 0,70 → fail/rejected;
candidato con precisión ≤ 0,652 → fail; sin ground truth →
`ValueError` (CLI: código 2 sin informe); sin baseline →
blocked; sin candidato → blocked; reentrenado con veredicto
propio; FP por tipo con y sin archivo (parcial → FP sin
clasificar contados, tipo inválido → error); balón diminuto con
y sin `tiny_report` (mejor → pass, peor → fail, informe único
sin `"run"` → error) y con `ball_size` en la anotación; bloque
`ball_fidelity` comparado entre corridas (presente tal cual en
el candidato, no disponible en un tracking anterior al Paso 1);
CLI de extremo a extremo en subproceso. Suite completa: **267
tests OK** (antes 243; +24 nuevos, 0 regresiones). Ningún test
usa vídeo real ni anotaciones reales.

## 12. Paso 6 — Eventos, lo último: evaluación del clasificador temporal (2026-12-09, Game-view)

**Estado:** implementado solo en local
(`~/workspace/game-view-work/`). No se ha subido a GitHub, no se
toca Match_view, no se toca la PR #2, no se toca
`modelo_propio.pt`, **no se ha entrenado nada**, no se reactivan
los eventos en producción. No hay resultados en vídeo real: no
existe aún anotación humana de tiros/córners/goles, así que no se
puede afirmar que los eventos funcionen.

**Archivos:** `event_evaluation.py` (nuevo, solo stdlib salvo
`model_evaluation`, `event_candidates` y
`temporal_event_evidence`), `tests/test_event_evaluation_paso6.py`
(nuevo, 28 tests sintéticos). No se modifican `video_track.py`,
`event_candidates.py`, `temporal_event_evidence.py`,
`model_evaluation.py` ni `ab_validation.py`: la puerta de
producción sigue siendo la misma (`suggest_key_moments` devuelve
`[]` por defecto; las hipótesis temporales siguen marcadas como
`experimental_unverified`).

### Qué evalúa

`evaluate_temporal_events(ground_truth, tracking, tolerance_s=2.0,
kickoff_s=None)` puntúa el clasificador temporal existente contra
eventos anotados por humano y devuelve TP/FP/FN, precisión, recall
y F1 por tipo (`shot`, `corner`, `goal`) y en total, más la puerta
de activación. El matching es el mismo que en
`model_evaluation.evaluate_events` (voraz al más cercano, cada
verdad se empareja una sola vez) y reutiliza su `_score_counts`;
no reimplementa métricas. Se puede usar desde `ab_validation.py`
o desde `model_evaluation.py` con el mismo formato de ground truth
(`{"events": [{"type": "shot"|"corner"|"goal", "t": ...}]}`,
`t` en tiempo absoluto del vídeo).

### Solo balón confirmado Paso 1+2

`confirmed_ball_samples()` solo deja pasar muestras con
`bf == "yolo"` Y `bc == True` (en muestras internas,
`ball_confirmed`). Un balón `kalman` o `interpolado`, o un
`bf == "yolo"` sin confirmar (detección aislada rechazada por la
persistencia del Paso 1), NUNCA genera una predicción de evento.
El informe incluye `confirmed_ball_samples` y
`confirmed_ball_pct`: cobertura, no precisión.

### De dónde sale cada predicción (modo evaluación, no producción)

- **Tiro:** `experimental_shot_sequences` (jugador a <= 2,5 m
  antes del desplazamiento, al menos 4 observaciones YOLO
  seguidas en trayectoria coherente hacia portería, velocidad
  12–42 m/s). La vía geométrica de tiros de
  `event_candidates.py` NO se usa: no exige jugador cercano, es
  más débil y duplicaría el mismo tiro.
- **Córner:** `suggest_key_moments(experimental=True)` filtrado a
  córner (balón parado >= 0,5 s junto a una esquina y salida clara
  hacia el interior).
- **Posible gol:** la misma función, filtrada a gol (cruce medido
  de la línea con observaciones a ambos lados y balón entre
  postes). Nunca se infiere un gol por entrar en el área ni por
  un tiro.

Todas las predicciones llevan `status`
`experimental_unverified` o `suggested`: ninguna es un evento
confirmado.

### Puerta de activación (umbrales propuestos, no medidos)

`check_activation_gate()` devuelve `accepted` solo si los tres
tipos pasan a la vez: al menos 5 eventos anotados por tipo
(`MIN_LABELLED_EVENTS_PER_TYPE = 5`), precisión >= 0,80 y recall
>= 0,70 por tipo. `rejected` si algún tipo medible falla;
`blocked` en cualquier otro caso (falta anotación o métrica sin
definir). Mientras el veredicto no sea `accepted`, los eventos
siguen desactivados en producción. Un tipo sin eventos anotados
queda como `unknown`, nunca como aprobado.

### Qué NO hace

- No inventa eventos ni etiquetas: un tipo de evento anotado
  desconocido (p. ej. `pass`) o un evento sin instante numérico
  es `ValueError`, no se reinterpreta. Un tracking sin muestras
  también es `ValueError`.
- No modifica el tracking ni escribe en él: el CLI solo lee el
  ground truth y el tracking y escribe el informe de salida.

### Uso

```bash
python event_evaluation.py --ground-truth eventos_anotados.json \
  --tracking partido_tracking.json \
  [--tolerance 2.0] --output evaluacion_eventos.json \
  [--report evaluacion_eventos.md]
```

Falla con un error claro (código 2, sin escribir informe) si
falta el ground truth o el tracking, o si la anotación trae un
tipo o instante inválido. El informe `.md` incluye la
advertencia: eventos no validados en vídeo real.

### Vía alternativa: OpenSportsLab Ball Action Spotting

Estado documentado en `event_evaluation.OPENSPORTSLAB_ALTERNATIVE`
y en `MODEL_INTEGRATIONS.md` sección 2; **no instalado ni
ejecutado aquí** (ni en este entorno ni en el principal):

- Modelo `OSL-loc-snbas-2025-e2e`, revisión `54e24a6`, checkpoint
  de unos 152 MB (AGPL-3.0), en
  https://huggingface.co/OpenSportsLab/OSL-loc-snbas-2025-e2e.
- Código `opensportslib`, revisión
  `b2fe8f16a35336d93b1b0eabe1741bbbbc36cd68`
  (`requirements-actions.txt`).
- Entorno aparte Python 3.12: `python setup_model_envs.py actions`
  (`.model-envs/actions`); no se instala en el entorno principal.
- Entrada: tramo de vídeo a 25 fps y 398 × 224; salida normalizada
  por `model_jobs.normalize_actions` (12 clases, NMS temporal de
  2 s, umbral 0,5 por defecto). Entrada en `action_review.py`
  sobre un tracking ya guardado, sin repetir el tracking.
- Clases relevantes para este paso: `SHOT` → `shot`, `GOAL` →
  `goal`. **No tiene clase de córner**: un córner seguiría
  necesitando la heurística geométrica o anotación manual.
- Se evalúa con la misma puerta que la vía temporal: sus
  propuestas (`source: opensportslab_ball_action`, `status:
  suggested`) se puntúan contra eventos anotados por humano con
  los mismos umbrales propuestos. Sin clips etiquetados de tiros
  y goles, tampoco se puede afirmar nada de OSL.

### Qué falta exactamente para poder activar los eventos con seguridad

Clips etiquetados por humano (anotación manual, nunca
autoetiquetas del tracking), con `t` en tiempo absoluto del vídeo:

- **Tiros:** al menos 5 tiros anotados (mínimo propuesto para
  evaluar; más es mejor), con variedad: a puerta y fuera, desde
  dentro y fuera del área, con y sin portero visible. Sin ellos,
  la precisión/recall de `shot` es `unknown` y la puerta queda
  bloqueada.
- **Córners:** al menos 5 córners anotados (saque de esquina
  completo: balón parado en la esquina + ejecución). OSL no
  cubre este tipo: solo la vía geométrica o la anotación manual.
- **Goles:** al menos 5 goles anotados, con el instante del cruce
  de la línea. Son los más escasos: en un solo partido puede no
  haber 5, así que probablemente hagan falta varios partidos.
- **Clips negativos:** tramos con pases largos, centros y
  despejes hacia portería sin tiro (los falsos positivos
  esperables del clasificador temporal) y balones parados en
  esquina que NO son córner, para medir FP de verdad. Sin
  negativos, una precisión de 1,0 no significa nada.
- **El mismo vídeo VEO y el mismo saque** que el tracking
  evaluado, para que las `t` anotadas y las del tracking
  coincidan; y balón confirmado suficiente en esos tramos (si el
  balón no está confirmado en el instante del evento, el evento
  es FN por construcción, no por el clasificador).

Hasta tener esa anotación y un veredicto `accepted`, los eventos
siguen desactivados: `analyze_video` devuelve `results == []` y
`suggested_events == []` en producción.

### Tests

`tests/test_event_evaluation_paso6.py`: 28 tests nuevos, todos
sintéticos con resultados calculados a mano (sin vídeo real ni
anotaciones reales): solo balón YOLO confirmado genera eventos
(kalman/interpolado/yolo sin confirmar no predicen nada); tiro
temporal con jugador cercano y 4 YOLO seguidas (y sin jugador,
con solo 3, o lento, no predice); córner parado + reanudación (y
sin reanudación, no); cruce medido de línea de gol (y balón que
se para antes, no); puntuación por tipo (TP/FP/FN, precisión y
recall exactos, tolerancia límite 2,0 s); ground truth vacío solo
mide FP; tipo desconocido o instante inválido es error; tracking
sin muestras es error; producción sigue desactivada por defecto;
puerta accepted con 5 anotados por tipo y métricas perfectas,
rejected con precisión 5/7 = 0,714 < 0,80, blocked con menos de 5
anotados por tipo; estado de OpenSportsLab documentado como no
instalado/no evaluado; CLI de extremo a extremo en subproceso y
fallo con código 2 sin escribir informe si falta el ground truth.
Suite completa: **295 tests OK** (antes 267; +28 nuevos, 0
regresiones). Ningún test usa vídeo real ni anotaciones reales.

## 13. YOLO11n SoccerNet ball como segundo voto del balón (2026-12-09, Game-view, solo local)

**Estado:** implementado solo en local
(`~/workspace/game-view-work/`). No se ha subido a GitHub, no se
toca Match_view, no se toca la PR #2, no se toca
`modelo_propio.pt`, **no se ha entrenado nada**, no se reactivan
los eventos en producción. No hay resultados en vídeo real: el
modelo no publica mAP numérico y SoccerNet es retransmisión
profesional, no VEO en plano abierto.

**Decisión:** este es el candidato decidido como mejor y más
rápido solo para el balón, por orden de Josenrique el 2026-12-09:
no quiere volver a reentrenar (lo ha intentado muchas veces y
cree haber llegado al límite) ni correrlo en local ni gastar
memoria. YOLO11n es la variante más pequeña y rápida de YOLO11
(~2,6 M de parámetros, ~6,5 GFLOPs), una sola clase balón,
frente a YOLOv9c con 25,5 M de parámetros y 102,8 GFLOPs, y
frente al modelo oficial de RoboFlow, que en su versión 1
publicada tiene balón con recall 0,40 y mAP50 0,42. Es una
decisión de candidato a probar en VEO, no una mejora medida.

**Modelo:** `bambezius/yolo11n-soccernet-ball` (Hugging Face),
`best.pt`, YOLO11n afinado solo para el balón con anotaciones
SoccerNet-v3. La página dice que `best.pt` es el mejor
checkpoint por mAP50-95 de validación, pero NO publica el valor
numérico: no se afirma ninguna métrica. Se carga con
`ultralytics.YOLO(".../best.pt")`.

**Archivos:** `soccernet_ball.py` (nuevo),
`tests/test_soccernet_ball.py` (nuevo, 16 tests). No se modifican
`video_track.py`, `ball_second_vote.py`, `roboflow_ball.py`,
`modelo_propio.pt` ni las secciones 1-12 de este documento.

### Qué hace

- `SoccernetBallClient` carga `best.pt` con carga perezosa de
  `ultralytics` (error claro con `pip install ultralytics` si
  falta) y descarga con `hf_hub_download` (repo público,
  `token=False`, error claro con `pip install huggingface_hub`
  si falta) o usa la caché local
  `models/yolo11-soccernet/best.pt` (la ruta que sugiere la
  página: `hf download bambezius/yolo11n-soccernet-ball best.pt
  --local-dir models/yolo11-soccernet`). Los pesos nunca se suben
  al repo. No hay ninguna clave de API.
- `parse_soccernet_detections` normaliza las cajas YOLO a
  candidatas de balón en formato Game-view (plano 0-100, `px` /
  `py`, `w` / `h`, `conf`, `detector="soccernet_ball"`),
  filtrando solo la clase balón, con recorte al fotograma y
  umbral de confianza (0,2 por defecto).
- `extract_ball_class_ids` saca los ids de clase balón de
  `model.names`; si el checkpoint trae una única clase sin
  nombre reconocido, se asume que es el balón (el repo es
  solo-balón).
- `decide_soccernet_vote` reutiliza `decide_second_vote` del
  Paso 2 (acuerdo / recuperación / desacuerdo, sin comparar
  confianzas entre modelos) y reetiqueta la recuperación como
  `soccernet_ball`. `should_invoke_soccernet` usa la misma
  política que el Paso 2: solo fotogramas dudosos o sin balón
  base, nunca en cada fotograma.
- Un balón recuperado pasa después por la persistencia del Paso 1
  (3 detecciones YOLO compatibles en 0,5 s) antes de
  confirmarse y alimentar la posesión, como cualquier balón YOLO.

### Qué falta para la A/B en Colab

La comparación es con el mismo clip de 10 minutos de VEO y el
mismo saque que la validación A/B del Paso 5 (base contra base
más SoccerNet, y base más RoboFlow): precisión del balón > 0,652,
recall no < 0,70 y falsos positivos del balón reducidos al menos
un 30 %. Falta:

- El vídeo VEO de 10 minutos y el minuto del saque (MM:SS), y la
  anotación humana de 60 fotogramas: solo Josenrique puede
  darlos.
- Descargar `best.pt` en Colab con GPU (`hf download
  bambezius/yolo11n-soccernet-ball best.pt --local-dir
  models/yolo11-soccernet`, o dejar que el cliente lo descargue
  solo) e instalar `ultralytics` en la sesión de Colab. No se
  corre en el C: local de Josenrique.

### Tests

`tests/test_soccernet_ball.py`: 16 tests nuevos, todos
sintéticos con mocks de ultralytics (sin descargar pesos reales
ni llamar a la red): solo clase balón y coordenadas 0-100, balón
de confianza baja descartado, respuesta vacía o malformada sin
candidatas, recorte al fotograma, confianza inválida, clase
no-balón descartada, ids de clase balón desde `names`, clase
única sin nombre asumida balón, varias clases sin balón sin ids,
pesos inexistentes, ultralytics ausente con error claro,
`predict` con modelo falso, recuperación con base ausente y
etiqueta `soccernet_ball`, acuerdo que mantiene la base,
invocación solo en fotogramas dudosos, y contadores. Verificado
con `~/workspace/.gv-venv/bin/python -m unittest
tests.test_soccernet_ball -v`: **16 tests OK**. La suite
completa no se re-verificó en este entorno porque falta `cv2`:
no se afirma su total.

## 14. Entrenamiento YOLO26 small estilo GemsLabs (2026-12-09, Game-view, solo notebook de Colab, sin entrenar)

Josenrique pidió hacer lo mismo que GemsLabs para nuestra herramienta, tras
ver su vídeo «How to Train a Custom YOLO Object Detection Model | Football
Dataset + Roboflow + Colab (part1)» (https://www.youtube.com/watch?v=zou65qXoD38).
Eso reabre el reentrenamiento solo para este caso en Colab con GPU, no en
local: su decisión anterior de no reentrenar queda aparcada para este
entrenamiento, no borrada (ver Paso 4, sección 10).

### Qué es la receta de GemsLabs y qué se adapta

GemsLabs entrena YOLO26 small en Colab T4 gratis, con clases jugador, balón
y árbitro, etiquetado en Roboflow con autoetiquetado SAM 3 y revisión manual,
confianza 50 % general y ~40 % para el balón, división 80/10/10, 40-100
épocas para un prototipo e imgsz 640 o 1280 para el balón. Su vídeo no publica
ninguna cifra de precisión o mAP: solo afirmaciones cualitativas, y su
material es retransmisión de la Premier League, no VEO en plano abierto.

Adaptaciones a Game-view, documentadas en el notebook:

- **imgsz 1280, no 640:** en VEO el balón mide 3-5 px a 640 y 6-10 px a 1280.
- **60 épocas máx. con paciencia 12** (plan del Paso 4), batch 8, semilla 42,
  AdamW, lr0 0,001. YOLO26 trae MuSGD de serie; se usa AdamW para que el
  resultado sea comparable con el experimento 2026-11-17.
- **Entrena DESDE `yolo26s.pt` preentrenado** (9,5 M de parámetros,
  20,9 GFLOPs, mAP50-95 48,6 en COCO; verificado en local: ultralytics
  8.4.231 lo carga, clases COCO con `sports ball` en 32). NO desde
  `modelo_propio.pt`: es YOLO11 y no sirve como punto de partida de YOLO26.
- **NO se usa la división 80/10/10 tal cual:** nuestro split ya es 80/20
  estratificado por partido (3.899 train / 975 val) y, además, se reserva un
  partido COMPLETO como holdout fuera de train y de val. Un reparto aleatorio
  80/10/10 mezclaría fotogramas adyacentes del mismo partido entre splits.
- **2 clases, no 3:** nuestras etiquetas solo tienen clase 0 (balón) y 1
  (jugador); la clase 2 (árbitro) está pendiente de etiquetado manual y
  `audit_dataset` la marcaría como inválida. El árbitro no se entrena aquí.
- **Oversampling x1 del balón** en train, como en el Paso 4.

### Notebook

`Game-view_YOLO26_Entrenamiento.ipynb` (23 celdas, 11 de código, validado
con `json.load` + `ast.parse`): 1) comprobar GPU T4, 2) montar Drive,
3) clonar/actualizar main de Game-view y fotografiar `modelo_propio.pt`,
4) instalar ultralytics y descargar `yolo26s.pt`, 5) copiar y descomprimir
`dataset_yolo_propio_images.zip` de Drive (580.967.795 bytes), 6) auditar
con `audit_dataset` y fijar el plan YOLO26 con holdout provisional
(Sevilla Atlético vs Betis Deportivo), 7) `prepare()` + exclusión del
holdout + re-audit, 8) incorporar ejemplos difíciles del Paso 3 solo si hay
etiquetas humanas corregidas, 9) entrenar YOLO26s, 10) validar el candidato
con `validate()` + `fixed_threshold_counts()` + `cpu_benchmark()` (de
`retrain_experiment.py`, a imgsz 960 para comparar con el baseline) más un
chequeo extra del balón a imgsz 1280 y confianza 0,40, 11) cierre con los
pesos como candidatos, sin desplegar.

Dos interruptores, ambos en `False` por defecto: `HOLDOUT_CONFIRMADO`
(celda 6) y `EJECUTAR_ENTRENAMIENTO` (celda 9). Solo entrena si Josenrique
pone AMBOS en `True` en Colab. Los artefactos van a una carpeta nueva en
Drive, `Match_view_yolo26_<timestamp>Z`, nunca a la del 2026-11-17.

NO se usa `retrain_experiment.run()`: está fijada a YOLO11n/YOLO11s con
imgsz 960. Tampoco se usa `validate_retrain_plan` del Paso 4: es específica
de YOLO11n/YOLO11s con imgsz 960 y rechazaría este plan; la puerta es
`check_missing_data` + la confirmación del holdout.

### Qué falta para poder entrenar en Colab

- El ZIP `dataset_yolo_propio_images.zip` en Drive, carpeta Git Hub
  (580.967.795 bytes, 4.378 imágenes; faltan 397/99 `cirbonero_r2`).
- Las etiquetas `dataset/labels/train` y `labels/val` del repo Game-view
  (4.874 etiquetas; verificadas en GitHub, las imágenes NO están en el repo).
- Confirmación del holdout provisional (Sevilla Atlético vs Betis Deportivo)
  o un 19º partido no visto.
- La anotación humana de los 60 fotogramas de Galapagar
  (`test_videos/anotaciones_galapagar_60.json`, aún sin rellenar) para la
  validación A/B del Paso 5 después del entrenamiento.

### Estado

Solo notebook, sin entrenar nada en local, sin subir nada a GitHub.
`modelo_propio.pt` queda intacto. Los pesos YOLO26s, cuando existan, serán
candidatos: la aceptación exige precisión del balón claramente por encima
de 0,652, recall no inferior a 0,70 y falsos positivos del balón reducidos
al menos un 30 %, medidos contra anotación humana en el Paso 5.

## 15. Adaptaciones del tutorial de RoboFlow (2026-12-09, Game-view, Paso 7)

Josenrique pidió aplicar también a nuestra herramienta el tutorial de
RoboFlow «Tutorial de IA para fútbol: Desde lo básico hasta las
estadísticas avanzadas con Python»
(https://www.youtube.com/watch?v=aBVGKoNZQUw, 22 ago 2024, 1:30:18).
Es un tutorial con YOLOv8 afinado (balón, portero, jugador, árbitro)
con solo unas 400 imágenes, imgsz 1280, ByteTrack solo para jugadores,
equipos por SigLIP + UMAP + K-Means, 32 puntos clave del campo con
YOLOv8x-pose, homografía a radar y diagrama de Voronoi de control
territorial, con metraje de la Bundesliga Data Shootout de Kaggle en
clips de 30 s de retransmisión. Su pipeline completo corre a ~1 fps
como prueba de concepto. No es un sistema terminado para partidos
completos en VEO.

### Los números, sin afirmar mejora

En su validación (49 imágenes, 1.174 instancias) el balón da
precisión 0,889, recall 0,578 y mAP50 0,70 con solo 45 balones. Nuestro
modelo, en 876 imágenes, da precisión 0,652, recall 0,70 y mAP50
0,685. El suyo es más preciso pero falla más balones; el nuestro
encuentra más, con más falsos positivos. El mAP50 es casi igual
(0,70 frente a 0,685), pero el suyo se mide con 45 balones y el
nuestro con 2.078 balones en el dataset. No se puede afirmar que su
receta mejore nuestro balón sin medirla en nuestro vídeo con
anotación humana.

### Qué se adoptó

- **Control territorial con Voronoi** (`territorial_control.py`,
  solo stdlib, sin scipy): cada celda del campo (105x68 m nominal)
  pertenece al equipo de su jugador visible más cercano; devuelve
  porcentaje de control por equipo, mapa de celdas y área por tercios,
  con la posesión suave del balón como desempate opcional. Se calcula
  en `_calcular_estadisticas` y sale en el informe y en el tracking
  JSON como `control_territorial_voronoi`. Es DESCRIPTIVO: con cámara
  VEO que sigue al balón solo se ven los jugadores visibles, no los
  22. Si no hay homografía válida o falta un equipo entero, el
  resultado es `unknown`, nunca un porcentaje inventado. No cambia la
  posesión (Paso 1) ni los eventos. Por coste, el resumen usa celdas
  de 2 m y una muestra de cada 25 (medido: ~24 ms por muestra a 1 m,
  ~6 ms a 2 m); la función por muestra usa 1 m por defecto.
- **Limpieza de la trayectoria del balón en metros**
  (`ball_pitch_cleaning.py`, solo stdlib): un punto de `ball_pitch_s`
  que implica más de 35 m/s (PITCH_MAX_SPEED_MS, el tope ya adoptado)
  y no lo confirma el siguiente punto se descarta, y se quitan los
  picos de salto y vuelta. Va en `_analizar_impl` después de la
  corrección del eje x y del rechazo de saltos colectivos, antes de
  las estadísticas, y la velocidad en campo se recalcula desde la
  trayectoria limpia. El contador sale en las estadísticas como
  `ball_pitch_cleaning` y en el informe. No toca el balón en escena,
  la posesión ni los eventos.

### Qué ya estaba cubierto y no se duplicó

- **imgsz 1280:** ya se usaba en análisis, por el mismo motivo que
  el tutorial (el balón es diminuto).
- **Un solo balón por fotograma:** `_elegir_balon` ya elige una sola
  candidata por fotograma por compatibilidad con la trayectoria, no
  solo por confianza. RoboFlow descarta el fotograma entero si hay
  más de un balón; aquí se conserva el mejor, que pierde menos balón.
- **Salto imposible en escena:** `_suavizar_balon` ya filtra saltos
  de más de 25 alturas/s, `_limpiar_picos_balon` quita los picos de
  teletransporte y vuelta, el Kalman rechaza innovaciones imposibles
  y la velocidad en campo ya se capaba a 35 m/s. El hueco real que
  quedaba era solo la trayectoria EN METROS: un punto imposible
  seguía en `ball_pitch_s` (contaba en los tercios y se dibujaba en
  el radar) aunque la distancia recorrida no lo acumulara. Eso es lo
  que limpia el Paso 7.
- **Promediado de la homografía en 5 fotogramas: NO se adopta.**
  RoboFlow promedia las matrices de homografía en una ventana de 5
  fotogramas porque su cámara de retransmisión es casi fija. En VEO
  la cámara sigue al balón: cada keyframe es una vista distinta y
  promediar matrices de vistas distintas es geométricamente
  inválido. `PitchMapper` ya lo documenta en el código y usa la H
  nueva de cada keyframe, con la última H válida aguantando hasta
  60 s. La docstring antigua que decía "se suaviza con la anterior
  (0,7/0,3)" no refleja el código y queda pendiente de corregir.

### Qué NO se adopta y por qué

- **ByteTrack: NO se reinstala.** Se quitó a propósito: con cámara
  VEO que sigue al balón, el pan/zoom entre muestras rompía sus
  tracks (de 18 personas a 0 en pocos fotogramas) y se tragaba el
  balón (0 % de muestras con balón frente a ~20 % con `predict()`).
  El tutorial lo usa solo para jugadores y solo con retransmisión
  estable, y ni siquiera sigue el balón con él: el balón solo se
  detecta por fotograma. Nuestra asociación propia por vecino más
  cercano sigue siendo la vía en VEO.
- **SigLIP + UMAP + K-Means para equipos: NO se implementa como
  sustituto.** Es pesado y offline (478 recortes, embeddings de 768
  dimensiones, reducción y clustering por partido) y nuestro
  clasificador por color HSV del torso + votos por track ID ya
  funciona por fotograma en el pipeline. Queda la puerta abierta a
  probarlo offline en Colab como comparación, no como sustituto.
- **32 puntos clave y radar:** ya estaban en Game-view (modelo de
  32 puntos documentado en `MODEL_INTEGRATIONS.md`, pendiente de
  validar con pesos reales; radar con controles de calidad). El
  Voronoi es la única pieza nueva de ese bloque.

### Tests

`tests/test_territorial_control_paso7.py`: 13 tests (rejilla y
empates, desempate por posesión, unknown sin un equipo o sin
homografía, porteros que cuentan como su equipo, árbitro y
desconocidos ignorados, resumen con media y muestras sin datos,
integración en `_calcular_estadisticas` sin cambiar el territorio
proxy). `tests/test_ball_pitch_cleaning_paso7.py`: 11 tests (línea
lenta intacta, pico eliminado, salto sin confirmar eliminado, salto
confirmado conservado como un saque de puerta, menos de 3 puntos sin
quitar nada, huecos None, umbral personalizado, solo se toca
`ball_pitch_s` y no el balón en escena, recálculo de velocidad con
retroceso de 0,5 s y capado a 35 m/s). Verificado con
`~/workspace/.gv-venv/bin/python -m unittest discover -s tests`:
**347 tests, 1 error preexistente** en
`test_soccernet_ball.ClientConfigTests.test_missing_ultralytics_raises_runtime_error`
(falla desde que ultralytics está instalado en el venv, antes del
Paso 7; no lo toca este paso). Sin entrenar, sin descargar pesos,
sin subir a GitHub.

### Qué falta para validar el Voronoi en vídeo real

- La anotación humana de los 60 fotogramas de Galapagar
  (`test_videos/anotaciones_galapagar_60.json`, aún sin rellenar):
  sin ella el Voronoi es descriptivo, no medido.
- Homografía válida en las muestras que se agregan: el resumen solo
  usa muestras con `pitch_ok` y ambos equipos visibles; en un partido
  VEO con cámara que sigue al balón, muchas muestras quedan fuera y
  el porcentaje es del juego visible, no del partido entero.
- Repetir en un partido VEO en plano abierto, el caso real de
  Game-view, no en retransmisión con cámara móvil como Galapagar.
