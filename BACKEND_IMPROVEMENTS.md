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
