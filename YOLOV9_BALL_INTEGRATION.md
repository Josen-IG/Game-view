# YOLOv9 como segundo voto del balón (Paso 2)

El detector base y sus pesos siguen siendo el detector principal.
El especialista opcional es `ball_detector.py`
(`SoccerBallDetector`, checkpoint `acatorcini/yolov9-soccer-ball`,
rev `b30df5a`, conf 0,2, imgsz 1280). Desde el Paso 2 ya **no** es
solo un fallback cuando no hay candidata base: es un segundo voto
en los fotogramas dudosos.

## Política (Paso 2, `ball_second_vote.py`)

YOLOv9 **no** corre en todos los fotogramas. Solo se invoca cuando
el fotograma es dudoso o no tiene balón base:

- sin candidata base,
- candidata base de confianza baja (< 0,25),
- candidata base incompatible con la trayectoria prevista.

Con base confiado y compatible con la trayectoria no se invoca.
La tasa de invocación se cuenta en el bloque `ball_fidelity`
(`yolov9_invoked` / `yolov9_invocation_rate_pct`).

Decisión, sin comparar nunca confianzas entre modelos:

- **Acuerdo**: base y YOLOv9 a <= 4,0 unidades de plano entre sí
  (una sigma base de `_elegir_balon`). Se queda el base y se marca
  `ball_detector="both"`.
- **Recuperación**: base ausente, o base incompatible / de confianza
  baja, y YOLOv9 compatible con la trayectoria prevista (posición
  prevista por velocidad constante, `sigma = 4,0 + 6,0 * dt`,
  proximidad gaussiana, tamaño plausible con balón ~12% de la altura
  mediana de un jugador y ratio 0,4-2,5, umbral 0,15, velocidad
  <= 25 alturas/s; sin predicción, tamaño plausible). Se acepta como
  balón YOLO con `detector="yolov9_soccer_ball"`.
- **Desacuerdo**: ambas presentes, lejos entre sí y ninguna
  compatible con la predicción. No se elige a ciegas la de más
  confianza: la muestra queda sin balón, el Kalman / la
  interpolación gestionan el hueco, y se cuenta en
  `yolov9_disagreement_rejected`.
- Si YOLOv9 no aporta ninguna candidata usable (por ejemplo, tamaño
  inverosímil), no es un desacuerdo: se queda el base.

Un balón recuperado por YOLOv9 **no** salta la persistencia del
Paso 1: pasa por `apply_ball_fidelity` (3 detecciones YOLO
compatibles en 0,5 s) antes de confirmarse y alimentar la posesión.

## Uso

Actívalo en el formulario de análisis de Streamlit (modo
automático), o con la API/CLI. Sin `--ball-model` el comportamiento
es el del Paso 1.

```bash
python video_track.py partido.mp4 --yolo-model /path/to/best.pt --ball-model hf --ball-conf 0.2 --device 0 --kickoff 06:00 --max-minutes 1 --sample-fps 5
```

`hf` descarga `v9b_best.pt` de `acatorcini/yolov9-soccer-ball`,
fijado a la revisión `b30df5a`. También se puede pasar una ruta
local de pesos. Usa `--device cpu` sin GPU CUDA. La CLI por defecto
usa CPU.

```python
from video_track import analyze_video_full
result = analyze_video_full(
    'partido.mp4', yolo_model='/path/to/best.pt',
    ball_model='hf', ball_conf=0.2, device='0', max_minutes=1,
    debug_muestras_path='specialist_samples.pkl',
)
```

Omitir `ball_model` / `--ball-model` mantiene el comportamiento
original. Los errores del especialista se muestran explícitamente
en lugar de desactivarlo en silencio. En las muestras brutas,
`ball_detector` identifica `base`, `yolov9_soccer_ball` o `both`
(acuerdo). El tracking JSON lo exporta como `bd` opcional. El `bf`
existente sigue distinguiendo las detecciones observadas de las
predicciones temporales; `bd` registra el detector en el fotograma
muestreado original, no el origen de un balón interpolado.

## Contadores (bloque `ball_fidelity`, versión 2)

- `yolov9_invoked`: muestras en las que se corrió YOLOv9.
- `yolov9_invocation_rate_pct`: % de muestras con invocación.
- `yolov9_agreement`: acuerdos base + YOLOv9.
- `yolov9_recovered`: balones recuperados por YOLOv9.
- `yolov9_disagreement_rejected`: desacuerdos rechazados (sin balón
  en la muestra).

También aparecen en el informe `.md`, en la sección
"Fidelidad del balón". Cobertura no es precisión: sin anotación
humana no se puede afirmar mejora porcentual.

## Validación

Pruebas sintéticas y de integración con detectores simulados
(`tests/test_ball_second_vote.py`, 25 tests): acuerdo,
recuperación con base ausente, recuperación con base incompatible,
desacuerdo rechazado, no invocar YOLOv9 cuando el base es confiado
y compatible, y que una recuperación aislada no se confirma sin
persistencia. Las pruebas anteriores del especialista
(`tests/test_ball_detector.py`, 7 tests) siguen pasando.

```bash
python -m unittest discover -s tests -p test_ball_second_vote.py
python -m unittest discover -s tests -p test_ball_detector.py
```

Estas usan salidas de detector simuladas: la carga real del
checkpoint, la memoria GPU, la latencia y la calidad de detección
aún necesitan validación en vídeo real. Compara el mismo clip corto
con y sin el especialista (ver "Prueba A/B en Colab" más abajo).
Revisa fotogramas etiquetados buscando balones perdidos y
detecciones falsas, y mide el tiempo de ejecución. El aumento de
cobertura por sí solo no prueba un aumento de precisión. Mantén los
demás modelos planificados desactivados hasta evaluar esta etapa.

## Prueba A/B en Colab (GPU, mismo clip de 10 min de VEO)

Usa el notebook `Game-view_Paso1_Colab.ipynb` (clona `main`,
instala dependencias, el vídeo y `modelo_propio.pt` están en
Drive). En la celda 7, corre primero **sin** YOLOv9 y después
**con** YOLOv9, sobre el mismo vídeo y el mismo saque inicial:

```bash
# A) Sin segundo voto (Paso 1)
python video_track.py /content/drive/MyDrive/Game-view-Colab/partido_10min.mp4 \
  --device cuda --max-minutes 10 --kickoff 00:00 \
  --yolo-model /content/Game-view/modelo_propio.pt \
  --imgsz 1280 --conf 0.10 --camera-mode seguimiento

# B) Con segundo voto YOLOv9 (Paso 2) — solo cambia esta línea
python video_track.py /content/drive/MyDrive/Game-view-Colab/partido_10min.mp4 \
  --device cuda --max-minutes 10 --kickoff 00:00 \
  --yolo-model /content/Game-view/modelo_propio.pt \
  --imgsz 1280 --conf 0.10 --camera-mode seguimiento \
  --ball-model hf --ball-conf 0.2
```

Sustituye la ruta del vídeo y el `--kickoff` por los tuyos. Cada
corrida escribe su propio `<vídeo>_clips/` junto al vídeo en Drive;
guarda el tracking de A antes de correr B, o renombra la carpeta,
para no sobrescribirlo. En la celda 8 lee el bloque
`ball_fidelity` de cada tracking y compara: cobertura de balón
YOLO confirmado, huecos > 1 s sin balón confirmado,
`yolov9_recovered`, desacuerdos rechazados y tasa de invocación.
En CPU local la doble inferencia es mucho más lenta, y con el
disco C: lleno (0 GB libres, 2026-12-09) no se debe correr el
análisis completo en local.

Upstream: https://huggingface.co/acatorcini/yolov9-soccer-ball
Weights license stated by the author: AGPL-3.0.

## Public download authentication

Automatic loading first uses v9b_best.pt next to ball_detector.py if present.
Otherwise it downloads the public checkpoint with token=False, ignoring saved
or environment credentials (including expired tokens). No login is required.
Two additional offline tests cover anonymous download and local-file reuse.
