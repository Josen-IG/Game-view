"""Preparacion del reentrenamiento (Paso 4, Game-view). NO entrena.

Este modulo solo planifica, valida disponibilidad y prepara la exclusion
del holdout. No usa GPU, no necesita imagenes ni ultralytics y es
testeable con datos sinteticos.

Hechos de referencia (RETRAINING_RUN_20261117.md, no inventados):
el experimento del 2026-11-17 trabajo con un ZIP de Drive de
580.967.795 bytes y 4.378 imagenes (3.502 train / 876 val); las
etiquetas del repo son 4.874 y faltan las 496 imagenes cirbonero_r2
(397 train / 99 val). Los 18 partidos estaban en AMBOS splits: la
validacion NO era un holdout independiente. El baseline medido a
conf 0,25 / IoU 0,5 / NMS 0,7 fue: balon precision 0,652, recall
0,70, mAP50 0,685, FP balon 138, recall balon diminuto 0,668
(193 cajas). Nada de eso se vuelve a medir aqui.
"""
from __future__ import annotations

import json
import math
import shutil
from pathlib import Path


# --- Constantes del plan -------------------------------------------------

#: Umbral documentado: un holdout con menos fotogramas no sostiene una
#: validacion. Se valida en `choose_holdout_match`.
MIN_HOLDOUT_FRAMES = 50

#: Holdout PROVISIONAL (una sola linea para cambiarlo). Propuesto:
#: Sevilla Atletico vs Betis Deportivo. NO es Cirbonero B vs Milagres
#: (equipo del usuario, ronda 2 de ejemplos dificiles del Paso 3 y
#: candidato al video VEO de prueba de 10 minutos: reservarlo lo
#: sacaria del entrenamiento y podria solaparse con ese video).
#: Es un derbi de filiales, partido completo, representativo del nivel
#: del dataset y sin vinculo con el equipo del usuario. Josenrique
#: debe confirmarlo; lo ideal seria un 19 partido no visto, no uno
#: de los 18. El `match_id` real (derivado de los stems con
#: `retrain_experiment.match_id`) se fija en Colab a partir del
#: manifiesto de `audit.json`, porque aqui no hay dataset.
DEFAULT_HOLDOUT_MATCH = "Sevilla Atlético vs Betis Deportivo"

#: Los 18 partidos del dataset (kit balon-paso1-kit.md).
DATASET_MATCHES = [
    "Cirbonero B vs Milagres",
    "Sevilla Atlético vs Betis Deportivo",
    "CF Talavera vs Zamora",
    "Antequera vs Real Madrid Castilla",
    "Real Madrid Castilla vs Real Avilés",
    "RSD Alcalá vs Fuenlabrada",
    "RSD Alcalá vs Real Madrid C",
    "CD Badajoz vs Tenerife B",
    "Recreativo vs Atlético Antoniano",
    "Betis C vs Conil",
    "Betis C vs Sevilla C",
    "Jove Español vs Villarreal C",
    "Galapagar vs Atlético de Madrid C",
    "Cornellà vs Mollerussa",
    "San José Obrero vs Atlético Tomelloso",
    "Hellín vs Atlético Tomelloso",
    "Casetas vs Ontiñena",
    "Pozuelo vs Torrejón",
]

#: Hiperparametros exactos del experimento 2026-11-17
#: (`retrain_experiment.run` / `validate` / `fixed_threshold_counts`).
HYPERPARAMETERS = {
    "imgsz": 960,
    "batch": 8,
    "epochs": 60,
    "patience": 12,
    "seed": 42,
    "optimizer": "AdamW",
    "lr0": 0.001,
    "lrf": 0.01,
    "weight_decay": 0.0005,
    "warmup_epochs": 3,
    "close_mosaic": 10,
    "mosaic": 0.5,
    "mixup": 0.0,
    "degrees": 2.0,
    "translate": 0.05,
    "scale": 0.3,
    "shear": 0.0,
    "perspective": 0.0,
    "hsv_h": 0.015,
    "hsv_s": 0.5,
    "hsv_v": 0.3,
    "flipud": 0.0,
    "fliplr": 0.5,
    "amp": True,
    "deterministic": True,
    "workers": 2,
    "val_conf": 0.001,
    "val_iou": 0.7,
    "fixed_conf": 0.25,
    "fixed_match_iou": 0.5,
    "fixed_nms_iou": 0.7,
    "cpu_benchmark_samples": 40,
    "cpu_benchmark_threads": 2,
}

#: Baseline medido el 2026-11-17 (876 imagenes, etiquetas automaticas,
#: NO ground truth humano). Referencia para los criterios, no resultado.
BASELINE_METRICS = {
    "ball_precision": 0.652393,
    "ball_recall": 0.700000,
    "ball_mAP50": 0.684972,
    "ball_mAP50_95": 0.426232,
    "player_precision": 0.859824,
    "player_recall": 0.921171,
    "player_mAP50": 0.958622,
    "player_mAP50_95": 0.745814,
    "ball_fp": 138,
    "player_fp": 1606,
    "tiny_ball_recall": 0.668394,
    "tiny_ball_boxes": 193,
    "cpu_median_ms": 146.38,
}

#: Criterios de aceptacion PROPUESTOS (no resultados medidos). Se
#: evaluan en el Paso 5 contra anotacion humana, no sobre
#: autoetiquetas.
ACCEPTANCE_CRITERIA = {
    "ball_precision": {
        "rule": "> baseline",
        "baseline": BASELINE_METRICS["ball_precision"],
        "note": "Claramente por encima de 0,652, no un empate estadistico.",
    },
    "ball_recall": {
        "rule": ">= 0.70",
        "baseline": BASELINE_METRICS["ball_recall"],
        "note": "No inferior al recall del baseline.",
    },
    "ball_fp": {
        "rule": "<= 96",
        "baseline": BASELINE_METRICS["ball_fp"],
        "note": "Falsos positivos del balon reducidos al menos un 30% "
                "(138 -> <= 96).",
    },
    "tiny_ball_recall": {
        "rule": "> 0.668394",
        "baseline": BASELINE_METRICS["tiny_ball_recall"],
        "note": "Mejor recall del balon diminuto (193 cajas en el baseline).",
    },
    "players_no_regression": {
        "rule": "precision >= 0.859824 y recall >= 0.921171",
        "baseline": {
            "precision": BASELINE_METRICS["player_precision"],
            "recall": BASELINE_METRICS["player_recall"],
        },
        "note": "Sin empeorar jugadores.",
    },
    "ball_mAP50_supporting": {
        "rule": "> 0.684972 (apoyo, no criterio de aceptacion)",
        "baseline": BASELINE_METRICS["ball_mAP50"],
        "note": "Referencia de apoyo; el mAP global sobre autoetiquetas "
                "NO decide el despliegue.",
    },
}

#: Datos necesarios para correr el experimento, con rutas esperadas.
REQUIRED_ARTIFACTS = [
    {
        "key": "drive_zip",
        "expected": "Drive / Git Hub / dataset_yolo_propio_images.zip",
        "note": "Tamano esperado 580.967.795 bytes (2026-11-17).",
    },
    {
        "key": "images_train",
        "expected": "images/train (descomprimido del ZIP)",
        "note": "3.502 imagenes en 2026-11-17; faltaban 397 cirbonero_r2.",
    },
    {
        "key": "images_val",
        "expected": "images/val (descomprimido del ZIP)",
        "note": "876 imagenes en 2026-11-17; faltaban 99 cirbonero_r2.",
    },
    {
        "key": "labels_train",
        "expected": "dataset/labels/train (del repo Game-view)",
        "note": "Etiquetas del repo; 4.874 en total entre train y val.",
    },
    {
        "key": "labels_val",
        "expected": "dataset/labels/val (del repo Game-view)",
        "note": "Etiquetas del repo.",
    },
    {
        "key": "modelo_propio",
        "expected": "modelo_propio.pt (repo Game-view)",
        "note": "Peso activo. NO se modifica ni se sobrescribe.",
    },
    {
        "key": "yolo11s",
        "expected": "yolo11s.pt (Ultralytics / repo)",
        "note": "Preentrenado, punto de partida del segundo candidato.",
    },
    {
        "key": "hard_labels",
        "expected": "hard_examples/ con etiquetas corregidas a mano (Paso 3)",
        "note": "Solo etiquetas humanas corregidas. Nunca autoetiquetas.",
    },
    {
        "key": "data_yaml",
        "expected": "dataset/data.yaml",
        "note": "Lo genera prepare(); sin el, audit_dataset da not ready.",
    },
    {
        "key": "holdout_confirmed",
        "expected": "Confirmacion de Josenrique del holdout",
        "note": "Provisional hasta que lo confirme; lo ideal seria un "
                "19 partido no visto.",
    },
]

IMAGE_EXTENSIONS = (".jpg", ".jpeg", ".png", ".webp")


# --- Plan ----------------------------------------------------------------

def build_retrain_plan(holdout_match=DEFAULT_HOLDOUT_MATCH,
                       holdout_match_id=None):
    """Plan de reentrenamiento (Paso 4). No entrena; solo describe.

    Devuelve un dict JSON-serializable con hiperparametros, modelos a
    comparar, holdout provisional, split por partido, oversampling,
    criterios de aceptacion y condicion de integracion.
    """
    return {
        "step": "Paso 4 — Preparación del reentrenamiento",
        "date": "2026-12-09",
        "scope": "Game-view, solo local. NO entrena aqui.",
        "trains_here": False,
        "hyperparameters": dict(HYPERPARAMETERS),
        "models": [
            {
                "name": "yolo11n_finetune",
                "weights": "modelo_propio.pt",
                "init": "fine-tune desde modelo_propio.pt",
            },
            {
                "name": "yolo11s_pretrained",
                "weights": "yolo11s.pt",
                "init": "preentrenado (Ultralytics)",
            },
        ],
        "holdout_match": holdout_match,
        "holdout_match_id": holdout_match_id,
        "holdout_status": "provisional — pendiente de confirmación de "
                          "Josenrique; lo ideal sería un 19º partido no "
                          "visto, no uno de los 18",
        "holdout_min_frames": MIN_HOLDOUT_FRAMES,
        "split_policy": (
            "Split por partido: el holdout completo queda fuera de train "
            "Y de val; nunca fotogramas adyacentes del mismo partido "
            "repartidos entre splits. En el experimento 2026-11-17 los 18 "
            "partidos estaban en AMBOS splits: esa validación NO era un "
            "holdout independiente."
        ),
        "oversampling": {
            "rule": "Duplicar x1 las imágenes con balón en train.",
            "reference_entries_20261117": 4887,
            "note": "En 2026-11-17 fueron 4.887 entradas de train tras "
                    "repetir 1 vez las imágenes con balón. El número "
                    "cambiará al excluir el holdout y al incorporar los "
                    "ejemplos difíciles corregidos del Paso 3.",
        },
        "acceptance_criteria": json.loads(json.dumps(ACCEPTANCE_CRITERIA)),
        "baseline_reference": dict(BASELINE_METRICS),
        "integration_condition": (
            "No desplegar por mAP global sobre autoetiquetas. Exigir "
            "evaluación contra anotación humana de partido no visto con "
            "model_evaluation.py (Paso 5, validación A/B baseline contra "
            "candidato). Los pesos resultantes son candidatos; "
            "modelo_propio.pt queda intacto."
        ),
        "required_data": json.loads(json.dumps(REQUIRED_ARTIFACTS)),
        "experiment_reference_20261117": {
            "drive_zip_bytes": 580967795,
            "images_available": 4378,
            "images_train": 3502,
            "images_val": 876,
            "repo_labels": 4874,
            "missing_cirbonero_r2": {"train": 397, "val": 99},
            "objects_available": {"players": 53054, "balls": 1764},
            "exact_duplicates": 0,
            "near_duplicate_pairs_dhash_le4": 101,
            "boxes_clipped": 186,
        },
    }


# --- Holdout -------------------------------------------------------------

def _normalise_counts(match_counts):
    """Acepta {partido: n} o {'train': {...}, 'val': {...}}.

    Devuelve (totales, partidos_en_train).
    """
    if not isinstance(match_counts, dict):
        raise ValueError("match_counts debe ser un dict")
    if "train" in match_counts or "val" in match_counts:
        train = match_counts.get("train") or {}
        val = match_counts.get("val") or {}
        if not isinstance(train, dict) or not isinstance(val, dict):
            raise ValueError("match_counts anidado requiere dicts en train/val")
        totals = {}
        for source in (train, val):
            for match, count in source.items():
                totals[match] = totals.get(match, 0) + count
        return totals, set(train)
    return dict(match_counts), set()


def choose_holdout_match(match_counts, exclude=None,
                         preferred=DEFAULT_HOLDOUT_MATCH):
    """Elige UN partido completo como holdout y devuelve su id.

    Criterio: partido completo fuera de train Y de val, nunca
    fotogramas adyacentes del mismo partido repartidos entre splits.
    Por defecto se propone `preferred` (el holdout provisional); si
    `preferred` es None, se elige el partido no excluido con mas
    fotogramas (desempate alfabetico).

    `match_counts` puede ser {partido: n} (totales) o
    {'train': {...}, 'val': {...}}. En la forma anidada, 'train'
    describe el train PREVISTO (tras la exclusion): si el elegido
    aparece ahi, falla. En el flujo de Colab el manifiesto de
    prepare() trae los 18 partidos en train, asi que alli se pasa el
    total plano y es `apply_holdout_exclusion` quien garantiza que el
    holdout acabe fuera de train y de val (verificado con re-audit).

    Falla con ValueError si el partido elegido no existe en el
    manifiesto, si tiene menos de MIN_HOLDOUT_FRAMES fotogramas, si
    esta en `exclude` o si aparece tambien en train.
    """
    totals, train_matches = _normalise_counts(match_counts)
    excluded = set(exclude or [])
    if preferred is None:
        candidates = [m for m in totals
                      if m not in excluded and m not in train_matches]
        if not candidates:
            raise ValueError(
                "No hay ningún partido disponible como holdout: "
                "todos están excluidos o en train.")
        preferred = sorted(candidates,
                           key=lambda m: (-totals[m], m))[0]
    if preferred in excluded:
        raise ValueError(f"Holdout {preferred!r} está en la lista de exclusión.")
    if preferred not in totals:
        raise ValueError(
            f"Holdout {preferred!r} no existe en el manifiesto. "
            f"Partidos disponibles: {sorted(totals)}")
    if preferred in train_matches:
        raise ValueError(
            f"Holdout {preferred!r} aparece también en train: un holdout "
            "debe ser un partido completo fuera de train y de val.")
    if totals[preferred] < MIN_HOLDOUT_FRAMES:
        raise ValueError(
            f"Holdout {preferred!r} tiene solo {totals[preferred]} "
            f"fotogramas (< {MIN_HOLDOUT_FRAMES}): muy pocos para validar.")
    return preferred


# --- Disponibilidad ------------------------------------------------------

def _is_present(value):
    """True si el artefacto existe: True, o ruta (str/Path) existente."""
    if value is True:
        return True
    if isinstance(value, (str, Path)):
        return Path(value).exists()
    return False


def check_missing_data(available):
    """Lista exacta de lo que falta para correr el experimento.

    `available` puede ser un dict de artefactos ({key: True | ruta |
    False}) o el resultado de `training_pipeline.audit_dataset`
    (con 'splits' e 'issues'), o ambos mezclados. Cada entrada
    devuelta lleva `item`, `expected`, `status` ('missing' si se
    comprobo que falta, 'not_checked' si el informe no dice nada de
    ese artefacto) y `note`. Lista vacia = todo presente.
    """
    if not isinstance(available, dict):
        raise ValueError("available debe ser un dict")
    present = {}
    if "splits" in available:
        splits = available.get("splits") or {}
        issues = available.get("issues") or []
        train = splits.get("train") or {}
        val = splits.get("val") or {}
        present["data_yaml"] = "data.yaml missing" not in issues
        present["images_train"] = train.get("images", 0) > 0
        present["images_val"] = val.get("images", 0) > 0
        present["labels_train"] = train.get("labels", 0) > 0
        present["labels_val"] = val.get("labels", 0) > 0
    for key in ("drive_zip", "images_train", "images_val", "labels_train",
                "labels_val", "modelo_propio", "yolo11s", "hard_labels",
                "data_yaml", "holdout_confirmed"):
        if key in available:
            present[key] = _is_present(available[key])
    missing = []
    for artifact in REQUIRED_ARTIFACTS:
        key = artifact["key"]
        if key not in present:
            missing.append({"item": key, "expected": artifact["expected"],
                            "status": "not_checked", "note": artifact["note"]})
        elif not present[key]:
            missing.append({"item": key, "expected": artifact["expected"],
                            "status": "missing", "note": artifact["note"]})
    return missing


def validate_retrain_plan(plan, available):
    """Valida el plan y la disponibilidad. No entrena nada.

    Devuelve {"plan_ok", "errors", "warnings", "missing", "ready"}.
    `ready` solo es True si el plan es valido y no falta nada.
    """
    errors, warnings = [], []
    if not isinstance(plan, dict):
        return {"plan_ok": False, "errors": ["plan no es un dict"],
                "warnings": [], "missing": [], "ready": False}
    hyper = plan.get("hyperparameters") or {}
    for key, expected in HYPERPARAMETERS.items():
        if hyper.get(key) != expected:
            errors.append(f"hiperparámetro {key}: {hyper.get(key)!r} "
                          f"!= esperado {expected!r}")
    models = plan.get("models") or []
    names = {m.get("name") for m in models if isinstance(m, dict)}
    if names != {"yolo11n_finetune", "yolo11s_pretrained"}:
        errors.append(f"modelos a comparar incompletos: {sorted(names)}")
    holdout = plan.get("holdout_match")
    if not holdout:
        errors.append("holdout_match vacío: falta el partido reservado")
    elif holdout not in DATASET_MATCHES and not plan.get("holdout_match_id"):
        warnings.append(
            f"holdout {holdout!r} no es uno de los 18 partidos conocidos "
            "y no trae holdout_match_id del manifiesto: verificar en Colab.")
    criteria = plan.get("acceptance_criteria") or {}
    for key in ("ball_precision", "ball_recall", "ball_fp",
                "tiny_ball_recall", "players_no_regression"):
        if key not in criteria:
            errors.append(f"falta el criterio de aceptación {key}")
    if plan.get("trains_here"):
        errors.append("el plan del Paso 4 no debe entrenar aquí")
    missing = check_missing_data(available)
    plan_ok = not errors
    return {"plan_ok": plan_ok, "errors": errors, "warnings": warnings,
            "missing": missing,
            "ready": plan_ok and not missing}


# --- Ejemplos dificiles del Paso 3 ---------------------------------------

def validate_yolo_label_text(text):
    """Valida texto de etiqueta YOLO (clases 0/1, 5 campos).

    Devuelve (ok, error_o_None, n_cajas, tiene_balon). No inventa
    cajas: solo comprueba formato.
    """
    boxes, has_ball = 0, False
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 5:
            return False, f"línea {number}: {len(parts)} campos (se esperan 5)", 0, False
        if parts[0] not in ("0", "1"):
            return False, f"línea {number}: clase {parts[0]!r} (solo 0/1)", 0, False
        try:
            coords = [float(v) for v in parts[1:]]
        except ValueError:
            return False, f"línea {number}: coordenadas no numéricas", 0, False
        if not all(math.isfinite(v) for v in coords):
            return False, f"línea {number}: coordenadas no finitas", 0, False
        x, y, w, h = coords
        if not (0 <= x <= 1 and 0 <= y <= 1 and 0 < w <= 1 and 0 < h <= 1):
            return False, f"línea {number}: caja fuera de rango", 0, False
        boxes += 1
        has_ball = has_ball or parts[0] == "0"
    return True, None, boxes, has_ball


def _manifest_entries(manifest):
    """Normaliza el manifiesto del Paso 3 a lista de entradas.

    Acepta una lista directa de {stem|frame, label_path} o un dict
    tipo review_manifest.json con 'corrected_labels' (lista con ese
    mismo formato). Un manifiesto del Paso 3 sin 'corrected_labels'
    no trae etiquetas humanas: devuelve lista vacia.
    """
    if isinstance(manifest, list):
        return manifest
    if isinstance(manifest, dict):
        corrected = manifest.get("corrected_labels")
        if isinstance(corrected, list):
            return corrected
        return []
    raise ValueError("manifest debe ser lista o dict (review_manifest.json)")


def incorporate_hard_examples(plan, manifest):
    """Decide que fotogramas del Paso 3 entrarian al dataset.

    Solo incorpora fotogramas con etiqueta HUMANA ya corregida
    (formato: {stem o frame, label_path}). Validaciones por entrada:
    la etiqueta existe y es YOLO valida (clases 0/1, 5 campos), el
    stem no duplica uno ya presente ni otro del mismo manifiesto y,
    si el plan trae `images_dir`, el fotograma existe. Si el
    manifiesto no trae etiquetas corregidas, devuelve 0 incorporados
    y lo dice. NUNCA autoetiqueta a partir del tracking.
    """
    existing = set((plan or {}).get("existing_stems") or [])
    images_dir = (plan or {}).get("images_dir")
    entries = _manifest_entries(manifest)
    incorporated, rejected, seen = [], [], set()
    for entry in entries:
        if not isinstance(entry, dict):
            rejected.append({"stem": None, "reason": "entrada no es un dict"})
            continue
        stem = entry.get("stem")
        frame = entry.get("frame")
        if not stem and frame:
            stem = Path(frame).stem
        label_path = entry.get("label_path")
        if not stem:
            rejected.append({"stem": None,
                             "reason": "sin stem ni frame"})
            continue
        if stem in seen:
            rejected.append({"stem": stem,
                             "reason": "duplicado en el manifiesto"})
            continue
        seen.add(stem)
        if stem in existing:
            rejected.append({"stem": stem,
                             "reason": "duplicado: stem ya presente en el dataset"})
            continue
        if not label_path:
            rejected.append({"stem": stem,
                             "reason": "sin etiqueta humana corregida"})
            continue
        label_file = Path(label_path)
        if not label_file.is_file():
            rejected.append({"stem": stem,
                             "reason": f"etiqueta no encontrada: {label_path}"})
            continue
        try:
            text = label_file.read_text(encoding="utf-8")
        except OSError as exc:
            rejected.append({"stem": stem, "reason": f"etiqueta ilegible: {exc}"})
            continue
        ok, error, boxes, has_ball = validate_yolo_label_text(text)
        if not ok:
            rejected.append({"stem": stem,
                             "reason": f"etiqueta inválida: {error}"})
            continue
        frame_path = None
        if frame:
            candidate = Path(frame)
            frame_path = candidate if candidate.is_absolute() else (
                Path(images_dir) / candidate if images_dir else candidate)
            if images_dir and not frame_path.is_file():
                rejected.append({"stem": stem,
                                 "reason": f"fotograma no encontrado: {frame_path}"})
                continue
        elif images_dir:
            found = [p for p in Path(images_dir).glob(f"{stem}.*")
                     if p.suffix.lower() in IMAGE_EXTENSIONS]
            if not found:
                rejected.append({"stem": stem,
                                 "reason": "fotograma no encontrado en images_dir"})
                continue
            frame_path = found[0]
        incorporated.append({"stem": stem, "label_path": str(label_file),
                             "frame": str(frame_path) if frame_path else None,
                             "boxes": boxes, "has_ball": has_ball})
    note = ("Sin etiquetas humanas corregidas: nada que incorporar. "
            "NUNCA se autoetiqueta a partir del tracking."
            if not incorporated and not entries else
            f"{len(incorporated)} fotograma(s) con etiqueta humana "
            f"corregida listos para incorporar; {len(rejected)} rechazado(s).")
    if not incorporated and not entries:
        note = ("El manifiesto no trae etiquetas humanas corregidas "
                "('corrected_labels' ausente): 0 incorporados. NUNCA se "
                "autoetiqueta a partir del tracking.")
    return {"incorporated": incorporated, "rejected": rejected,
            "incorporated_count": len(incorporated),
            "frame_existence_checked": bool(images_dir),
            "note": note}


# --- Exclusion del holdout del dataset auditado ---------------------------

def _match_id(stem):
    """Misma regla que retrain_experiment.match_id (ver test).

    f_*/f2_*/cirbonero_* -> cirbonero_milagres; resto, el stem sin
    el ultimo token separado por '_'.
    """
    if stem.startswith(("f_", "f2_", "cirbonero_")):
        return "cirbonero_milagres"
    return stem.rsplit("_", 1)[0]


def _has_ball_label(label_path):
    try:
        return any(line.split() and line.split()[0] == "0"
                   for line in Path(label_path).read_text(
                       encoding="utf-8").splitlines())
    except (OSError, ValueError):
        return False


def rebuild_oversampled_train_list(data_dir):
    """Regenera train_oversampled.txt: x2 si la etiqueta tiene balon.

    Lee labels/train/*.txt y escribe una linea por imagen de
    images/train (dos si tiene balon, clase 0). Devuelve el resumen.
    """
    data = Path(data_dir)
    labels_dir = data / "labels" / "train"
    images_dir = data / "images" / "train"
    entries, with_ball = [], 0
    for label_path in sorted(labels_dir.glob("*.txt")):
        stem = label_path.stem
        image = next((p for p in images_dir.glob(f"{stem}.*")
                      if p.suffix.lower() in IMAGE_EXTENSIONS), None)
        if image is None:
            continue
        ball = _has_ball_label(label_path)
        with_ball += int(ball)
        entries += [str(image.resolve())] * (2 if ball else 1)
    (data / "train_oversampled.txt").write_text(
        "\n".join(entries) + ("\n" if entries else ""), encoding="utf-8")
    return {"entries": len(entries), "with_ball": with_ball,
            "train_oversampled_txt": str(data / "train_oversampled.txt")}


def apply_holdout_exclusion(data_dir, holdout_match_id):
    """Saca el holdout completo del dataset auditado por prepare().

    `prepare()` (retrain_experiment.py) no acepta holdout: incluye los
    18 partidos en train y val. Esta funcion mueve (no borra) las
    imagenes y etiquetas del holdout a holdout_excluded/{split}/,
    regenera train_oversampled.txt y escribe holdout_exclusion.json.
    `audit.json` sigue describiendo el dataset previo a la exclusion;
    el registro autoritativo de la exclusion es holdout_exclusion.json.
    Falla con ValueError si ningun stem corresponde al holdout
    (id equivocado: mejor fallar que entrenar con el holdout dentro).
    """
    data = Path(data_dir)
    removed = {"train": [], "val": []}
    for split in ("train", "val"):
        images_dir = data / "images" / split
        labels_dir = data / "labels" / split
        for image in sorted(images_dir.glob("*")) if images_dir.is_dir() else []:
            if not image.is_file() or image.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            if _match_id(image.stem) != holdout_match_id:
                continue
            dest_images = data / "holdout_excluded" / split / "images"
            dest_labels = data / "holdout_excluded" / split / "labels"
            dest_images.mkdir(parents=True, exist_ok=True)
            dest_labels.mkdir(parents=True, exist_ok=True)
            shutil.move(str(image), str(dest_images / image.name))
            label = labels_dir / f"{image.stem}.txt"
            if label.is_file():
                shutil.move(str(label), str(dest_labels / label.name))
            removed[split].append(image.stem)
    total = len(removed["train"]) + len(removed["val"])
    if total == 0:
        raise ValueError(
            f"Holdout {holdout_match_id!r}: ningún stem del dataset "
            "auditado corresponde a ese match_id. Revisar el id en "
            "audit.json antes de entrenar.")
    oversampled = rebuild_oversampled_train_list(data)
    report = {
        "holdout_match_id": holdout_match_id,
        "removed": removed,
        "removed_total": total,
        "remaining_oversampled_train_entries": oversampled["entries"],
        "excluded_dir": str(data / "holdout_excluded"),
        "note": ("Partido completo fuera de train y de val; los "
                 "fotogramas quedan en holdout_excluded/ para el Paso 5 "
                 "(validación A/B con anotación humana). audit.json "
                 "describe el dataset previo a esta exclusión."),
    }
    (data / "holdout_exclusion.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report
