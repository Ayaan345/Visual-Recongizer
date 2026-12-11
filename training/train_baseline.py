from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import unicodedata
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

from training.evaluation import evaluate_predictions, fingerprint_example_ids


TASKS = ("sentiment", "intent", "sarcasm")
TOKEN_PATTERN = re.compile(r"[^\W_]+(?:['’][^\W_]+)*|[^\w\s]", re.UNICODE)
HASH_PERSON = b"visrec-v1"
DEFAULT_HASH_BUCKETS = 1 << 18
FEATURE_NORMALIZATION_LEGACY = "legacy_lower_v1"
FEATURE_NORMALIZATION_UNICODE_URDU_BASE = "unicode_urdu_casefold_v1"
FEATURE_NORMALIZATION_UNICODE_URDU = "unicode_urdu_casefold_repeat_v1"
DEFAULT_FEATURE_NORMALIZATION = FEATURE_NORMALIZATION_UNICODE_URDU
SUPPORTED_FEATURE_NORMALIZATIONS = (
    FEATURE_NORMALIZATION_LEGACY,
    FEATURE_NORMALIZATION_UNICODE_URDU_BASE,
    FEATURE_NORMALIZATION_UNICODE_URDU,
)
REPEATED_CHARACTER_FEATURE_WEIGHT = 0.2
ARABIC_CHARACTER_TRANSLATION = str.maketrans({
    "أ": "ا",
    "إ": "ا",
    "آ": "ا",
    "ٱ": "ا",
    "ي": "ی",
    "ى": "ی",
    "ك": "ک",
})

MIN_TRAIN_EXAMPLES_PER_LABEL = 5
MIN_CALIBRATION_EXAMPLES = 20
MIN_CALIBRATION_CLASSES = 2


def _bucket(feature: str, hash_buckets: int) -> int:
    digest = hashlib.blake2b(
        feature.encode("utf-8"),
        digest_size=8,
        person=HASH_PERSON,
    ).digest()
    return int.from_bytes(digest, "big") % hash_buckets


def normalize_feature_text(
    text: str,
    normalization_profile: str = DEFAULT_FEATURE_NORMALIZATION,
) -> str:
    """Normalize Unicode and common Arabic/Urdu orthographic variants.

    The legacy profile exactly preserves the original lowercase/whitespace behavior.
    The current profile is deliberately orthographic, not a translation or sentiment
    lexicon: it leaves original words available to the raw n-gram features.
    """
    source = str(text or "")
    if normalization_profile == FEATURE_NORMALIZATION_LEGACY:
        return " ".join(source.lower().split())
    if normalization_profile not in {
        FEATURE_NORMALIZATION_UNICODE_URDU_BASE,
        FEATURE_NORMALIZATION_UNICODE_URDU,
    }:
        raise ValueError("Unsupported feature normalization profile.")

    normalized = unicodedata.normalize("NFKC", source).casefold()
    normalized = normalized.translate(ARABIC_CHARACTER_TRANSLATION)
    cleaned = []
    for character in normalized:
        if character == "\u0640":  # Arabic tatweel (kashida)
            continue
        if (
            unicodedata.category(character) == "Mn"
            and "ARABIC" in unicodedata.name(character, "")
        ):
            continue
        cleaned.append(character)
    return " ".join("".join(cleaned).split())


def _fold_repeated_characters(token: str) -> str:
    """Build a secondary spelling cue without replacing the original token."""
    return re.sub(r"([^\W_])\1+", r"\1", token, flags=re.UNICODE)


def extract_features(
    text: str,
    hash_buckets: int = DEFAULT_HASH_BUCKETS,
    normalization_profile: str = DEFAULT_FEATURE_NORMALIZATION,
) -> Counter[int]:
    """Create sparse word/character n-grams with optional spelling-robust cues.

    Only integer bucket IDs are retained by the model, not raw vocabulary tokens.
    """
    if hash_buckets < 1024:
        raise ValueError("hash_buckets must be at least 1024.")
    if normalization_profile not in SUPPORTED_FEATURE_NORMALIZATIONS:
        raise ValueError("Unsupported feature normalization profile.")

    normalized = normalize_feature_text(text, normalization_profile)
    tokens = TOKEN_PATTERN.findall(normalized)
    features: Counter[int] = Counter()

    for token in tokens:
        features[_bucket("w:" + token, hash_buckets)] += 1.0
        if (
            normalization_profile == FEATURE_NORMALIZATION_UNICODE_URDU
            and len(token) >= 3
        ):
            folded = _fold_repeated_characters(token)
            # A low-weight second view links transliteration variants such as
            # "acha", "achha" and "accha" without discarding their raw features.
            features[_bucket("r:" + folded, hash_buckets)] += REPEATED_CHARACTER_FEATURE_WEIGHT

    for left, right in zip(tokens, tokens[1:]):
        features[_bucket("b:" + left + "\u241f" + right, hash_buckets)] += 0.5

    # Character n-grams make spelling variants and Roman Urdu/Hinglish forms
    # less brittle, while a small weight prevents them dominating word features.
    for token in tokens:
        if len(token) < 3:
            continue
        padded = "^" + token + "$"
        for width in (3, 4, 5):
            for start in range(max(0, len(padded) - width + 1)):
                gram = padded[start:start + width]
                features[_bucket(f"c{width}:" + gram, hash_buckets)] += 0.15

    return features


def _gold_labels(record: dict[str, Any], bundle_model: str) -> dict[str, str]:
    if bundle_model == "laya":
        labels = record.get("expected")
    else:
        questions = record.get("questions")
        labels = {
            task: question.get("label")
            for task, question in questions.items()
            if isinstance(question, dict)
        } if isinstance(questions, dict) else None

    if not isinstance(labels, dict):
        raise ValueError("A training row is missing its human-reviewed labels.")

    output = {}
    for task in TASKS:
        value = labels.get(task)
        if not isinstance(value, str) or not value:
            raise ValueError(f"A training row has no valid {task} label.")
        output[task] = value
    return output


def _read_jsonl(content: str, name: str) -> list[dict[str, Any]]:
    rows = []
    for line_number, line in enumerate(content.splitlines(), start=1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{name}:{line_number}: invalid JSONL.") from exc
        if not isinstance(item, dict):
            raise ValueError(f"{name}:{line_number}: expected a JSON object.")
        rows.append(item)
    return rows


def _read_partition(
    archive: zipfile.ZipFile,
    partition: str,
) -> list[dict[str, Any]]:
    data_name = f"{partition}.jsonl"
    index_name = f"index_{partition}.jsonl"
    names = set(archive.namelist())
    if data_name not in names or index_name not in names:
        raise ValueError(f"Bundle is missing {data_name} or {index_name}.")

    records = _read_jsonl(archive.read(data_name).decode("utf-8"), data_name)
    identities = _read_jsonl(archive.read(index_name).decode("utf-8"), index_name)
    if len(records) != len(identities):
        raise ValueError(f"{data_name} and {index_name} have different row counts.")

    seen_ids = set()
    for row_number, (record, identity) in enumerate(zip(records, identities), start=1):
        if identity.get("row") != row_number:
            raise ValueError(f"{index_name}:{row_number}: row numbering is not sequential.")
        example_id = identity.get("example_id")
        if not isinstance(example_id, str) or not example_id.strip():
            raise ValueError(f"{index_name}:{row_number}: example_id is required.")
        if example_id in seen_ids:
            raise ValueError(f"{index_name}:{row_number}: duplicate example_id {example_id}.")
        seen_ids.add(example_id)

        state = record.get("state")
        if not isinstance(state, str) or not state.strip():
            raise ValueError(f"{data_name}:{row_number}: state is empty.")
        record["example_id"] = example_id
        record["post_group_id"] = identity.get("post_group_id")
    return records


def load_bundle(bundle_path: Path) -> dict[str, Any]:
    """Load and validate train/validation/held-out rows and stable index IDs."""
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Dataset bundle not found: {bundle_path}")

    with zipfile.ZipFile(bundle_path) as archive:
        names = set(archive.namelist())
        if "manifest.json" not in names or "questions.json" not in names:
            raise ValueError("Bundle must contain manifest.json and questions.json.")
        manifest_bytes = archive.read("manifest.json")
        questions_bytes = archive.read("questions.json")
        manifest = json.loads(manifest_bytes.decode("utf-8"))
        questions = json.loads(questions_bytes.decode("utf-8"))
        manifest_sha256 = hashlib.sha256(manifest_bytes).hexdigest()
        questions_sha256 = hashlib.sha256(questions_bytes).hexdigest()

        bundle_model = manifest.get("model")
        if bundle_model not in {"laya", "kev"}:
            raise ValueError("Bundle manifest model must be 'laya' or 'kev'.")
        if not isinstance(questions, dict):
            raise ValueError("questions.json must contain an object.")

        classes = {}
        for task in TASKS:
            question = questions.get(task)
            criteria = question.get("criteria") if isinstance(question, dict) else None
            if not isinstance(criteria, dict) or len(criteria) < 2:
                raise ValueError(f"questions.json has no valid {task} class definitions.")
            classes[task] = list(criteria)

        validation_partition = "validation" if bundle_model == "laya" else "calibration"
        held_out_partition = "test" if bundle_model == "laya" else "development"
        partition_archive_names = {
            "train": "train",
            "validation": validation_partition,
            "held_out": held_out_partition,
        }
        partitions = {
            logical_name: _read_partition(archive, archive_name)
            for logical_name, archive_name in partition_archive_names.items()
        }
        partition_fingerprints = {}
        for logical_name, archive_name in partition_archive_names.items():
            records_name = f"{archive_name}.jsonl"
            index_name = f"index_{archive_name}.jsonl"
            if records_name not in names or index_name not in names:
                raise ValueError(
                    f"Bundle is missing {records_name} or {index_name} for {logical_name}."
                )
            partition_fingerprints[logical_name] = {
                "records_file": records_name,
                "index_file": index_name,
                "records_sha256": hashlib.sha256(archive.read(records_name)).hexdigest(),
                "index_sha256": hashlib.sha256(archive.read(index_name)).hexdigest(),
            }

    global_ids = set()
    group_splits: dict[str, str] = {}
    for split_name, rows in partitions.items():
        for record in rows:
            example_id = record["example_id"]
            if example_id in global_ids:
                raise ValueError(f"Example ID {example_id} appears in multiple partitions.")
            global_ids.add(example_id)

            group_id = record.get("post_group_id")
            if isinstance(group_id, str) and group_id:
                previous = group_splits.setdefault(group_id, split_name)
                if previous != split_name:
                    raise ValueError(f"Post group {group_id} crosses dataset partitions.")

            labels = _gold_labels(record, bundle_model)
            for task, label in labels.items():
                if label not in classes[task]:
                    raise ValueError(f"Unknown {task} label {label!r} in {example_id}.")

    if not partitions["train"]:
        raise ValueError("The training partition is empty.")
    return {
        "bundle_model": bundle_model,
        "manifest": manifest,
        "classes": classes,
        "validation_partition": validation_partition,
        "held_out_partition": held_out_partition,
        "partitions": partitions,
        "dataset_fingerprints": {
            "manifest_sha256": manifest_sha256,
            "questions_sha256": questions_sha256,
            "partitions": partition_fingerprints,
        },
    }


def fit_task_from_features(
    examples: list[dict[str, Any]],
    feature_rows: list[Counter[int]],
    task: str,
    classes: list[str],
    bundle_model: str,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Fit one task head from precomputed sparse feature rows."""
    if alpha <= 0 or not math.isfinite(alpha):
        raise ValueError("alpha must be a finite positive number.")
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError(f"{task} must define at least two unique classes.")
    if not examples:
        raise ValueError("Cannot fit a classifier with no training examples.")
    if len(examples) != len(feature_rows):
        raise ValueError("Training examples and precomputed feature rows must have equal lengths.")

    class_documents = {label: 0 for label in classes}
    feature_counts = {label: Counter() for label in classes}
    feature_totals = {label: 0.0 for label in classes}
    vocabulary = set()

    for record, features in zip(examples, feature_rows):
        labels = _gold_labels(record, bundle_model)
        label = labels[task]
        if label not in class_documents:
            raise ValueError(f"Unknown {task} training label: {label!r}")

        class_documents[label] += 1
        feature_counts[label].update(features)
        feature_totals[label] += sum(features.values())
        vocabulary.update(features)

    if not vocabulary:
        raise ValueError(f"No usable text features were found for {task}.")

    return {
        "classes": list(classes),
        "alpha": alpha,
        "documents": len(examples),
        "class_documents": class_documents,
        "feature_totals": feature_totals,
        "vocabulary_size": len(vocabulary),
        "feature_counts": {
            label: {str(bucket): float(count) for bucket, count in counts.items()}
            for label, counts in feature_counts.items()
        },
    }


def fit_task(
    examples: list[dict[str, Any]],
    task: str,
    classes: list[str],
    bundle_model: str,
    hash_buckets: int = DEFAULT_HASH_BUCKETS,
    alpha: float = 1.0,
) -> dict[str, Any]:
    """Fit one task head, extracting features once for its supplied rows."""
    feature_rows = [
        extract_features(record["state"], hash_buckets)
        for record in examples
    ]
    return fit_task_from_features(
        examples,
        feature_rows,
        task,
        classes,
        bundle_model,
        alpha,
    )


def predict_task_features(
    model: dict[str, Any],
    features: Counter[int],
) -> dict[str, Any]:
    """Score one task head from a shared sparse feature vector."""
    classes = model["classes"]
    alpha = float(model["alpha"])
    document_count = int(model["documents"])
    vocabulary_size = max(1, int(model["vocabulary_size"]))
    class_documents = model["class_documents"]
    feature_totals = model["feature_totals"]
    feature_counts = model["feature_counts"]

    scores = {}
    for label in classes:
        prior = (
            float(class_documents[label]) + alpha
        ) / (document_count + alpha * len(classes))
        score = math.log(prior)
        denominator = float(feature_totals[label]) + alpha * vocabulary_size
        counts = feature_counts[label]
        for bucket, weight in features.items():
            likelihood = (float(counts.get(str(bucket), 0.0)) + alpha) / denominator
            score += weight * math.log(likelihood)
        scores[label] = score

    maximum = max(scores.values())
    exp_scores = {label: math.exp(score - maximum) for label, score in scores.items()}
    total = sum(exp_scores.values())
    probabilities = {
        label: exp_scores[label] / total
        for label in classes
    }
    temperature = float(model.get("temperature", 1.0))
    probabilities = temperature_scale_probabilities(probabilities, temperature)
    prediction = max(classes, key=lambda label: probabilities[label])
    return {
        "label": prediction,
        "probabilities": {
            label: round(probabilities[label], 8)
            for label in classes
        },
    }


def temperature_scale_probabilities(
    probabilities: dict[str, float],
    temperature: float,
) -> dict[str, float]:
    """Apply scalar temperature scaling to a complete probability distribution."""
    if not math.isfinite(temperature) or temperature <= 0:
        raise ValueError("temperature must be a finite positive number.")
    if not probabilities:
        raise ValueError("probabilities must not be empty.")

    log_scores = {}
    for label, raw_value in probabilities.items():
        value = float(raw_value)
        if not math.isfinite(value) or value < 0 or value > 1:
            raise ValueError(f"Invalid probability for {label!r}.")
        log_scores[label] = math.log(max(value, 1e-15)) / temperature

    maximum = max(log_scores.values())
    scaled = {
        label: math.exp(score - maximum)
        for label, score in log_scores.items()
    }
    total = sum(scaled.values())
    return {
        label: value / total
        for label, value in scaled.items()
    }


def _mean_negative_log_likelihood(
    probability_rows: list[dict[str, float]],
    gold_labels: list[str],
    temperature: float,
) -> float:
    losses = []
    for probabilities, gold in zip(probability_rows, gold_labels):
        scaled = temperature_scale_probabilities(probabilities, temperature)
        losses.append(-math.log(max(scaled[gold], 1e-15)))
    return sum(losses) / len(losses)


def fit_temperature(
    probability_rows: list[dict[str, float]],
    gold_labels: list[str],
    classes: list[str],
    minimum_examples: int = MIN_CALIBRATION_EXAMPLES,
) -> dict[str, Any]:
    """Fit one temperature using validation rows only; skip small or one-class folds."""
    if len(probability_rows) != len(gold_labels):
        raise ValueError("Probability rows and gold labels must have equal lengths.")
    if minimum_examples < 1:
        raise ValueError("minimum_examples must be positive.")
    if len(classes) < 2 or len(set(classes)) != len(classes):
        raise ValueError("Temperature scaling requires at least two unique classes.")

    normalized_rows = []
    for index, row in enumerate(probability_rows):
        if not isinstance(row, dict) or set(row) != set(classes):
            raise ValueError(f"Probability row {index} must contain every class exactly once.")
        values = {}
        for label in classes:
            if isinstance(row[label], bool):
                raise ValueError(f"Invalid probability for {label!r} in row {index}.")
            value = float(row[label])
            if not math.isfinite(value) or value < 0 or value > 1:
                raise ValueError(f"Invalid probability for {label!r} in row {index}.")
            values[label] = value
        total = sum(values.values())
        if total <= 0:
            raise ValueError(f"Probability row {index} sums to zero.")
        normalized_rows.append({
            label: value / total
            for label, value in values.items()
        })

    if any(label not in classes for label in gold_labels):
        raise ValueError("Gold labels contain a class outside the configured task schema.")

    class_support = Counter(gold_labels)
    result = {
        "method": "validation_temperature_scaling",
        "applied": False,
        "temperature": 1.0,
        "validation_examples": len(gold_labels),
        "validation_class_support": {
            label: class_support.get(label, 0)
            for label in classes
        },
        "nll_before": None,
        "nll_after": None,
        "reason": None,
    }

    if len(gold_labels) < minimum_examples:
        result["reason"] = (
            f"Requires at least {minimum_examples} validation examples; "
            f"found {len(gold_labels)}."
        )
        return result

    observed_classes = sum(count > 0 for count in class_support.values())
    if observed_classes < MIN_CALIBRATION_CLASSES:
        result["reason"] = (
            f"Requires at least {MIN_CALIBRATION_CLASSES} observed validation classes; "
            f"found {observed_classes}."
        )
        return result

    nll_before = _mean_negative_log_likelihood(
        normalized_rows,
        gold_labels,
        1.0,
    )

    # Golden-section search over log-temperature keeps the search positive and
    # deterministic while minimizing validation negative log-likelihood.
    lower = math.log(0.5)
    upper = math.log(5.0)
    ratio = (math.sqrt(5.0) - 1.0) / 2.0
    left = upper - ratio * (upper - lower)
    right = lower + ratio * (upper - lower)

    def objective(log_temperature: float) -> float:
        return _mean_negative_log_likelihood(
            normalized_rows,
            gold_labels,
            math.exp(log_temperature),
        )

    left_loss = objective(left)
    right_loss = objective(right)
    for _ in range(64):
        if left_loss <= right_loss:
            upper = right
            right = left
            right_loss = left_loss
            left = upper - ratio * (upper - lower)
            left_loss = objective(left)
        else:
            lower = left
            left = right
            left_loss = right_loss
            right = lower + ratio * (upper - lower)
            right_loss = objective(right)

    candidates = [
        (1.0, nll_before),
        (0.5, objective(math.log(0.5))),
        (5.0, objective(math.log(5.0))),
        (math.exp((lower + upper) / 2.0), objective((lower + upper) / 2.0)),
    ]
    best_temperature, best_nll = min(candidates, key=lambda item: item[1])
    result["nll_before"] = round(nll_before, 6)
    result["nll_after"] = round(best_nll, 6)

    if best_temperature == 1.0 or nll_before - best_nll < 1e-6:
        result["reason"] = "Temperature scaling did not improve validation NLL."
        return result

    result["applied"] = True
    result["temperature"] = round(best_temperature, 6)
    result["reason"] = "Fitted by minimizing validation negative log-likelihood."
    return result


def fit_validation_temperatures(
    task_models: dict[str, dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    classes_by_task: dict[str, list[str]],
    bundle_model: str,
    hash_buckets: int,
    validation_partition: str,
    minimum_examples: int = MIN_CALIBRATION_EXAMPLES,
    normalization_profile: str = DEFAULT_FEATURE_NORMALIZATION,
) -> dict[str, dict[str, Any]]:
    """Fit per-task temperature scaling from validation/calibration rows only."""
    features_by_row = [
        extract_features(row["state"], hash_buckets, normalization_profile)
        for row in validation_rows
    ]
    results = {}
    for task in TASKS:
        predictions = [
            predict_task_features(task_models[task], features)["probabilities"]
            for features in features_by_row
        ]
        labels = [
            _gold_labels(row, bundle_model)[task]
            for row in validation_rows
        ]
        calibration = fit_temperature(
            predictions,
            labels,
            classes_by_task[task],
            minimum_examples,
        )
        calibration["validation_partition"] = validation_partition
        calibration["validation_ids_sha256"] = hashlib.sha256(
            "\n".join(row["example_id"] for row in validation_rows).encode("utf-8")
        ).hexdigest()
        task_models[task]["temperature"] = calibration["temperature"]
        task_models[task]["calibration"] = calibration
        results[task] = calibration
    return results


def predict_task(
    model: dict[str, Any],
    text: str,
    hash_buckets: int = DEFAULT_HASH_BUCKETS,
    normalization_profile: str = DEFAULT_FEATURE_NORMALIZATION,
) -> dict[str, Any]:
    """Predict one task, extracting the supplied text's features once."""
    return predict_task_features(
        model,
        extract_features(text, hash_buckets, normalization_profile),
    )


def predict_example(
    example: dict[str, Any],
    task_models: dict[str, dict[str, Any]],
    hash_buckets: int,
    normalization_profile: str = DEFAULT_FEATURE_NORMALIZATION,
) -> dict[str, Any]:
    features = extract_features(example["state"], hash_buckets, normalization_profile)
    return {
        "example_id": example["example_id"],
        "predictions": {
            task: predict_task_features(task_models[task], features)
            for task in TASKS
        },
    }


def evaluate_feature_profiles(
    train_rows: list[dict[str, Any]],
    validation_rows: list[dict[str, Any]],
    classes_by_task: dict[str, list[str]],
    bundle_model: str,
    validation_partition: str,
    hash_buckets: int,
    alpha: float,
) -> dict[str, Any]:
    """Compare fixed feature profiles using train-only fitting and validation-only scoring."""
    if not train_rows:
        raise ValueError("Feature profile comparison requires a non-empty training partition.")
    if not validation_rows:
        raise ValueError("Feature profile comparison requires a non-empty validation partition.")

    profiles = {}
    for profile in SUPPORTED_FEATURE_NORMALIZATIONS:
        training_features = [
            extract_features(row["state"], hash_buckets, profile)
            for row in train_rows
        ]
        validation_features = [
            extract_features(row["state"], hash_buckets, profile)
            for row in validation_rows
        ]
        task_models = {
            task: fit_task_from_features(
                train_rows,
                training_features,
                task,
                classes_by_task[task],
                bundle_model,
                alpha,
            )
            for task in TASKS
        }

        predictions_by_id = {}
        for row, features in zip(validation_rows, validation_features):
            predictions_by_id[row["example_id"]] = {
                "example_id": row["example_id"],
                "predictions": {
                    task: predict_task_features(task_models[task], features)
                    for task in TASKS
                },
            }

        report = evaluate_predictions(
            validation_rows,
            predictions_by_id,
            bundle_model,
        )
        profiles[profile] = {
            "tasks": {
                task: {
                    "accuracy": report["tasks"][task]["accuracy"],
                    "macro_f1": report["tasks"][task]["macro_f1"],
                    "weighted_f1": report["tasks"][task]["weighted_f1"],
                    "per_class": report["tasks"][task]["per_class"],
                }
                for task in TASKS
            }
        }

    return {
        "schema": "visual-recognizer.feature-profile-ablation.v1",
        "training_partition": "train",
        "comparison_partition": validation_partition,
        "held_out_partition_used": False,
        "training_examples": len(train_rows),
        "validation_examples": len(validation_rows),
        "training_ids_sha256": fingerprint_example_ids(
            [row["example_id"] for row in train_rows]
        ),
        "validation_ids_sha256": fingerprint_example_ids(
            [row["example_id"] for row in validation_rows]
        ),
        "hash_buckets": hash_buckets,
        "alpha": alpha,
        "selection_policy": "reported_only; no automatic feature-profile selection",
        "temperature_scaling_applied": False,
        "profiles": profiles,
        "notes": [
            "Every profile is fitted on train only and compared on the same validation partition.",
            "The held-out test/development partition is not passed to this comparison.",
            "Use these results as validation diagnostics; do not treat them as final held-out performance.",
        ],
    }


def _write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    temporary.replace(path)


def _evaluate_partition(
    examples: list[dict[str, Any]],
    predictions: list[dict[str, Any]],
    bundle_model: str,
    partition_name: str,
    engine: str,
) -> dict[str, Any]:
    by_id = {item["example_id"]: item for item in predictions}
    report = evaluate_predictions(examples, by_id, bundle_model)
    ordered_ids = [example["example_id"] for example in examples]
    report["engine"] = engine
    report["classifier"] = "hashed_multinomial_naive_bayes"
    report["held_out_partition"] = partition_name
    report["held_out_ids_sha256"] = fingerprint_example_ids(ordered_ids)
    return report


def summarize_training_class_support(
    train_rows: list[dict[str, Any]],
    classes_by_task: dict[str, list[str]],
    bundle_model: str,
) -> tuple[dict[str, dict[str, int]], list[str]]:
    """Describe which human-reviewed classes were represented in train.jsonl."""
    support = {}
    warnings = []
    for task in TASKS:
        counts = Counter(_gold_labels(record, bundle_model)[task] for record in train_rows)
        support[task] = {
            label: counts.get(label, 0)
            for label in classes_by_task[task]
        }
        missing = [label for label, count in support[task].items() if count == 0]
        small = {
            label: count for label, count in support[task].items()
            if 0 < count < MIN_TRAIN_EXAMPLES_PER_LABEL
        }
        if missing:
            warnings.append(
                f"{task}: no training examples for " + ", ".join(missing) +
                "; the model cannot learn these classes from this partition."
            )
        if small:
            rendered = ", ".join(
                f"{label} ({count})" for label, count in small.items()
            )
            warnings.append(
                f"{task}: fewer than {MIN_TRAIN_EXAMPLES_PER_LABEL} training examples for "
                + rendered + "; class estimates may be unstable."
            )
    return support, warnings


def train_baseline(
    bundle_path: Path,
    output_dir: Path,
    hash_buckets: int = DEFAULT_HASH_BUCKETS,
    alpha: float = 1.0,
    feature_normalization: str = DEFAULT_FEATURE_NORMALIZATION,
    compare_feature_profiles: bool = False,
) -> dict[str, Any]:
    """Train on train.jsonl only and produce validation and held-out reports."""
    if feature_normalization not in SUPPORTED_FEATURE_NORMALIZATIONS:
        raise ValueError("Unsupported feature normalization profile.")
    if not isinstance(compare_feature_profiles, bool):
        raise ValueError("compare_feature_profiles must be a boolean.")
    bundle = load_bundle(bundle_path)
    bundle_model = bundle["bundle_model"]
    train_rows = bundle["partitions"]["train"]
    validation_rows = bundle["partitions"]["validation"]
    held_out_rows = bundle["partitions"]["held_out"]
    training_class_support, training_warnings = summarize_training_class_support(
        train_rows,
        bundle["classes"],
        bundle_model,
    )

    train_features = [
        extract_features(record["state"], hash_buckets, feature_normalization)
        for record in train_rows
    ]
    task_models = {
        task: fit_task_from_features(
            train_rows,
            train_features,
            task,
            bundle["classes"][task],
            bundle_model,
            alpha,
        )
        for task in TASKS
    }
    calibration_results = fit_validation_temperatures(
        task_models,
        validation_rows,
        bundle["classes"],
        bundle_model,
        hash_buckets,
        bundle["validation_partition"],
        normalization_profile=feature_normalization,
    )
    calibration_warnings = [
        f"{task}: validation calibration not applied — {result['reason']}"
        for task, result in calibration_results.items()
        if not result["applied"]
    ]

    engine = "hashed_multinomial_naive_bayes"
    model_payload = {
        "schema": "visual-recognizer.hashed-naive-bayes.v1",
        "engine": engine,
        "bundle_model": bundle_model,
        "dataset_fingerprints": bundle["dataset_fingerprints"],
        "training_partition": "train",
        "training_examples": len(train_rows),
        "max_state_chars": int(bundle["manifest"].get("max_state_chars", 1300)),
        "training_class_support": training_class_support,
        "training_warnings": training_warnings,
        "minimum_training_examples_per_label": MIN_TRAIN_EXAMPLES_PER_LABEL,
        "validation_calibration": calibration_results,
        "calibration_warnings": calibration_warnings,
        "hash_buckets": hash_buckets,
        "alpha": alpha,
        "feature_spec": {
            "word_unigrams": 1.0,
            "word_bigrams": 0.5,
            "character_ngrams": [3, 4, 5],
            "character_ngram_weight": 0.15,
            "normalization": feature_normalization,
            "repeated_character_fold_weight": (
                REPEATED_CHARACTER_FEATURE_WEIGHT
                if feature_normalization == FEATURE_NORMALIZATION_UNICODE_URDU
                else 0.0
            ),
            "hash": "blake2b-64",
        },
        "tasks": task_models,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    _write_json(output_dir / "baseline-model.json", model_payload)

    validation_predictions = [
        predict_example(row, task_models, hash_buckets, feature_normalization)
        for row in validation_rows
    ]
    held_out_predictions = [
        predict_example(row, task_models, hash_buckets, feature_normalization)
        for row in held_out_rows
    ]

    validation_file = f"{bundle['validation_partition']}-predictions.jsonl"
    held_out_file = f"{bundle['held_out_partition']}-predictions.jsonl"
    _write_jsonl(output_dir / validation_file, validation_predictions)
    _write_jsonl(output_dir / held_out_file, held_out_predictions)

    validation_report = _evaluate_partition(
        validation_rows,
        validation_predictions,
        bundle_model,
        bundle["validation_partition"],
        engine,
    )
    calibration_fitted_on_validation = any(
        result["applied"] for result in calibration_results.values()
    )
    validation_report["temperature_calibration_fitted_on_this_partition"] = (
        calibration_fitted_on_validation
    )
    validation_report["metrics_are_in_sample_for_temperature_fitting"] = (
        calibration_fitted_on_validation
    )
    held_out_report = _evaluate_partition(
        held_out_rows,
        held_out_predictions,
        bundle_model,
        bundle["held_out_partition"],
        engine,
    )
    held_out_report["temperature_calibration_fit_partition"] = (
        bundle["validation_partition"]
    )
    held_out_report["used_for_model_fitting_or_calibration"] = False
    held_out_fingerprints = bundle["dataset_fingerprints"]
    held_out_partition_fingerprints = held_out_fingerprints["partitions"]["held_out"]
    held_out_report["dataset_fingerprints"] = {
        "manifest_sha256": held_out_fingerprints["manifest_sha256"],
        "questions_sha256": held_out_fingerprints["questions_sha256"],
        "held_out_records_sha256": held_out_partition_fingerprints["records_sha256"],
        "held_out_index_sha256": held_out_partition_fingerprints["index_sha256"],
    }
    _write_json(output_dir / "validation-report.json", validation_report)
    _write_json(output_dir / "held-out-report.json", held_out_report)

    feature_ablation_file = None
    if compare_feature_profiles:
        feature_ablation_file = "feature-ablation.json"
        feature_ablation_report = evaluate_feature_profiles(
            train_rows,
            validation_rows,
            bundle["classes"],
            bundle_model,
            bundle["validation_partition"],
            hash_buckets,
            alpha,
        )
        _write_json(output_dir / feature_ablation_file, feature_ablation_report)

    summary = {
        "schema": "visual-recognizer.baseline-run.v1",
        "engine": engine,
        "bundle_model": bundle_model,
        "dataset_fingerprints": bundle["dataset_fingerprints"],
        "training_partition": "train",
        "training_examples": len(train_rows),
        "max_state_chars": int(bundle["manifest"].get("max_state_chars", 1300)),
        "training_class_support": training_class_support,
        "training_warnings": training_warnings,
        "minimum_training_examples_per_label": MIN_TRAIN_EXAMPLES_PER_LABEL,
        "validation_calibration": calibration_results,
        "calibration_warnings": calibration_warnings,
        "validation_partition": bundle["validation_partition"],
        "validation_examples": len(validation_rows),
        "validation_metrics_are_in_sample_for_temperature_fitting": (
            calibration_fitted_on_validation
        ),
        "held_out_partition": bundle["held_out_partition"],
        "held_out_examples": len(held_out_rows),
        "partition_usage": {
            "train": "Fit Naive Bayes class priors and hashed feature likelihoods.",
            "validation": (
                "Fit per-task temperature scaling when minimum sample requirements are met; "
                "validation metrics are in-sample for this calibration step."
            ),
            "held_out": (
                "Final evaluation only. Never used for Naive Bayes fitting or temperature calibration."
            ),
        },
        "hash_buckets": hash_buckets,
        "alpha": alpha,
        "feature_spec": model_payload["feature_spec"],
        "feature_ablation_enabled": compare_feature_profiles,
        "feature_ablation_held_out_used": False,
        "files": {
            "model": "baseline-model.json",
            "validation_predictions": validation_file,
            "held_out_predictions": held_out_file,
            "validation_report": "validation-report.json",
            "held_out_report": "held-out-report.json",
            "feature_ablation": feature_ablation_file,
        },
        "notes": [
            "Only train.jsonl was used to fit Naive Bayes class priors and feature likelihoods.",
            "Validation/calibration rows were used to fit temperatures when minimum sample requirements were met.",
            "Validation metrics are in-sample for temperature fitting when calibration was applied.",
            "Held-out test/development rows were never used for fitting or calibration.",
            "Hashed feature IDs are saved instead of raw vocabulary strings.",
            "This is a lightweight baseline, not a production-ready language model.",
        ],
    }
    _write_json(output_dir / "run.json", summary)
    return summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train a dependency-free hashed n-gram Naive Bayes baseline."
    )
    parser.add_argument("--bundle", type=Path, required=True, help="Laya or Kev dataset ZIP exported by Visual Recognizer.")
    parser.add_argument("--output", type=Path, default=Path("runs/hashed-baseline"))
    parser.add_argument("--hash-buckets", type=int, default=DEFAULT_HASH_BUCKETS)
    parser.add_argument("--alpha", type=float, default=1.0, help="Positive Laplace smoothing value.")
    parser.add_argument(
        "--feature-normalization",
        choices=SUPPORTED_FEATURE_NORMALIZATIONS,
        default=DEFAULT_FEATURE_NORMALIZATION,
        help="Versioned Unicode/Urdu normalization profile saved with the model.",
    )
    parser.add_argument(
        "--compare-feature-profiles",
        action="store_true",
        help="Fit every feature profile on train and compare metrics on validation only.",
    )
    args = parser.parse_args()
    if args.hash_buckets < 1024:
        parser.error("--hash-buckets must be at least 1024.")
    if args.alpha <= 0 or not math.isfinite(args.alpha):
        parser.error("--alpha must be a finite positive number.")
    if not args.bundle.is_file():
        parser.error(f"Bundle not found: {args.bundle}")
    return args


def main() -> None:
    args = parse_args()
    summary = train_baseline(
        args.bundle,
        args.output,
        args.hash_buckets,
        args.alpha,
        args.feature_normalization,
        args.compare_feature_profiles,
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"Baseline artifacts saved to {args.output}")


if __name__ == "__main__":
    main()
