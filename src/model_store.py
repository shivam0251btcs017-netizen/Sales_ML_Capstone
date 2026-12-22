import json
import os
import pickle
import re
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd


def _filename(prefix, name):
    slug = re.sub(r"[^a-z0-9]+", "_", name.lower()).strip("_")
    return f"{prefix}_{slug}.joblib"


def save_training_artifacts(
    classifier_models,
    regressor_models,
    classifier_results,
    regressor_results,
    dataset_rows,
    training_data,
    feature_columns,
    model_dir,
):
    model_dir = Path(model_dir)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:8]
    run_dir = model_dir / "runs" / run_id
    run_dir.mkdir(parents=True, exist_ok=False)

    models = {}
    for family, fitted_models in (
        ("classifier", classifier_models),
        ("regressor", regressor_models),
    ):
        for name, model in fitted_models.items():
            filename = _filename(family, name)
            artifact_path = run_dir / filename
            joblib.dump(model, artifact_path)
            models[f"{family}:{name}"] = str(artifact_path.relative_to(model_dir))

    metadata = {
        "schema_version": 1,
        "trained_at": datetime.now(timezone.utc).isoformat(),
        "dataset_rows": int(dataset_rows),
        "feature_columns": list(feature_columns),
        "training_data_path": str(
            (run_dir / "training_data.csv").relative_to(model_dir)
        ),
        "classifier_results": json.loads(classifier_results.to_json(orient="records")),
        "regressor_results": json.loads(regressor_results.to_json(orient="records")),
        "models": models,
    }

    training_data.to_csv(run_dir / "training_data.csv", index=False)
    model_dir.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=model_dir,
            prefix="training_metadata_",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            json.dump(metadata, temporary_file, indent=2, allow_nan=False)
        os.replace(temporary_path, model_dir / "training_metadata.json")
    finally:
        if temporary_path is not None and temporary_path.exists():
            temporary_path.unlink()

    return metadata


def _load_metadata_models(model_dir, metadata):
    models = {"classifier": {}, "regressor": {}}
    issues = []
    for key, relative_path in metadata.get("models", {}).items():
        if not isinstance(key, str) or not isinstance(relative_path, str):
            issues.append(f"Ignored malformed model entry: {key}")
            continue
        try:
            family, name = key.split(":", 1)
        except ValueError:
            issues.append(f"Ignored malformed model entry: {key}")
            continue
        if family not in models:
            issues.append(f"Ignored unknown model family: {family}")
            continue

        relative_path = Path(relative_path)
        if relative_path.is_absolute() or ".." in relative_path.parts:
            issues.append(f"Ignored unsafe model path for {name}")
            continue

        try:
            models[family][name] = joblib.load(model_dir / relative_path)
        except (
            OSError, EOFError, ValueError, ImportError, AttributeError, TypeError,
            pickle.UnpicklingError,
        ) as error:
            issues.append(f"Could not load {name}: {error}")

    return models, issues


def load_training_artifacts(model_dir):
    model_dir = Path(model_dir)
    metadata_path = model_dir / "training_metadata.json"
    if metadata_path.exists():
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as error:
            return {
                "models": {"classifier": {}, "regressor": {}},
                "metadata": None,
                "training_data": None,
                "status": "invalid_metadata",
                "issues": [f"Could not read saved training metadata: {error}"],
            }
        if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
            return {
                "models": {"classifier": {}, "regressor": {}},
                "metadata": None,
                "training_data": None,
                "status": "invalid_metadata",
                "issues": ["Saved training metadata has an unsupported or invalid format."],
            }
        if not isinstance(metadata.get("models"), dict):
            return {
                "models": {"classifier": {}, "regressor": {}},
                "metadata": None,
                "training_data": None,
                "status": "invalid_metadata",
                "issues": ["Saved training metadata does not contain a valid model registry."],
            }
        if (
            not isinstance(metadata.get("trained_at"), str)
            or not isinstance(metadata.get("classifier_results", []), list)
            or not isinstance(metadata.get("regressor_results", []), list)
        ):
            return {
                "models": {"classifier": {}, "regressor": {}},
                "metadata": None,
                "status": "invalid_metadata",
                "issues": ["Saved training metadata is missing valid training results or timestamp."],
            }
        models, issues = _load_metadata_models(model_dir, metadata)
        training_data = None
        relative_data_path = metadata.get("training_data_path")
        if isinstance(relative_data_path, str):
            relative_data_path = Path(relative_data_path)
            if relative_data_path.is_absolute() or ".." in relative_data_path.parts:
                issues.append("Ignored unsafe path for the saved training dataset.")
            else:
                try:
                    training_data = pd.read_csv(model_dir / relative_data_path)
                except (OSError, ValueError, ImportError, UnicodeError) as error:
                    issues.append(f"Could not read the saved training dataset: {error}")
        return {
            "models": models,
            "metadata": metadata,
            "training_data": training_data,
            "status": "saved",
            "issues": issues,
        }

    models = {"classifier": {}, "regressor": {}}
    issues = []
    legacy_paths = list(model_dir.glob("classifier_*.joblib")) + list(
        model_dir.glob("regressor_*.joblib")
    )
    for path in legacy_paths:
        family, slug = path.stem.split("_", 1)
        name = slug.replace("_", " ").title()
        try:
            models[family][name] = joblib.load(path)
        except (
            OSError, EOFError, ValueError, ImportError, AttributeError, TypeError,
            pickle.UnpicklingError,
        ) as error:
            issues.append(f"Could not load legacy model {path.name}: {error}")

    latest_legacy_model = max(legacy_paths, key=lambda path: path.stat().st_mtime, default=None)
    metadata = None
    if latest_legacy_model is not None:
        metadata = {
            "trained_at": datetime.fromtimestamp(
                latest_legacy_model.stat().st_mtime, timezone.utc
            ).isoformat(),
            "legacy": True,
        }

    return {
        "models": models,
        "metadata": metadata,
        "training_data": None,
        "status": "legacy" if legacy_paths else "none",
        "issues": issues,
    }


def model_feature_mismatch(model, feature_columns):
    expected = getattr(model, "feature_names_in_", None)
    if expected is None:
        return [], []
    expected = set(expected)
    available = set(feature_columns)
    return sorted(expected - available), sorted(available - expected)
