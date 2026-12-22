import pandas as pd
from sklearn.dummy import DummyClassifier

from src.model_store import (
    load_training_artifacts,
    model_feature_mismatch,
    save_training_artifacts,
)


def _fitted_classifier():
    features = pd.DataFrame({"deal_signal": [0, 1, 0, 1]})
    return DummyClassifier(strategy="most_frequent").fit(features, [0, 1, 0, 1])


def test_saved_run_restores_models_and_metrics(tmp_path):
    classifier = _fitted_classifier()
    classifier_results = pd.DataFrame(
        [{"Model": "Baseline", "F1": 0.75, "ROC-AUC": float("nan")}]
    )
    regressor_results = pd.DataFrame([{"Model": "Baseline", "R²": 0.5}])
    training_data = pd.DataFrame(
        {"deal_signal": [0, 1, 0, 1], "deal_won": [0, 1, 0, 1]}
    )

    saved = save_training_artifacts(
        {"Baseline": classifier},
        {},
        classifier_results,
        regressor_results,
        4,
        training_data,
        ["deal_signal"],
        tmp_path,
    )
    restored = load_training_artifacts(tmp_path)

    assert restored["status"] == "saved"
    assert restored["models"]["classifier"]["Baseline"].predict(
        pd.DataFrame({"deal_signal": [1]})
    ).tolist() == [0]
    assert restored["metadata"]["trained_at"] == saved["trained_at"]
    pd.testing.assert_frame_equal(restored["training_data"], training_data)
    assert pd.DataFrame(restored["metadata"]["classifier_results"]).loc[0, "F1"] == 0.75
    assert pd.isna(
        pd.DataFrame(restored["metadata"]["classifier_results"]).loc[0, "ROC-AUC"]
    )


def test_legacy_model_is_detected_and_feature_mismatch_reported(tmp_path):
    import joblib

    model = _fitted_classifier()
    joblib.dump(model, tmp_path / "classifier_random_forest.joblib")

    restored = load_training_artifacts(tmp_path)
    missing, extra = model_feature_mismatch(
        restored["models"]["classifier"]["Random Forest"],
        ["different_feature"],
    )

    assert restored["status"] == "legacy"
    assert restored["metadata"]["legacy"] is True
    assert missing == ["deal_signal"]
    assert extra == ["different_feature"]


def test_invalid_metadata_is_reported_without_loading_models(tmp_path):
    (tmp_path / "training_metadata.json").write_text("[]", encoding="utf-8")

    restored = load_training_artifacts(tmp_path)

    assert restored["status"] == "invalid_metadata"
    assert restored["models"] == {"classifier": {}, "regressor": {}}
    assert restored["issues"]
