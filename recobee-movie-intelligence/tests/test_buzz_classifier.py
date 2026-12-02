from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.models import buzz_classifier


def _training_data():
    return pd.DataFrame({
        "budget_tier": ["High", "Low", "Unknown"],
        "language": ["en", "fr", "hi"],
        "primary_genre": ["Action", "Drama", "Horror"],
        "release_month": [3, 5, 8],
        "is_holiday_release": [0, 0, 0],
        "genre_count": [1, 2, 1],
        "star_power": [0.2, 0.5, 0.3],
        "trailer_count": [1, 2, 1],
        "trailer_views": [100, 200, 300],
        "runtime": [100, 110, 120],
        "buzz_label": ["Low", "High", "Low"],
    })


def test_predict_reuses_training_encoders_without_label_or_optional_fields(monkeypatch):
    training = _training_data()
    encoder_map = buzz_classifier._fit_encoder_map(training)
    training_features, _ = buzz_classifier.prepare_data(training, encoder_map)
    expected_codes = training_features.iloc[1][
        ["budget_tier_encoded", "language_encoded", "primary_genre_encoded"]
    ].tolist()

    class FakeModel:
        def predict(self, features):
            self.features = features
            return np.array([1])

        def predict_proba(self, features):
            return np.array([[0.1, 0.9]])

    model = FakeModel()
    monkeypatch.setattr(
        buzz_classifier,
        "load_model",
        lambda: {"model": model, "encoder_map": encoder_map},
    )
    new_movie = training.drop(columns=["buzz_label", "runtime", "trailer_views"]).iloc[[1]]

    result = buzz_classifier.predict(new_movie)

    actual_codes = model.features.iloc[0][
        ["budget_tier_encoded", "language_encoded", "primary_genre_encoded"]
    ].tolist()
    assert actual_codes == expected_codes
    assert result.loc[result.index[0], "buzz_pred_label"] == "High"

    unknown_genre = new_movie.assign(primary_genre="Documentary")
    unknown_features, _ = buzz_classifier.prepare_data(unknown_genre, encoder_map)
    assert unknown_features.iloc[0]["primary_genre_encoded"] == 0


def test_predict_rejects_model_artifact_without_encoder_mappings(monkeypatch):
    monkeypatch.setattr(
        buzz_classifier,
        "load_model",
        lambda: {"model": object(), "encoder_map": {}},
    )

    with pytest.raises(ValueError, match="rerun pipeline.py"):
        buzz_classifier.predict(pd.DataFrame())
