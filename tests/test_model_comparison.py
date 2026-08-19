from pathlib import Path
import sys

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from polymer_dielectric_ml.data_utils import (
    FINGERPRINT_COLUMNS,
    FeaturePreprocessor,
    load_fixed_splits,
)


def test_fixed_splits_and_preprocessing_are_leakage_safe():
    splits = load_fixed_splits(ROOT)
    assert (len(splits.train), len(splits.validation), len(splits.test_features)) == (389, 83, 84)
    assert "dielectric_constant" not in splits.test_features
    preprocessor = FeaturePreprocessor()
    matrices = preprocessor.fit_transform_splits(splits)
    assert matrices.train_all.shape == (389, 1033)
    assert matrices.validation_all.shape == (83, 1033)
    assert matrices.test_all.shape == (84, 1033)
    assert len(FINGERPRINT_COLUMNS) == 1024
    assert np.isfinite(matrices.train_all).all()
    assert np.isfinite(matrices.validation_all).all()
    assert np.isfinite(matrices.test_all).all()


def test_models_produce_one_prediction_per_row():
    import torch
    from polymer_dielectric_ml.models import HybridMLPKAN, MLPRegressor

    mlp = MLPRegressor(1033)
    hybrid = HybridMLPKAN(1024, 9)
    with torch.no_grad():
        assert mlp(torch.zeros(4, 1033)).shape == (4,)
        assert hybrid(torch.zeros(4, 1024), torch.zeros(4, 9)).shape == (4,)
