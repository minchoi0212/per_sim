#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "dielectric_model_comparison.ipynb"


def markdown(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {
            "display_name": "polymer_ml",
            "language": "python",
            "name": "python3",
        },
        "language_info": {"name": "python", "version": "3.10"},
    }
    notebook["cells"] = [
        markdown(
            """
# Polymer dielectric model comparison

이 노트북은 동일한 고정 train/validation/test 분할에서 XGBoost, 일반 MLP,
Hybrid MLP-KAN을 비교하는 재현용 프런트엔드다. Test 정답은 모델 구조와
하이퍼파라미터가 확정된 뒤에만 별도 파일에서 읽는다.
"""
        ),
        markdown("## 1. Imports / configuration"),
        code(
            """
from pathlib import Path
import json, subprocess, sys
import pandas as pd

PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from polymer_dielectric_ml.config import ExperimentConfig
from polymer_dielectric_ml.data_utils import FeaturePreprocessor, load_fixed_splits

CONFIG = ExperimentConfig(random_state=42)
CONFIG
"""
        ),
        markdown("## 2. Load dataset"),
        code(
            """
splits = load_fixed_splits(PROJECT_ROOT)
print("Train:", splits.train.shape)
print("Validation:", splits.validation.shape)
print("Test features (target hidden):", splits.test_features.shape)
"""
        ),
        markdown("## 3. Dataset summary"),
        code(
            """
pd.DataFrame({
    "split": ["train", "validation", "test"],
    "rows": [len(splits.train), len(splits.validation), len(splits.test_features)],
    "polymer_groups": [
        splits.train.polymer_group_id.nunique(),
        splits.validation.polymer_group_id.nunique(),
        splits.test_features.polymer_group_id.nunique(),
    ],
    "target_available": [True, True, False],
})
"""
        ),
        markdown(
            """
## 4. Feature generation / loading

기존 노트북의 RDKit 9개 descriptor와 radius-2, 1024-bit Morgan fingerprint를
재사용한다. 이 프로젝트에서는 이미 계산된 `FP_0000`–`FP_1023`를 로드한다.
연속형 변수만 train에서 imputation/scaling을 fit하고 fingerprint 0/1은 scaling하지 않는다.
"""
        ),
        code(
            """
preprocessor = FeaturePreprocessor()
matrices = preprocessor.fit_transform_splits(splits)
print("Full input:", matrices.train_all.shape)
print("Fingerprint branch:", matrices.train_fp.shape)
print("Continuous branch:", matrices.train_continuous.shape)
print("Continuous names:", matrices.continuous_feature_names)
"""
        ),
        markdown("## 5. Fixed train-validation-test split audit"),
        code(
            """
summary = json.loads((PROJECT_ROOT / "data/splits/experimental_dielectric/split_summary.json").read_text())
assert summary["group_overlap_count"] == 0
assert "dielectric_constant" not in splits.test_features.columns
summary
"""
        ),
        markdown(
            """
## 6. XGBoost

입력은 연속형 descriptor 9개와 Morgan 1024-bit다. 기존 노트북의
`n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `subsample=0.8`,
`colsample_bytree=0.8`을 유지하고 validation early stopping을 추가했다.
"""
        ),
        markdown(
            """
## 7. MLP

전체 1033개 feature를 입력받는 `1033 → 128 → 32 → 1` PyTorch 회귀 모델이다.
ReLU, Dropout, AdamW, weight decay와 validation early stopping을 사용한다.
"""
        ),
        markdown(
            """
## 8. Hybrid MLP-KAN

Morgan fingerprint는 `1024 → 64 → 16` MLP encoder로 처리한다. 연속형 descriptor는
efficient-kan의 `9 → 8 → 3` branch(`grid_size=5`, `spline_order=3`)로 처리하고,
두 표현을 결합한 `19 → 1` linear head로 예측한다.
"""
        ),
        markdown(
            """
## 9. Training and evaluation

기본값은 기존 결과를 보호하기 위해 재학습하지 않는다. validation까지만 다시 학습하려면
`RUN_TRAINING=True`로 바꾼다. 최종 test 정답을 다시 읽으려면 연구 설계를 확정한 뒤
`EVALUATE_HOLDOUT=True`를 명시적으로 설정해야 한다.
"""
        ),
        code(
            """
RUN_TRAINING = False
EVALUATE_HOLDOUT = False

if RUN_TRAINING:
    command = [sys.executable, str(PROJECT_ROOT / "scripts/run_model_comparison.py")]
    if EVALUATE_HOLDOUT:
        command.append("--evaluate-holdout")
    subprocess.run(command, cwd=PROJECT_ROOT, check=True)
else:
    print("Using the frozen, precomputed comparison results.")
"""
        ),
        markdown("## 10. Performance comparison"),
        code(
            """
comparison = pd.read_csv(PROJECT_ROOT / "results/model_comparison.csv")
comparison
"""
        ),
        markdown("## 11. Actual vs predicted plots"),
        code(
            """
from IPython.display import Image, display
for filename in [
    "xgboost_actual_vs_pred.png",
    "mlp_actual_vs_pred.png",
    "hybrid_kan_actual_vs_pred.png",
]:
    display(Image(filename=str(PROJECT_ROOT / "results/figures" / filename), width=500))
"""
        ),
        markdown("## 12. Feature importance / KAN interpretation"),
        code(
            """
display(Image(filename=str(PROJECT_ROOT / "results/figures/xgboost_feature_importance.png"), width=700))
pd.read_csv(PROJECT_ROOT / "results/xgboost_feature_importance.csv").head(20)
"""
        ),
        markdown(
            """
efficient-kan은 pykan의 논문용 spline plotting API를 제공하지 않으므로 learned-function
그림을 임의로 합성하지 않았다. 이 제한은 README에 기록했다.
"""
        ),
        markdown("## 13. Training time / GPU memory"),
        code(
            """
metadata = json.loads((PROJECT_ROOT / "results/training_metadata.json").read_text())
pd.DataFrame(metadata).T[["device_name", "training_time_sec", "peak_vram_gb", "best_epoch", "num_parameters"]]
"""
        ),
        markdown("## 14. Final summary"),
        code(
            """
display(comparison[["model", "RMSE", "MAE", "R2", "training_time_sec", "best_epoch", "num_parameters"]])
print("All three models used the same fixed 389/83/84 group-disjoint split.")
"""
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, OUTPUT)
    print(f"[WROTE] {OUTPUT}")


if __name__ == "__main__":
    main()
