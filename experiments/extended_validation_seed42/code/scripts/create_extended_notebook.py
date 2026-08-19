#!/usr/bin/env python3
from __future__ import annotations

from pathlib import Path

import nbformat as nbf


ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "notebooks" / "dielectric_prediction_extended.ipynb"


def md(text: str):
    return nbf.v4.new_markdown_cell(text.strip())


def code(text: str):
    return nbf.v4.new_code_cell(text.strip())


def main() -> None:
    notebook = nbf.v4.new_notebook()
    notebook["metadata"] = {
        "kernelspec": {"display_name": "polymer_ml", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.10"},
    }
    notebook["cells"] = [
        md(
            """
# Extended validation of polymer dielectric models

이 노트북은 최초 3모델 holdout 결과를 보존하면서 Ridge, Random Forest,
5-fold Group CV, KAN ablation, 구조 유사도 split, residual 분석 및
validation-only robustness를 추가한 학사논문용 결과 노트북이다.
"""
        ),
        md("## 1. Imports, paths, and reproducibility"),
        code(
            """
from pathlib import Path
import json, subprocess, sys
import pandas as pd
from IPython.display import Image, Markdown, display

PROJECT_ROOT = Path.cwd()
if PROJECT_ROOT.name == "notebooks":
    PROJECT_ROOT = PROJECT_ROOT.parent
EXPERIMENT_ROOT = PROJECT_ROOT / "experiments/extended_validation_seed42"
RESULTS = EXPERIMENT_ROOT / "results"
FIGURES = EXPERIMENT_ROOT / "figures"
config = json.loads((RESULTS / "experiment_config.json").read_text())
config
"""
        ),
        md(
            """
## 2. Existing project analysis

- Target: experimental `dielectric_constant` only.
- Structure: normalized `canonical_structure`; no structure is invented or repaired here.
- Features: RDKit descriptor 9개와 radius-2 Morgan fingerprint 1024-bit.
- Continuous feature preprocessing is fit on training partitions only; binary bits are not scaled.
- Fixed holdout: group-disjoint 389/83/84, seed 42.
- XGBoost: 300 trees, depth 4, learning rate 0.05, subsample/column subsample 0.8.
- MLP: 1033→128→32→1. Hybrid: fingerprint 1024→64→16 plus KAN 9→8→3.
- MLP/Hybrid use AdamW, MSE loss, weight decay, dropout and validation early stopping.
"""
        ),
        md("## 3. Data leakage and measurement-condition audit"),
        code(
            """
audit = json.loads((RESULTS / "data_leakage_audit.json").read_text())
pd.Series(audit, name="value")
"""
        ),
        md(
            """
정확히 같은 canonical structure가 2종, 총 4행에 존재하지만 삭제하지 않았다.
측정조건이 다른 반복값이라는 증거가 없으므로 보고만 하며, 같은 구조는 고정 split에서
항상 같은 `polymer_group_id`로 묶여 있다. Frequency와 temperature 관측값은 0개다.
"""
        ),
        md("## 4. Table 1 — Fixed holdout performance"),
        code("holdout = pd.read_csv(RESULTS / 'holdout_results.csv'); holdout"),
        code("display(Image(filename=str(FIGURES / 'model_performance_comparison.png'), width=750))"),
        md(
            """
기존 XGBoost/MLP/Hybrid 예측은 보관 스냅샷에서 그대로 불러왔다. Ridge와 Random
Forest만 같은 고정 train/test에서 추가 학습했다. 따라서 기존 결과를 새 실행으로
조정하지 않았다.
"""
        ),
        md("## 5. Five-fold Group Cross-validation"),
        code(
            """
cv_summary = pd.read_csv(RESULTS / "cross_validation_summary.csv")
cv_raw = pd.read_csv(RESULTS / "cross_validation_results.csv")
display(cv_summary[["model", "RMSE_mean_std", "MAE_mean_std", "R2_mean_std", "mean_training_time_sec"]])
display(Image(filename=str(FIGURES / "cv_performance.png"), width=750))
"""
        ),
        md(
            """
CV는 별도 holdout 정답을 재사용하지 않고 fixed train+validation 472행에서 수행했다.
모든 모델은 동일한 outer GroupKFold를 사용한다. XGBoost/MLP/Hybrid의 early stopping
validation은 각 outer-train 내부에서 다시 group split했으며 outer-test는 선택에 쓰지 않았다.
"""
        ),
        md("## 6. Exploratory paired fold comparison"),
        code("pd.read_csv(RESULTS / 'statistical_comparison.csv')"),
        md(
            """
fold가 5개뿐이고 서로 겹치는 training set에서 나온 점수이므로 p-value는 참고용이다.
독립 표본 검정처럼 과도하게 해석하지 않는다.
"""
        ),
        md("## 7. Residual and high-dielectric error analysis"),
        code(
            """
display(pd.read_csv(RESULTS / "high_dielectric_error_summary.csv"))
display(pd.read_csv(RESULTS / "error_analysis.csv").query("error_rank <= 3"))
for filename in ["residual_hybrid_mlp_kan.png", "absolute_error_hybrid_mlp_kan.png", "residual_histogram_hybrid_mlp_kan.png"]:
    display(Image(filename=str(FIGURES / filename), width=650))
"""
        ),
        md("## 8. Table 3 — KAN ablation"),
        code(
            """
ablation = pd.read_csv(RESULTS / "ablation_results.csv")
display(ablation[["model", "num_parameters", "RMSE", "MAE", "R2", "training_time_sec", "best_epoch"]])
display(Image(filename=str(FIGURES / "ablation_comparison.png"), width=700))
"""
        ),
        md(
            """
Parameter-matched MLP는 `1033→65→1`(67,276 parameters)로 Hybrid의 67,620개와
0.51% 차이다. 따라서 이 비교는 단순 parameter 수 차이와 KAN branch 효과를 구분한다.
"""
        ),
        md("## 9. Table 4 — Structure-similarity split"),
        code(
            """
structure_summary = json.loads((EXPERIMENT_ROOT / "splits/structure_split_summary.json").read_text())
display(pd.read_csv(RESULTS / "random_vs_structure_split.csv"))
display(pd.Series(structure_summary, name="value"))
display(Image(filename=str(FIGURES / "random_vs_structure_split.png"), width=750))
"""
        ),
        md(
            """
Polymer repeat-unit PSMILES와 비고리 구조에는 일반 Bemis–Murcko scaffold가 비어 있거나
정보를 잃을 수 있어 적용하지 않았다. 대신 Morgan Tanimoto ≥0.70인 구조들을 연결요소로
묶고 cluster 단위로 split했다. Train-test 최대 Tanimoto는 0.6944다.

구조 split의 점수가 반드시 낮아지지는 않았다. 이 test set은 기존 fixed holdout과 표본 및
target 분산이 다르므로, 개선을 ‘구조 일반화가 더 쉽다’는 증거로 해석하면 안 된다.
"""
        ),
        md("## 10. Hybrid hyperparameter robustness — validation only"),
        code(
            """
robustness = pd.read_csv(RESULTS / "hyperparameter_robustness.csv")
display(robustness)
display(Image(filename=str(FIGURES / "hyperparameter_robustness.png"), width=750))
"""
        ),
        md(
            """
Robustness는 fixed test를 전혀 보지 않고 validation에서만 비교했다. 더 작은 KAN branch가
낮은 validation RMSE를 보였지만, 이 결과를 이용해 holdout을 다시 평가하지 않았다.
"""
        ),
        md("## 11. XGBoost feature importance"),
        code(
            """
display(pd.read_csv(RESULTS / "xgboost_descriptor_importance.csv"))
display(Image(filename=str(FIGURES / "xgboost_descriptor_importance.png"), width=700))
display(Image(filename=str(FIGURES / "xgboost_feature_importance.png"), width=700))
"""
        ),
        md(
            """
SHAP은 검증 환경에 설치되지 않아 무거운 선택 의존성을 추가하지 않았다. Fingerprint
bitInfo가 저장되지 않았기 때문에 bit-to-substructure 그림도 임의로 만들지 않았다.
"""
        ),
        md("## 12. Table 5 — Computational cost and automatic interpretation"),
        code(
            """
display(pd.read_csv(RESULTS / "paper_tables/table_5_computational_cost.csv"))
display(Markdown((RESULTS / "automatic_interpretation.md").read_text()))
"""
        ),
        md("## 13. Optional full rerun"),
        code(
            """
RUN_EXPERIMENTS = False
if RUN_EXPERIMENTS:
    subprocess.run([sys.executable, str(PROJECT_ROOT / "scripts/run_extended_validation.py")], cwd=PROJECT_ROOT, check=True)
else:
    print("Displaying frozen extended results; no model was retrained.")
"""
        ),
        md(
            """
## 14. Conclusions and limits

- Random Forest가 holdout 및 5-fold CV 평균에서 가장 낮은 RMSE를 보였다.
- Hybrid는 기존 MLP보다 holdout과 CV 평균에서 개선됐지만 5-fold paired 차이는 유의하지 않았다.
- Parameter-matched MLP보다 Hybrid가 우수해 parameter 수만으로 결과를 설명하기 어렵다.
- 고유전율 상위 25%에서 모든 모델의 MAE가 증가했다.
- 구조 split은 유사 cluster 누수를 막았지만 단일 cluster partition이므로 반복 구조 split이 필요하다.
- 554개 고유 그룹과 결측 측정조건은 결론의 주요 한계다.
"""
        ),
    ]
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    nbf.write(notebook, OUTPUT)
    print(f"[WROTE] {OUTPUT}")


if __name__ == "__main__":
    main()
