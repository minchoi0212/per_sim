# Extended polymer dielectric validation — seed 42

> Public-safe copy: aggregate results, figures, and code are included. Row-level
> predictions, failure samples, split manifests, trained checkpoints, and
> executed outputs are excluded. See `../../PUBLIC_RELEASE.md`.

이 폴더는 보관된 최초 3모델 holdout 실험을 변경하지 않고, 결과 신뢰성과
KAN 도입 효과를 검증하기 위해 수행한 확장 실험이다. 실행 진입점은
`../../scripts/run_extended_validation.py`, 결과 노트북은
`../../notebooks/dielectric_prediction_extended.ipynb`이다.

## 데이터와 feature

- Target: 실험 유전율 `dielectric_constant`만 사용
- 총 556행, 고유 `polymer_group_id` 554개
- RDKit descriptor 9개: MolWt, TPSA, LogP, NumHDonors,
  NumHAcceptors, NumRotatableBonds, RingCount, HeavyAtomCount, FractionCSP3
- Morgan fingerprint: radius 2, 1024-bit
- 기본 입력 차원: 1033
- Frequency/temperature 관측 행: 각각 0개; 값을 임의로 채우지 않음
- Seed: Python/NumPy/PyTorch/scikit-learn/XGBoost 모두 42

Continuous preprocessing은 각 실험의 training partition에만 fit한다. CV의
XGBoost/MLP/Hybrid는 outer-train 내부의 inner-train에만 imputer/scaler를 fit한다.
Morgan bit는 scaling하지 않는다. 이상치나 성능이 낮은 sample을 삭제하지 않았다.

## Table 1 — Fixed holdout performance

| Model | RMSE | MAE | R² |
|---|---:|---:|---:|
| Ridge | 0.7642 | 0.5483 | 0.4859 |
| Random Forest | **0.6136** | **0.4231** | **0.6686** |
| XGBoost | 0.6614 | 0.4801 | 0.6149 |
| MLP | 0.7624 | 0.5721 | 0.4883 |
| Hybrid MLP-KAN | 0.6750 | 0.4888 | 0.5990 |

기존 XGBoost/MLP/Hybrid 예측은 archive의 값 그대로 사용했다. Ridge와 Random
Forest만 같은 389행 train과 84행 test에서 추가했다. Random Forest가 최상이다.

## Table 2 — Five-fold Group CV

CV는 test answer key를 사용하지 않고 fixed train+validation 472행에서 수행했다.
모든 모델은 같은 outer GroupKFold를 사용했고, early stopping 모델은 outer-train
안에서 별도 group validation을 만들었다.

| Model | RMSE mean ± std | MAE mean ± std | R² mean ± std |
|---|---:|---:|---:|
| Ridge | 0.7814 ± 0.1675 | 0.5403 ± 0.0396 | 0.6314 ± 0.0836 |
| Random Forest | **0.6989 ± 0.2247** | **0.4363 ± 0.0608** | **0.7027 ± 0.1279** |
| XGBoost | 0.7314 ± 0.2001 | 0.4596 ± 0.0472 | 0.6784 ± 0.1040 |
| MLP | 0.8530 ± 0.1887 | 0.6142 ± 0.0594 | 0.5616 ± 0.1012 |
| Hybrid MLP-KAN | 0.8218 ± 0.1762 | 0.5655 ± 0.0630 | 0.5899 ± 0.1012 |

Hybrid RMSE는 MLP보다 5개 fold 중 4개에서 낮지만 paired t-test p=0.4778,
Wilcoxon p=0.4375다. Fold 5개와 겹치는 training set이라는 한계 때문에 참고용이다.

## Table 3 — KAN ablation

| Model | Parameters | RMSE | MAE | R² |
|---|---:|---:|---:|---:|
| MLP (1033→128→32→1) | 136,513 | 0.7624 | 0.5721 | 0.4883 |
| Parameter-matched MLP (1033→65→1) | 67,276 | 0.8399 | 0.6325 | 0.3790 |
| Hybrid MLP-KAN | 67,620 | **0.6750** | **0.4888** | **0.5990** |

Matched MLP와 Hybrid의 parameter 차이는 0.51%이고 Hybrid RMSE는 19.64% 낮다.
Hybrid는 기존 MLP보다 RMSE 11.47%, MAE 14.56% 개선되며 parameter는 50.47% 적다.

## Table 4 — Structure-similarity split

Bemis–Murcko scaffold는 repeat-unit PSMILES의 dummy atom과 비고리 구조에서
정보를 잃을 수 있어 사용하지 않았다. Morgan Tanimoto ≥0.70인 구조들을 연결
component로 묶었다. 469개 cluster가 생성됐고 train/validation/test는
397/81/78행이다. Cluster 중복은 0, train-test 최대 Tanimoto는 0.6944다.

| Model | Structure RMSE | Structure R² |
|---|---:|---:|
| Ridge | 0.7030 | 0.7302 |
| Random Forest | 0.6062 | 0.7994 |
| XGBoost | **0.5680** | **0.8239** |
| MLP | 0.7681 | 0.6780 |
| Hybrid MLP-KAN | 0.6541 | 0.7664 |

대부분의 모델이 기존 holdout보다 좋아졌지만 오류가 아니다. 두 test set의 표본과
target 분산이 다르므로 구조 split이 본질적으로 쉽다는 결론을 내릴 수 없다.
여러 구조-cluster seed에서 반복하는 것이 다음 단계다.

## Residual and high-dielectric analysis

고유전율 기준은 fixed test의 상위 25%인 4.5425 이상이다. 이 구간에서 Hybrid
MAE는 0.7738, 낮은 구간은 0.3938로 1.96배다. 다른 모든 모델도 높은 구간에서
MAE가 증가했다. 실패 sample은 `results/error_analysis.csv`에 모델별 상위 10개가
구조와 provenance를 포함해 저장돼 있다.

## Hybrid robustness

Robustness는 fixed test가 아닌 validation에서만 평가했다. Baseline RMSE 0.8172,
learning rate 5e-4는 0.8970, grid 3은 0.8694, grid 7은 0.8122,
KAN 9→5→3은 0.7600이다. 작은 KAN이 유망하지만 이 결과로 holdout을 다시
평가하지 않았으므로 test tuning은 발생하지 않았다.

## XGBoost interpretation

전체 gain importance 상위에는 Morgan bits와 `FractionCSP3`가 포함된다.
Descriptor 중 순위는 FractionCSP3, NumHDonors, NumHAcceptors, LogP 순이다.
SHAP은 설치되지 않은 무거운 optional dependency라 추가하지 않았다. 저장된
fingerprint에는 RDKit `bitInfo` atom environment가 없으므로 substructure 그림을
임의로 만들지 않았다.

## 파일 안내

### 핵심 결과

- `results/holdout_results.csv`: 5모델 고정 holdout 지표
- `results/cross_validation_results.csv`: 5모델×5fold 원시 지표
- `results/cross_validation_summary.csv`: CV mean±std
- `results/ablation_results.csv`: MLP/matched MLP/Hybrid 비교
- `results/structure_split_results.csv`: 구조 split 5모델 결과
- `results/hyperparameter_robustness.csv`: validation-only KAN 소규모 변화
- `results/statistical_comparison.csv`: paired t/Wilcoxon 참고 결과
- `results/error_analysis.csv`: 로컬 실행 시 생성되는 모델별 절대오차 상위 10개 sample
- `results/high_dielectric_error_summary.csv`: 상위 25% 유전율 구간 오차
- `results/data_leakage_audit.json`: 중복·split·전처리 누수 감사
- `results/automatic_interpretation.md`: 실제 숫자로 자동 생성한 핵심 해석
- `results/paper_tables/`: 논문 Table 1–5 CSV

### 예측과 분할

- `results/holdout_predictions.csv`: 로컬 실행 시 생성; 공개 저장소에서는 제외
- `results/cross_validation_predictions.csv`: 로컬 실행 시 생성; 공개 저장소에서는 제외
- `results/structure_split_predictions.csv`: 로컬 실행 시 생성; 공개 저장소에서는 제외
- `splits/cv_fold_manifest.csv`: 로컬 실행 시 생성; 공개 저장소에서는 제외
- `splits/structure_split_manifest.csv`: 로컬 실행 시 생성; 공개 저장소에서는 제외
- `splits/structure_split_summary.json`: threshold·cluster·최대 교차 유사도

### 그림과 모델

- `figures/actual_vs_predicted_*.png`: 5모델 actual-vs-predicted
- `figures/residual_*.png`, `absolute_error_*.png`, `residual_histogram_*.png`
- `figures/cv_performance.png`, `ablation_comparison.png`
- `figures/random_vs_structure_split.png`, `hyperparameter_robustness.png`
- `figures/xgboost_feature_importance.png`, `xgboost_descriptor_importance.png`
- `models/`: 로컬 실행 시 생성되며 공개 저장소에서는 제외

### 공개 재현 코드

- `../../notebooks/dielectric_prediction_extended.ipynb`: 출력이 제거된 공개 노트북
- `code/scripts/`: 확장 실행·노트북 생성·finalize 스크립트
- `code/src/polymer_dielectric_ml/`: 실행 당시 공통 모듈 복사본
- `code/requirements-ml.txt`: 실행 당시 의존성
- 로컬 전체 스냅샷의 `snapshot_metadata.json`과 `MANIFEST.sha256`은 공개에서
  제외된 행 단위 결과와 checkpoint를 참조하므로 커밋하지 않는다.

## 실행

프로젝트 루트에서:

```bash
pip install -r requirements-ml.txt
python scripts/run_extended_validation.py
python scripts/create_extended_notebook.py
pytest -q
```

CPU에서 전체 확장 실험은 현재 데이터 기준 약 24초였다. CUDA가 있으면 neural
model은 자동 사용하지만, 저장된 이번 결과는 CPU 실행이다.

## Data leakage and limitations

- 556행 중 동일 canonical structure는 2종/4행이지만 같은 fixed split에 묶였다.
- Fixed split의 exact structure 및 polymer-group 교차 중복은 모두 0이다.
- 중복이나 이상치를 성능 때문에 삭제한 행은 0개다.
- Frequency, temperature, 측정방법 메타데이터가 부족하다.
- CV는 472개 development 행만 사용해 holdout을 선택 과정에서 제외했다.
- Structure split은 target을 보지 않고 fingerprint로만 만들었지만 단일 partition이다.
- 데이터 규모가 작고 CV fold별 분산이 커 모델 우열을 확정적으로 일반화할 수 없다.
