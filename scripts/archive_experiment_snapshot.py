#!/usr/bin/env python3
"""Create a self-documented, checksum-protected experiment snapshot."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]

FILES_TO_COPY = {
    "results/model_comparison.csv": "results/model_comparison.csv",
    "results/test_predictions.csv": "results/test_predictions.csv",
    "results/training_metadata.json": "results/training_metadata.json",
    "results/experiment_config.json": "results/experiment_config.json",
    "results/xgboost_feature_importance.csv": "results/xgboost_feature_importance.csv",
    "results/figures/rmse_comparison.png": "figures/rmse_comparison.png",
    "results/figures/r2_comparison.png": "figures/r2_comparison.png",
    "results/figures/xgboost_actual_vs_pred.png": "figures/xgboost_actual_vs_pred.png",
    "results/figures/mlp_actual_vs_pred.png": "figures/mlp_actual_vs_pred.png",
    "results/figures/hybrid_kan_actual_vs_pred.png": "figures/hybrid_kan_actual_vs_pred.png",
    "results/figures/mlp_training_curve.png": "figures/mlp_training_curve.png",
    "results/figures/hybrid_kan_training_curve.png": "figures/hybrid_kan_training_curve.png",
    "results/figures/xgboost_feature_importance.png": "figures/xgboost_feature_importance.png",
    "models/feature_preprocessor.joblib": "models/feature_preprocessor.joblib",
    "models/xgboost_model.json": "models/xgboost_model.json",
    "models/mlp_best.pt": "models/mlp_best.pt",
    "models/hybrid_kan_best.pt": "models/hybrid_kan_best.pt",
    "notebooks/dielectric_model_comparison.ipynb": "notebooks/dielectric_model_comparison.ipynb",
    "notebooks/original_reference.ipynb": "notebooks/original_reference.ipynb",
    "data/splits/experimental_dielectric/split_manifest.csv": "split_reference/split_manifest.csv",
    "data/splits/experimental_dielectric/split_summary.json": "split_reference/split_summary.json",
    "scripts/run_model_comparison.py": "code/scripts/run_model_comparison.py",
    "scripts/create_model_comparison_notebook.py": "code/scripts/create_model_comparison_notebook.py",
    "requirements-ml.txt": "code/requirements-ml.txt",
    "README.md": "PROJECT_README_SNAPSHOT.md",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def copy_model_source(snapshot_root: Path) -> None:
    source_root = ROOT / "src" / "polymer_dielectric_ml"
    destination_root = snapshot_root / "code" / "src" / "polymer_dielectric_ml"
    for source in sorted(source_root.glob("*.py")):
        destination = destination_root / source.name
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)


def build_readme(snapshot_name: str, comparison: pd.DataFrame) -> str:
    result_rows = []
    for row in comparison.itertuples(index=False):
        parameters = "N/A" if pd.isna(row.num_parameters) else f"{int(row.num_parameters):,}"
        result_rows.append(
            f"| {row.model} | {row.RMSE:.4f} | {row.MAE:.4f} | {row.R2:.4f} | "
            f"{row.training_time_sec:.3f} | {int(row.best_epoch)} | {parameters} |"
        )
    table = "\n".join(result_rows)
    return f"""# Archived experiment: {snapshot_name}

이 폴더는 후속 실험이 기존 결과를 덮어쓰지 않도록 보존한 **3모델 고정
holdout 실험 스냅샷**이다. 모든 복사본은 스냅샷 생성 시점의 상태이며,
`MANIFEST.sha256`으로 변경 여부를 확인할 수 있다.

## 실험 범위

- 모델: XGBoost, MLP, Hybrid MLP-KAN
- 고정 분할: train 389 / validation 83 / test 84
- 분할 seed: 42
- 고분자 그룹 간 split 중복: 0
- feature: RDKit descriptor 9개 + radius-2 Morgan fingerprint 1024-bit
- test 정답 원본은 이 폴더에 중복 복사하지 않았다.
- `results/test_predictions.csv`에는 당시 최종 평가의 실제값이 포함되므로,
  이후 모델 선택이나 하이퍼파라미터 조정에 사용하면 안 된다.

## 당시 결과

| Model | RMSE | MAE | R² | CPU training time (s) | Best epoch | Parameters |
|---|---:|---:|---:|---:|---:|---:|
{table}

## 파일 찾기

### `results/`

| 파일 | 의미 |
|---|---|
| `model_comparison.csv` | 세 모델의 최종 holdout RMSE, MAE, R², 학습시간, epoch, 파라미터 수 |
| `test_predictions.csv` | 84개 test 샘플의 ID, 구조, 실제 유전율과 세 모델 예측값 |
| `training_metadata.json` | 실행 장치, 학습시간, best validation loss/epoch, 파라미터 수 |
| `experiment_config.json` | seed, architecture, feature 정의, 패키지 버전, 고정 split SHA-256 |
| `xgboost_feature_importance.csv` | 전체 1033개 feature의 XGBoost gain importance 순위 |

### `figures/`

| 파일 | 의미 |
|---|---|
| `rmse_comparison.png` | 세 모델 RMSE 막대그래프 |
| `r2_comparison.png` | 세 모델 R² 막대그래프 |
| `*_actual_vs_pred.png` | 모델별 실제값 대 예측값과 y=x 기준선 |
| `*_training_curve.png` | MLP와 Hybrid MLP-KAN의 train/validation loss 변화 |
| `xgboost_feature_importance.png` | XGBoost 상위 20개 feature 중요도 |

### `models/`

| 파일 | 의미 |
|---|---|
| `feature_preprocessor.joblib` | train에서만 fit된 연속형 feature imputer/scaler |
| `xgboost_model.json` | validation early stopping으로 선택된 XGBoost 모델 |
| `mlp_best.pt` | MLP best-validation PyTorch checkpoint |
| `hybrid_kan_best.pt` | Hybrid MLP-KAN best-validation PyTorch checkpoint |

### `notebooks/`

| 파일 | 의미 |
|---|---|
| `dielectric_model_comparison.ipynb` | 실행 결과가 포함된 최종 3모델 비교 노트북 |
| `original_reference.ipynb` | feature와 baseline 구현을 가져온 최초 참고 노트북 |

### `split_reference/`

| 파일 | 의미 |
|---|---|
| `split_manifest.csv` | 각 `record_id`가 train/validation/test 중 어디에 속했는지 기록 |
| `split_summary.json` | 행·그룹 수, seed와 group-overlap 검사 결과 |

분할용 Parquet와 별도 test 정답지는 프로젝트의 원래 `data/` 위치에 계속
보관된다. 이 폴더에는 분할 구성 확인에 필요한 manifest와 summary만 복사했다.

### `code/`

| 경로 | 의미 |
|---|---|
| `scripts/run_model_comparison.py` | 당시 학습·평가 실행 진입점 |
| `scripts/create_model_comparison_notebook.py` | 최종 노트북 생성 스크립트 |
| `src/polymer_dielectric_ml/` | 데이터, 모델, 학습, 평가 모듈의 당시 소스 |
| `requirements-ml.txt` | 당시 재현용 Python 의존성 및 KAN 커밋 |

`PROJECT_README_SNAPSHOT.md`는 데이터 출처와 전체 프로젝트 설명을 포함한
당시 최상위 README 복사본이다. `snapshot_metadata.json`은 스냅샷 생성 시각과
포함·제외 범위를 기계 판독 가능한 형식으로 기록한다.

## 무결성 확인

이 폴더에서 다음 명령을 실행한다.

```bash
shasum -a 256 -c MANIFEST.sha256
```

모든 항목이 `OK`이면 보관 후 파일 내용이 바뀌지 않은 것이다.

## 해석 시 주의사항

- 단일 고정 holdout 결과이므로 일반화 성능의 분산을 보여주지 않는다.
- 전체 고유 고분자 그룹은 554개로 신경망 결과의 분산이 클 수 있다.
- 현재 사용된 실험 행에는 frequency와 temperature 관측값이 없다.
- 검증 장비에 CUDA가 없어 저장된 학습시간은 CPU 기준이고 peak VRAM은 없다.
- 후속 CV, 구조 기반 split, ablation 결과는 이 스냅샷과 섞지 말고 별도
  실험 폴더에 저장해야 한다.
"""


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", required=True)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", args.name):
        raise ValueError("Snapshot name may contain only letters, digits, dot, underscore, and dash.")

    archive_root = ROOT / "archives"
    snapshot_root = archive_root / args.name
    if snapshot_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing snapshot: {snapshot_root}")
    snapshot_root.mkdir(parents=True)

    for source_relative, destination_relative in FILES_TO_COPY.items():
        source = ROOT / source_relative
        if not source.is_file():
            raise FileNotFoundError(f"Required snapshot input is missing: {source}")
        destination = snapshot_root / destination_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, destination)
    copy_model_source(snapshot_root)

    comparison = pd.read_csv(snapshot_root / "results" / "model_comparison.csv")
    (snapshot_root / "README.md").write_text(
        build_readme(args.name, comparison), encoding="utf-8"
    )
    experiment_config = json.loads(
        (snapshot_root / "results" / "experiment_config.json").read_text()
    )
    metadata = {
        "snapshot_name": args.name,
        "created_at": datetime.now(ZoneInfo("Asia/Seoul")).isoformat(),
        "source_project": str(ROOT),
        "experiment": "three_model_fixed_holdout_seed42",
        "copied_test_answer_key": False,
        "contains_final_actual_values": True,
        "fixed_split_hashes": experiment_config["fixed_split_hashes"],
        "models": comparison["model"].tolist(),
    }
    (snapshot_root / "snapshot_metadata.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    files = sorted(
        path for path in snapshot_root.rglob("*") if path.is_file() and path.name != "MANIFEST.sha256"
    )
    manifest = "".join(
        f"{sha256(path)}  {path.relative_to(snapshot_root).as_posix()}\n" for path in files
    )
    (snapshot_root / "MANIFEST.sha256").write_text(manifest, encoding="utf-8")
    print(f"[ARCHIVED] {snapshot_root}")
    print(f"[FILES] {len(files)} files plus MANIFEST.sha256")


if __name__ == "__main__":
    main()
