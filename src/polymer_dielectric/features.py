"""RDKit descriptors and Morgan fingerprints."""

from __future__ import annotations

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs, rdBase
from rdkit.Chem import Crippen, Descriptors, Lipinski, rdFingerprintGenerator

from .schema import DESCRIPTOR_COLUMNS, FP_COLUMNS


MORGAN_RADIUS = 2
MORGAN_NBITS = 1024


def rdkit_version() -> str:
    return rdBase.rdkitVersion


def molecule_features(canonical_structure: str) -> tuple[dict[str, float], np.ndarray]:
    molecule = Chem.MolFromSmiles(canonical_structure)
    if molecule is None:
        raise ValueError("Canonical structure could not be reparsed by RDKit")
    descriptors = {
        "MolWt": float(Descriptors.MolWt(molecule)),
        "TPSA": float(Descriptors.TPSA(molecule)),
        "LogP": float(Crippen.MolLogP(molecule)),
        "NumHDonors": float(Lipinski.NumHDonors(molecule)),
        "NumHAcceptors": float(Lipinski.NumHAcceptors(molecule)),
        "NumRotatableBonds": float(Lipinski.NumRotatableBonds(molecule)),
        "RingCount": float(Lipinski.RingCount(molecule)),
        "HeavyAtomCount": float(Descriptors.HeavyAtomCount(molecule)),
        "FractionCSP3": float(Descriptors.FractionCSP3(molecule)),
    }
    generator = rdFingerprintGenerator.GetMorganGenerator(
        radius=MORGAN_RADIUS, fpSize=MORGAN_NBITS
    )
    fingerprint = generator.GetFingerprint(molecule)
    array = np.zeros((MORGAN_NBITS,), dtype=np.uint8)
    DataStructs.ConvertToNumpyArray(fingerprint, array)
    return descriptors, array


def generate_features(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    master = df.loc[~df["exact_duplicate_within_source"].fillna(False)].copy()
    descriptor_rows: list[dict[str, float]] = []
    fingerprint_rows: list[np.ndarray | None] = []
    feature_status: list[str] = []
    for _, row in master.iterrows():
        eligible = (
            bool(row.get("structure_valid", False))
            and bool(row.get("structure_semantics_valid", False))
            and pd.notna(row.get("canonical_structure"))
        )
        if not eligible:
            descriptor_rows.append({name: np.nan for name in DESCRIPTOR_COLUMNS})
            fingerprint_rows.append(None)
            feature_status.append("excluded_invalid_or_ambiguous_structure")
            continue
        try:
            descriptors, fingerprint = molecule_features(str(row["canonical_structure"]))
        except Exception as exc:
            descriptor_rows.append({name: np.nan for name in DESCRIPTOR_COLUMNS})
            fingerprint_rows.append(None)
            feature_status.append(f"feature_error:{type(exc).__name__}")
            continue
        descriptor_rows.append(descriptors)
        fingerprint_rows.append(fingerprint)
        feature_status.append("ok")

    descriptors_df = pd.DataFrame(descriptor_rows, index=master.index)
    master = master.drop(columns=DESCRIPTOR_COLUMNS, errors="ignore").join(descriptors_df)
    master["feature_generation_status"] = feature_status

    eligible_indices = [
        index for index, fingerprint in zip(master.index, fingerprint_rows) if fingerprint is not None
    ]
    eligible_fps = [fingerprint for fingerprint in fingerprint_rows if fingerprint is not None]
    fp_df = pd.DataFrame(
        np.vstack(eligible_fps) if eligible_fps else np.empty((0, MORGAN_NBITS), dtype=np.uint8),
        index=eligible_indices,
        columns=FP_COLUMNS,
        dtype=np.uint8,
    )
    metadata_columns = [
        "record_id",
        "polymer_id",
        "polymer_group_id",
        "polymer_name",
        "canonical_structure",
        "dielectric_constant",
        "dielectric_type",
        "experimental_or_computational",
        "frequency_hz",
        "log10_frequency_hz",
        "temperature_k",
        "source_id",
        "source_dataset",
        "source_doi",
        "source_url",
        "source_file",
        "source_row_id",
        "license",
        "possible_duplicate",
    ]
    ml = master.loc[eligible_indices, metadata_columns + DESCRIPTOR_COLUMNS].join(fp_df)
    ml = ml.loc[ml["dielectric_constant"].notna()].reset_index(drop=True)
    return master.reset_index(drop=True), ml
