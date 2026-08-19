"""Conservative RDKit validation for SMILES and polymer SMILES."""

from __future__ import annotations

import math
import re

import pandas as pd
from rdkit import Chem, RDLogger

from .common import stable_id


RDLogger.DisableLog("rdApp.error")


def _raw_structure(row: pd.Series) -> tuple[object, str]:
    if pd.notna(row.get("psmiles_raw")):
        return row["psmiles_raw"], "psmiles"
    if pd.notna(row.get("smiles_raw")):
        return row["smiles_raw"], "smiles"
    return pd.NA, "cif_only_or_missing"


def validate_one(row: pd.Series) -> dict[str, object]:
    raw, representation = _raw_structure(row)
    if pd.isna(raw):
        return {
            "canonical_structure": pd.NA,
            "structure_representation": representation,
            "structure_valid": False,
            "structure_semantics_valid": False,
            "structure_parse_error": "No SMILES/PSMILES supplied; source may contain CIF only.",
            "polymer_connection_points": 0,
            "structure_fragment_count": pd.NA,
        }
    text = str(raw).strip()
    # RDKit's default parser can treat whitespace and everything after it as a
    # molecule name. Source files use spaces/newlines around dot separators, so
    # parsing the raw text directly can silently discard later copolymer
    # components. Removing formatting whitespace does not alter the stored raw
    # value or repair chemical tokens.
    parse_text = re.sub(r"\s+", "", text)
    try:
        parser_parameters = Chem.SmilesParserParams()
        parser_parameters.parseName = False
        molecule = Chem.MolFromSmiles(parse_text, parser_parameters)
    except Exception as exc:  # RDKit can raise on uncommon malformed strings.
        return {
            "canonical_structure": pd.NA,
            "structure_representation": representation,
            "structure_valid": False,
            "structure_semantics_valid": False,
            "structure_parse_error": f"RDKit exception: {type(exc).__name__}: {exc}",
            "polymer_connection_points": pd.NA,
            "structure_fragment_count": pd.NA,
        }
    if molecule is None:
        return {
            "canonical_structure": pd.NA,
            "structure_representation": representation,
            "structure_valid": False,
            "structure_semantics_valid": False,
            "structure_parse_error": "RDKit MolFromSmiles returned None; no repair attempted.",
            "polymer_connection_points": pd.NA,
            "structure_fragment_count": pd.NA,
        }
    dummy_atoms = [atom for atom in molecule.GetAtoms() if atom.GetAtomicNum() == 0]
    fragments = len(Chem.GetMolFrags(molecule))
    connection_degrees_ok = all(atom.GetDegree() == 1 for atom in dummy_atoms)
    if representation == "psmiles":
        semantics_valid = len(dummy_atoms) == 2 and connection_degrees_ok and fragments == 1
        if semantics_valid:
            parse_error: object = pd.NA
        else:
            parse_error = (
                "PSMILES parsed syntactically, but conservative repeat-unit semantics check failed "
                f"(dummy_atoms={len(dummy_atoms)}, fragments={fragments}, terminal_dummies={connection_degrees_ok})."
            )
    else:
        semantics_valid = len(dummy_atoms) == 0 and fragments == 1
        parse_error = pd.NA if semantics_valid else (
            "SMILES parsed syntactically, but contains dummy atoms or multiple disconnected fragments."
        )
    return {
        "canonical_structure": Chem.MolToSmiles(molecule, canonical=True),
        "structure_representation": representation,
        "structure_valid": True,
        "structure_semantics_valid": bool(semantics_valid),
        "structure_parse_error": parse_error,
        "polymer_connection_points": len(dummy_atoms),
        "structure_fragment_count": fragments,
    }


def _condition_token(value: object) -> str:
    if pd.isna(value):
        return "<NA>"
    return f"{float(value):.12g}"


def add_group_and_duplicate_flags(df: pd.DataFrame) -> pd.DataFrame:
    result = df.copy()
    group_ids: list[str] = []
    exact_keys: list[str] = []
    cross_keys: list[str] = []
    for _, row in result.iterrows():
        structure_key = (
            str(row["canonical_structure"])
            if pd.notna(row["canonical_structure"])
            else f"{row['source_id']}::{row['polymer_id']}"
        )
        group_ids.append(stable_id("poly", structure_key))
        condition = (
            _condition_token(row.get("dielectric_constant")),
            _condition_token(row.get("frequency_hz")),
            _condition_token(row.get("temperature_k")),
            str(row.get("dielectric_type")),
        )
        provenance = row.get("source_doi")
        provenance_key = str(provenance) if pd.notna(provenance) else str(row.get("source_id"))
        exact_keys.append("|".join((structure_key, *condition, provenance_key)))
        cross_keys.append("|".join((structure_key, *condition)))
    result["polymer_group_id"] = group_ids
    result["duplicate_group_id"] = [stable_id("dup", key) for key in cross_keys]
    exact_series = pd.Series(exact_keys, index=result.index)
    cross_series = pd.Series(cross_keys, index=result.index)
    result["exact_duplicate_within_source"] = exact_series.duplicated(keep="first")

    source_counts = (
        pd.DataFrame({"key": cross_series, "source": result["source_id"]})
        .drop_duplicates()
        .groupby("key")["source"]
        .nunique()
    )
    result["possible_duplicate"] = cross_series.map(source_counts).fillna(0).gt(1)
    return result


def validate_structures(df: pd.DataFrame) -> pd.DataFrame:
    validation = pd.DataFrame([validate_one(row) for _, row in df.iterrows()], index=df.index)
    overlap = [column for column in validation.columns if column in df.columns]
    result = df.drop(columns=overlap, errors="ignore").join(validation)
    if "frequency_hz" in result:
        frequency = pd.to_numeric(result["frequency_hz"], errors="coerce")
        result["log10_frequency_hz"] = frequency.where(frequency > 0).map(
            lambda value: math.log10(value) if pd.notna(value) else pd.NA
        )
    return add_group_and_duplicate_flags(result)
