"""Leakage tests enforcing Hard Rules 3 and 4."""

from __future__ import annotations

import ast
from dataclasses import fields
from pathlib import Path

from tests.fixtures.synthetic import write_synthetic_rcaeval_dir

from faultline.ingest.loader import (
    MIN_PRE_ONSET_S,
    compute_seeded_crop,
    load_case_for_inference,
    load_case_with_truth,
)
from faultline.ingest.schema import IncidentCase

FORBIDDEN_FIELD_NAMES = {
    "inject_time",
    "inject_time_s",
    "root_cause",
    "root_cause_service",
    "mapped_root_cause_service",
    "fault",
    "fault_description",
    "raw_case_name",
    "ground_truth",
    "crop",
}

INFERENCE_SUBPACKAGES = ("onset", "rankers", "graph", "evidence", "trust")


def test_incident_case_has_no_label_fields(tmp_path: Path) -> None:
    data_dir, row = write_synthetic_rcaeval_dir(tmp_path, "re2ob_checkoutservice_cpu_1")
    case = load_case_for_inference(data_dir, row, crop_seed=42)

    field_names = {f.name for f in fields(IncidentCase)}
    assert field_names.isdisjoint(FORBIDDEN_FIELD_NAMES)

    # Opaque ID must never contain raw case name, culprit service, or fault string
    assert "checkoutservice" not in case.opaque_id
    assert "cpu" not in case.opaque_id
    assert "re2ob_checkoutservice_cpu_1" not in case.opaque_id

    # Metadata must not leak any forbidden keys or values
    meta_str = str(case.metadata).lower()
    assert "inject_time" not in meta_str
    assert "checkoutservice" not in meta_str
    assert "re2ob_checkoutservice_cpu_1" not in meta_str


def test_random_cropping_varies_onset_and_keeps_min_pre_onset(tmp_path: Path) -> None:
    rel_positions = []
    for i in range(25):
        crop = compute_seeded_crop(
            time_start_s=1_700_000_000.0,
            time_end_s=1_700_001_440.0,
            inject_time_s=1_700_000_720.0,
            raw_case_name=f"re2ob_adservice_cpu_{i}",
            base_seed=42,
        )
        assert crop.pre_onset_s >= MIN_PRE_ONSET_S - 1e-6
        assert crop.cropped_start_s >= 1_700_000_000.0
        assert crop.cropped_end_s <= 1_700_001_440.0
        rel_positions.append(crop.onset_relative_position)

    # Relative onset position must vary (not stuck at 0.5 midpoint)
    assert max(rel_positions) - min(rel_positions) > 0.25

    # Verify cropped timestamps in loaded IncidentCase match crop metadata
    data_dir, row = write_synthetic_rcaeval_dir(tmp_path)
    case, truth = load_case_with_truth(data_dir, row, crop_seed=42)
    assert case.time_start_s >= truth.crop.cropped_start_s - 1.0
    assert case.time_end_s <= truth.crop.cropped_end_s + 1.0
    assert truth.inject_time_s - case.time_start_s >= MIN_PRE_ONSET_S - 1.0


def test_inference_modules_never_import_evaluation_or_ground_truth() -> None:
    src_root = Path(__file__).resolve().parents[2] / "src" / "faultline"
    for pkg in INFERENCE_SUBPACKAGES:
        pkg_dir = src_root / pkg
        if not pkg_dir.exists():
            continue
        for py_file in pkg_dir.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        assert "evaluation" not in alias.name, f"{py_file} imports {alias.name}"
                elif isinstance(node, ast.ImportFrom):
                    mod = node.module or ""
                    assert "evaluation" not in mod, f"{py_file} imports from {mod}"
                    for alias in node.names:
                        assert alias.name not in {"GroundTruthRecord", "CropMetadata"}, (
                            f"{py_file} imports {alias.name}"
                        )
