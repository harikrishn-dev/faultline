"""Unit tests for ingestion schema, validation, service mapping, and loader."""

from __future__ import annotations

from pathlib import Path

from tests.fixtures.synthetic import write_synthetic_rcaeval_dir

from faultline.ingest.loader import (
    load_case_with_truth,
    make_opaque_id,
    map_db_service,
    parse_metric_column,
)


def test_map_db_service() -> None:
    assert map_db_service("carts-db") == "carts"
    assert map_db_service("orders-db") == "orders"
    assert map_db_service("payment") == "payment"
    assert map_db_service("-db") == "-db"


def test_parse_metric_column() -> None:
    assert parse_metric_column("adservice_cpu") == ("adservice", "cpu")
    assert parse_metric_column("ts-auth-service_latency-90") == ("ts-auth-service", "latency-90")
    assert parse_metric_column("time") is None


def test_opaque_id_deterministic() -> None:
    id1 = make_opaque_id("RE2", "re2ob_checkoutservice_cpu_1")
    id2 = make_opaque_id("RE2", "re2ob_checkoutservice_cpu_1")
    id3 = make_opaque_id("RE2", "re2ob_checkoutservice_cpu_2")
    assert id1 == id2
    assert id1 != id3
    assert id1.startswith("fl_re2_")


def test_load_case_with_truth_normalizes_traces_and_validates(tmp_path: Path) -> None:
    data_dir, row = write_synthetic_rcaeval_dir(tmp_path)
    case, truth = load_case_with_truth(data_dir, row, crop_seed=42)
    assert case.validation is not None
    assert case.validation.valid is True
    assert case.has_logs is True
    assert case.has_traces is True
    # Trace alias frontendservice -> frontend applied
    assert case.traces is not None
    assert "frontend" in set(case.traces["service"].unique())
    assert "frontendservice" not in set(case.traces["service"].unique())
    assert truth.mapped_root_cause_service == "checkoutservice"
