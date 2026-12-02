"""Check an adopted current baseline or compare a completed run; never train.

Baseline integrity, replay consistency and another run's numerical agreement are
different statuses.  Historical failures remain in the original run receipts.
"""
from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import json
import math
import re
from pathlib import Path

MANIFEST = "BASELINE_MANIFEST.json"
RTOL, ATOL = 1e-6, 1e-11
HEX = re.compile(r"[0-9a-f]{64}")
NUMBER = re.compile(r"(?<![A-Za-z])[-+]?(?:\d*\.\d+|\d+)(?:[eE][-+]?\d+)?")
COVERAGE = {
    "fresh_source_models": 132, "screening_A_tasks": 80,
    "screening_B_tasks": 80, "response_C_tasks": 80, "response_D_tasks": 80,
    "response_E_tasks": 120, "response_azure_tasks": 120, "response_ufcg_tasks": 48,
    "evaluation_tasks": 288, "baseline_evaluation_tasks": 240,
    "diagnostic_B_tasks": 120, "diagnostic_A1_tasks": 120,
    "diagnostic_A2_A3_A4_tasks": 120,
    "nested_calibration_fits": 844, "nas_meta_jobs": 4, "nas_decisions": 1440,
    "nas_decoded_source_models": 94, "ptft_C_tasks": 80, "reuse_aware_encoders": 4,
    "pave_source_probes": 2, "routing_geometry_states": 1082,
    "routing_deployed_instances": 408, "timing_cases": 12,
    "latency_architecture_device_cases": 76, "regenerated_experimental_pdfs": 7,
}
EXPECTED_STAGES = (
    "prepare", "source_models", "source_verify", "nas_prepare", "nas_meta",
    "nas_search", "nas_search_seal", "nas_final_source", "screen_A",
    "screen_A_aggregate", "screen_B", "screen_B_aggregate", "responses",
    "nested_calibration", "reuse_aware", "pave_source", "selection",
    "sensitivity_selection", "sensitivity_seal", "core_prefix", "core_seal",
    "core_future", "all_bank_future", "pt57_source", "pt_C_selection", "pt_C_summary",
    "lead_scores", "baseline_selection_seal", "baseline_prefix", "baseline_seal",
    "baseline_future", "routing_C_prefix", "routing_reload", "routing_summary",
    "diagnostic_B_prefix", "diagnostic_B_seal", "diagnostic_B_future",
    "diagnostic_A1_prefix", "diagnostic_A1_seal", "diagnostic_A1_future",
    "diagnostic_A2_A3_A4_prefix", "diagnostic_A2_A3_A4_seal", "diagnostic_A2_A3_A4_future",
    "timing", "latency", "aggregate", "compare_published", "figures",
    "review_publication", "audit_complete",
)
REPORT_STAGES = {"compare_published", "review_publication", "audit_complete"}
CSV_KEYS = {
    "deployment_events_720.csv.gz": ["stage", "slug", "H", "K", "budget"],
    "external_deployments.csv.gz": ["cohort", "project", "slug", "H", "K", "budget"],
    "coupling_matrix_risk.csv": ["selector", "instantiation"],
    "primary_baselines.csv": ["method", "budget"],
    "same_bank_control.csv": ["method", "budget"],
    "pairwise_comparisons.csv": ["group", "new", "ref"],
    "unified_benchmark_summary.csv": ["stage", "budget", "method"],
    "primary_task_scores.csv": ["stage", "slug", "H", "K", "budget", "method"],
    "external_prospective_summary.csv": ["cohort", "budget", "method"],
    "selection_decisions.csv.gz": ["sh", "stage", "slug", "bi", "scope", "arm"],
    "A_TASK_RESULTS_fresh.csv.gz": ["slug", "task_id", "method", "V_requested"],
    "A_SUMMARY_fresh.csv": ["task_id", "method", "comparison", "V_requested"],
    "B_TASK_RESULTS_fresh.csv": ["slug"],
    "B_PAIRED_COMPARISONS_fresh.csv": ["comparison"],
    "D_UFCG_ROUTING_fresh.csv": ["project", "slug", "budget"],
    "D_UFCG_ROUTING_SUMMARY_fresh.csv": ["project"],
}
DERIVED_KEYS = {
    "medium_errors_x1000.csv": None,
    "normalized_risk.csv": None,
    "adaptation_pairs.csv": None,
}
# Checkpoint serialization/provenance is recorded separately from scientific
# outcomes. File hashes remain mandatory for both baselines and candidate runs.
EXECUTION_METADATA = {
    "A_TASK_RESULTS_fresh.csv.gz": {"path", "sha256", "result_origin"},
}
METRICS = {"MSE", "MAE", "Worst10", "CVaR10"}
ADAPTATIONS = {"StandardFT", "EarlyAdapt", "OutputCalib", "ExternalBypass",
               "unrestricted_full", "SPA", "MarginalVariance", "FixedChannel0",
               "NoResponseReconstruction"}
A_TASK_NULLABLE = {"early_state", "body", "actions", "internal_val_best_step",
                   "internal_val_best_epoch", "features", "penalties", "arch",
                   "path", "sha256", "adaptation", "selector", "V_requested", "kind", "name"}
FIGURES = (
    "fig5_overall_comparison.pdf", "fig6_paired_reliability.pdf",
    "fig7_robustness_forest.pdf", "fig8_budget_feasibility.pdf",
    "fig9_ablation_coupling.pdf", "fig10_external_adaptation.pdf", "figS3.pdf",
)
TABLES = (
    "table1_setup.tex", "table2_baselines.tex", "table4_feasibility_cost.tex",
    "table5_ablation.tex", "table6_external.tex",
    "art_table_supp_3budgets_bitbrains.tex", "art_table_supp_3budgets_azure.tex",
    "art_table_supp_ablation_azure.tex", "art_table_supp_hist_sensitivity.tex",
    "art_table_supp_single_cap.tex", "art_table_supp_routing_fidelity.tex",
    "art_table_supp_7x6_coupling.tex", "art_table_supp_ufcg_selectors.tex",
    "sup_bank.tex", "sup_b_subsets_text.tex", "sup_hardware_text.tex",
)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def validate_workflow(workflow, context_path):
    require(workflow.get("scope") == "full_workflow" and workflow.get("execution_complete") is True,
            "Expected a completed full workflow")
    require(workflow.get("planned_stages") == list(EXPECTED_STAGES), "Unexpected or incomplete 50-stage plan")
    stages = workflow.get("stages")
    require(isinstance(stages, list) and [r.get("stage") for r in stages] == list(EXPECTED_STAGES),
            "Completed stages do not match the 50 unique ordered plan stages")
    invocation = workflow.get("invocation_id")
    require(isinstance(invocation, str) and invocation, "Missing workflow invocation identity")
    context_hash = workflow.get("context_sha256")
    require(isinstance(context_hash, str) and HEX.fullmatch(context_hash), "Invalid workflow context hash")
    require(context_path.is_file() and digest(context_path) == context_hash, "Workflow context file differs")
    for key in ("strict_numeric_comparison_pass", "publication_review_pass", "resume_requested", "clean_start"):
        require(type(workflow.get(key)) is bool, "Unresolved/nonboolean workflow status: " + key)
    require(workflow["clean_start"] is (not workflow["resume_requested"]), "Contradictory clean/resume flags")
    require(workflow.get("current_stage") is None, "Workflow still has an active stage")
    differences, resumed = [], []
    for row in stages:
        name, status = row["stage"], row.get("status")
        require(status in ("PASS", "DIFFERENCES_REQUIRE_REVIEW"), "Unfinished/failed stage: " + name)
        require(row.get("context_sha256") == context_hash, "Stage context differs: " + name)
        require(isinstance(row.get("invocation_id"), str) and row["invocation_id"], "Missing stage invocation: " + name)
        require(type(row.get("resumed", False)) is bool, "Invalid stage resume marker")
        if row.get("resumed", False):
            require(workflow["resume_requested"], "Resumed stage in a declared clean workflow")
            resumed.append({"stage": name, "source_invocation_id": row["invocation_id"]})
        else:
            require(row["invocation_id"] == invocation, "Unresumed stage belongs to another invocation: " + name)
        commands = row.get("commands")
        require(isinstance(commands, list) and commands, "Missing stage command receipts: " + name)
        codes = [r.get("returncode") for r in commands]
        require(all(type(code) is int for code in codes), "Missing command exit code: " + name)
        if status == "DIFFERENCES_REQUIRE_REVIEW":
            require(name in REPORT_STAGES and codes == [2], "Unexpected continuable stage failure: " + name)
            differences.append(name)
        else:
            require(all(code == 0 for code in codes), "PASS stage contains a nonzero command: " + name)
    require(workflow.get("difference_stages") == differences, "Difference-stage list contradicts stage receipts")
    require(workflow.get("status") == ("COMPLETED_WITH_DIFFERENCES" if differences else "COMPLETED_PASS"),
            "Workflow final status contradicts stage receipts")
    require(type(workflow.get("exit_code")) is int and workflow["exit_code"] == (2 if differences else 0),
            "Workflow exit code contradicts final status")
    by_name = {r["stage"]: r for r in stages}
    for stage, field in (("compare_published", "strict_numeric_comparison_pass"),
                         ("review_publication", "publication_review_pass")):
        require(workflow[field] is (by_name[stage]["status"] == "PASS"), "Comparison boolean contradicts stage: " + stage)
    require((by_name["audit_complete"]["status"] == "PASS") is workflow["strict_numeric_comparison_pass"],
            "Coverage audit stage contradicts strict comparison")
    context = read_json(context_path)
    raw_hash = context.get("raw_bitbrains_sha256")
    require(isinstance(raw_hash, str) and HEX.fullmatch(raw_hash), "Missing raw-input hash in context")
    return context, {"planned_and_completed_stages": len(stages),
                     "clean_start": workflow["clean_start"], "resume_requested": workflow["resume_requested"],
                     "resumed_stages": resumed, "context_sha256": context_hash}


def contained(root, relative):
    require(isinstance(relative, str) and relative and "\\" not in relative,
            "Manifest paths must be nonempty POSIX relative paths")
    rel = Path(relative)
    require(not rel.is_absolute() and ".." not in rel.parts and ":" not in relative,
            "Unsafe relative path: " + relative)
    path = (root / rel).resolve()
    require(path.is_relative_to(root.resolve()), "Path escapes baseline: " + relative)
    return path


def validate_baseline(baseline):
    baseline = baseline.resolve()
    manifest_path = baseline / MANIFEST
    require(manifest_path.is_file(), "Current baseline is not complete: missing " + str(manifest_path))
    m = read_json(manifest_path)
    require(m.get("schema_version") == 1, "Unsupported current-baseline schema")
    require(m.get("status") == "ADOPTED", "Current baseline is not adopted; READY is not sufficient")
    require(m.get("release") == "v1.1", "Unexpected release version")
    for name in ("baseline_id", "source_run_id"):
        require(isinstance(m.get(name), str) and m[name].strip(), "Missing " + name)
    require(m.get("execution_complete") is True, "Source computation is incomplete")
    require(m.get("source_status") in ("COMPLETED_PASS", "COMPLETED_WITH_DIFFERENCES"),
            "Source workflow did not finish")
    for name in ("strict_numeric_comparison_pass", "publication_review_pass"):
        require(type(m.get(name)) is bool, "Unresolved source status: " + name)
    for name, expected in COVERAGE.items():
        require(m.get("coverage", {}).get(name) == expected, "Incomplete coverage: " + name)
    provenance = m.get("provenance", {})
    for name in ("workflow_summary_sha256", "complete_run_audit_sha256",
                 "source_context_sha256", "original_package_manifest_sha256"):
        require(isinstance(provenance.get(name), str) and HEX.fullmatch(provenance[name]),
                "Missing provenance hash: " + name)
    entries = m.get("files")
    require(isinstance(entries, list) and entries, "Empty current-baseline file inventory")
    files, by_role = {}, {}
    for row in entries:
        path = contained(baseline, row.get("path"))
        relative = row["path"]
        require(relative not in files and relative != MANIFEST, "Duplicate/self-referential manifest entry")
        require(type(row.get("size")) is int and row["size"] >= 0, "Invalid file size: " + relative)
        require(isinstance(row.get("sha256"), str) and HEX.fullmatch(row["sha256"]), "Invalid file hash")
        require(isinstance(row.get("role"), str) and row["role"], "Missing file role: " + relative)
        require(path.is_file() and path.stat().st_size == row["size"], "Missing/truncated file: " + relative)
        require(digest(path) == row["sha256"], "Current-baseline hash mismatch: " + relative)
        files[relative] = row
        by_role.setdefault(row["role"], []).append(path)
    actual = {p.relative_to(baseline).as_posix() for p in baseline.rglob("*") if p.is_file()}
    require(actual == set(files) | {MANIFEST}, "Unlisted or missing files in current baseline")
    required = {"data/" + n for n in CSV_KEYS} | {"data/" + n for n in DERIVED_KEYS}
    required |= {"data/sensitivity_summary.json", "data/timing_summary.json",
                 "data/budget_resource_profiles.json", "screening/B_bank.json",
                 "screening/comparison.json", "latency/latency.csv", "latency/hardware.json",
                 "metadata/architecture_keys.json", "audit/run_context.json"}
    required |= {"tables/" + n for n in TABLES} | {"figures/" + n for n in FIGURES}
    require(required <= set(files), "Incomplete current publication assets: " + ", ".join(sorted(required-set(files))))
    for role in ("workflow_summary", "complete_run_audit", "publication_data_receipt"):
        require(len(by_role.get(role, [])) == 1, "Require exactly one original " + role)
    workflow_path, audit_path = by_role["workflow_summary"][0], by_role["complete_run_audit"][0]
    require(digest(workflow_path) == provenance["workflow_summary_sha256"], "Workflow receipt binding mismatch")
    require(digest(audit_path) == provenance["complete_run_audit_sha256"], "Coverage receipt binding mismatch")
    workflow, audit = read_json(workflow_path), read_json(audit_path)
    context_path = baseline / "audit/run_context.json"
    _, workflow_checks = validate_workflow(workflow, context_path)
    require(workflow.get("invocation_id") == m["source_run_id"], "Source run identity mismatch")
    require(workflow.get("context_sha256") == provenance["source_context_sha256"], "Source context mismatch")
    require(digest(context_path) == provenance["source_context_sha256"], "Original source-context file differs")
    require(read_json(context_path).get("package_manifest_sha256") == provenance["original_package_manifest_sha256"],
            "Original package-manifest binding differs")
    require(workflow.get("execution_complete") is True and workflow.get("status") == m["source_status"],
            "Original source workflow contradicts adoption manifest")
    for name in ("strict_numeric_comparison_pass", "publication_review_pass"):
        require(workflow.get(name) is m[name], "Original source comparison status was changed: " + name)
    require(audit.get("strict_numerical_comparison_pass") is m["strict_numeric_comparison_pass"],
            "Original coverage audit contradicts strict comparison status")
    for key, value in m["coverage"].items():
        require(audit.get("counts", {}).get(key) == value, "Coverage audit mismatch: " + key)
    data_receipt = read_json(by_role["publication_data_receipt"][0])
    require(data_receipt.get("status") == "GENERATED_FROM_NEW_RESULTS"
            and data_receipt.get("frozen_results_used_as_inputs") is False,
            "Original data receipt does not describe newly generated results")
    require(isinstance(data_receipt.get("files"), dict) and data_receipt["files"], "Empty original data receipt")
    for name, expected_hash in data_receipt["files"].items():
        require(isinstance(name, str) and Path(name).name == name and ":" not in name and "\\" not in name,
                "Invalid original publication-data path")
        require(files.get("data/" + name, {}).get("sha256") == expected_hash,
                "Adopted numerical data differs from original production receipt: " + name)
    return m, {"status": "CURRENT_BASELINE_INTEGRITY_VERIFIED", "baseline_id": m["baseline_id"],
               "source_run_id": m["source_run_id"], "manifest_sha256": digest(manifest_path),
               "files": len(files), "source_status": m["source_status"],
               "historical_strict_pass": m["strict_numeric_comparison_pass"],
               "workflow_checks": workflow_checks,
               "independent_retraining_verified": False}


def scalar_equal(reference, candidate):
    """Finite values only; relative scale is the reference, never the candidate.

    Preserve the stated numpy-style additive acceptance band:
    abs(candidate-reference) <= ATOL + RTOL * abs(reference).
    Context-dependent CSV missing values are handled separately, not here.
    """
    if isinstance(reference, bool) or isinstance(candidate, bool):
        return type(reference) is type(candidate) and reference == candidate
    if reference is None or candidate is None:
        return False
    try:
        x, y = float(reference), float(candidate)
    except (TypeError, ValueError):
        return (isinstance(reference, str) and isinstance(candidate, str)
                and bool(reference.strip()) and reference != "N/F" and reference == candidate)
    return math.isfinite(x) and math.isfinite(y) and abs(y-x) <= ATOL + RTOL * abs(x)


def exact_numeric_or_text(a, b):
    if a is None or b is None:
        return False
    try:
        x, y = float(a), float(b)
    except (TypeError, ValueError):
        return isinstance(a, str) and isinstance(b, str) and bool(a.strip()) and a != "N/F" and a == b
    return math.isfinite(x) and math.isfinite(y) and x == y


def feasible_count(value, fraction=False):
    if fraction:
        match = re.fullmatch(r"(0|[1-9][0-9]*)/120", value)
        require(match is not None, "Invalid feasible-count fraction")
        value = match.group(1)
    number = float(value)
    require(math.isfinite(number) and number.is_integer() and 0 <= number <= 120,
            "Invalid feasible-task count")
    return int(number)


def missing_allowed(name, column, row, token):
    if token == "N/F":
        match = re.fullmatch(r"(bitbrains|azure)_(mse|mae|worst10|cvar10)_x1000", column)
        return (name == "primary_baselines.csv" and match is not None
                and feasible_count(row[match.group(1) + "_feasible"], fraction=True) < 120)
    if token != "":
        return False
    if name == "unified_benchmark_summary.csv":
        return column in METRICS and feasible_count(row["feasible"]) < 120
    if name == "A_TASK_RESULTS_fresh.csv.gz":
        return column in A_TASK_NULLABLE
    if name == "A_SUMMARY_fresh.csv":
        return column == "V_requested" and row.get("task_id") in {"A2", "A3", "A4"}
    if name == "deployment_events_720.csv.gz" and row.get("stage") in {"E", "azure"}:
        if column in {"cohort", "project", "intake", "n_valid"}:
            return True
        absent_selectors = {"NTKQ", "NTKP", "PairKNN"}
    elif name == "external_deployments.csv.gz" and row.get("cohort") == "ufcg":
        absent_selectors = {"RA", "NTK", "Pair"}
    else:
        return False
    if column in {"arch_" + name for name in absent_selectors}:
        return True
    return column in {f"{metric}_{selector}__{adaptation}"
                      for metric in ("MSE", "MAE", "Worst10")
                      for selector in absent_selectors for adaptation in ADAPTATIONS}


def validate_csv_cells(name, columns, rows):
    for row_index, row in enumerate(rows):
        if name == "unified_benchmark_summary.csv":
            require(METRICS <= set(columns) and "feasible" in columns, "Missing unified metric/feasibility fields")
            unavailable = feasible_count(row["feasible"]) < 120
            for col in METRICS:
                require((row[col] == "") is unavailable, "Unified metric missingness contradicts feasibility")
        if name == "primary_baselines.csv":
            for platform in ("bitbrains", "azure"):
                unavailable = feasible_count(row[platform + "_feasible"], fraction=True) < 120
                for metric in ("mse", "mae", "worst10", "cvar10"):
                    require((row[platform + "_" + metric + "_x1000"] == "N/F") is unavailable,
                            "Primary metric N/F contradicts feasibility")
        for column, value in row.items():
            if value in ("", "N/F"):
                require(missing_allowed(name, column, row, value),
                        f"Undeclared missing cell: {name}/{row_index}/{column}")
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            require(math.isfinite(numeric), f"Nonfinite CSV value: {name}/{row_index}/{column}")


def csv_records(path, keys, duplicates=False):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        columns, rows = reader.fieldnames, list(reader)
    require(columns and len(columns) == len(set(columns)) and rows, "Empty/duplicate-column CSV: " + str(path))
    require(all(None not in r and all(v is not None for v in r.values()) for r in rows), "Malformed CSV: " + str(path))
    validate_csv_cells(path.name, columns, rows)
    if keys is None:
        return columns, {i: r for i, r in enumerate(rows)}
    require(set(keys) <= set(columns), "Missing key columns: " + str(path))
    result, occurrences = {}, {}
    for r in rows:
        key = tuple(r[k] for k in keys)
        count = occurrences.get(key, 0)
        if duplicates:
            if count:
                require(result[key + (0,)] == r, "Nonidentical duplicate summary row")
            occurrences[key] = count + 1
            key += (count,)
        require(key not in result, "Duplicate CSV key: " + str(key))
        result[key] = r
    if duplicates:
        require(sum(v-1 for v in occurrences.values()) == 1, "Expected the one retained A4 summary duplicate")
    return columns, result


def compare_csv(reference, candidate, keys):
    ca, a = csv_records(reference, keys, reference.name == "A_SUMMARY_fresh.csv")
    cb, b = csv_records(candidate, keys, reference.name == "A_SUMMARY_fresh.csv")
    require(set(ca) == set(cb), "CSV columns differ: " + reference.name)
    require(a.keys() == b.keys(), "CSV row keys differ: " + reference.name)
    examples, bad, metadata_changes, missing_cells = [], 0, [], 0
    metadata = EXECUTION_METADATA.get(reference.name, set()) & set(ca)
    for key, row in a.items():
        for col in ca:
            if row[col] in ("", "N/F") and row[col] == b[key][col]:
                # Each side was checked against the exact file/row schema above.
                missing_cells += 1
                continue
            if col in metadata:
                if row[col] != b[key][col]:
                    metadata_changes.append({"key": key, "column": col,
                                             "reference": row[col], "candidate": b[key][col]})
                continue
            exact = (col in {"arch", "params", "mops", "n_valid", "feasible", "n_tasks",
                             "n_centers", "n_projects", "task_wins", "task_losses", "task_ties",
                             "center_wins", "center_losses", "vm_wins", "vm_losses"}
                     or col.startswith("arch_") or col.endswith("_arch"))
            same = exact_numeric_or_text(row[col], b[key][col]) if exact else scalar_equal(row[col], b[key][col])
            if not same:
                bad += 1
                if len(examples) < 20:
                    examples.append({"key": key, "column": col, "reference": row[col], "candidate": b[key][col]})
    return {"file": reference.name, "rows": len(a), "different_cells": bad,
            "status": "DIFFERENCES" if bad else "PASS", "examples": examples,
            "contextual_missing_cells_matched": missing_cells,
            "separately_recorded_execution_metadata_columns": sorted(metadata),
            "execution_metadata_differences": len(metadata_changes),
            "execution_metadata_examples": metadata_changes[:20]}


def json_differences(a, b, prefix=""):
    if isinstance(a, dict):
        require(isinstance(b, dict) and a.keys() == b.keys(), "JSON keys differ: " + prefix)
        return sum((json_differences(a[k], b[k], prefix + "/" + str(k)) for k in a), [])
    if isinstance(a, list):
        require(isinstance(b, list) and len(a) == len(b), "JSON list shape differs: " + prefix)
        return sum((json_differences(x, y, prefix + "/" + str(i)) for i, (x, y) in enumerate(zip(a, b))), [])
    for value in (a, b):
        if value is None or isinstance(value, bool):
            continue
        try:
            numeric = float(value)
        except (TypeError, ValueError):
            continue
        require(math.isfinite(numeric), "Nonfinite JSON value: " + prefix)
    same = exact_numeric_or_text(a, b) if type(a) is int and type(b) is int else scalar_equal(a, b)
    return [] if same else [{"path": prefix, "reference": a, "candidate": b}]


def compare_run(baseline, candidate):
    m, verified = validate_baseline(baseline)
    candidate = candidate.resolve()
    require(candidate != baseline.resolve() and not candidate.is_relative_to(baseline.resolve()),
            "A current-baseline directory is not a new run")
    workflow = read_json(candidate / "workflow_summary.json")
    context, workflow_checks = validate_workflow(workflow, candidate / "run_context.json")
    source_context = read_json(baseline / "audit/run_context.json")
    require(context["raw_bitbrains_sha256"] == source_context["raw_bitbrains_sha256"],
            "Candidate original Bitbrains input differs from the adopted scope")
    run_id = workflow.get("invocation_id")
    require(isinstance(run_id, str) and run_id, "Missing candidate source invocation ID")
    data = candidate / "publication_data"
    receipt = read_json(candidate / "publication_data_receipt.json")
    require(receipt.get("status") == "GENERATED_FROM_NEW_RESULTS"
            and receipt.get("frozen_results_used_as_inputs") is False,
            "Candidate does not have a fresh-result receipt")
    for name in list(CSV_KEYS) + ["sensitivity_summary.json", "budget_resource_profiles.json"]:
        require(receipt.get("files", {}).get(name) == digest(data / name),
                "Candidate data is not bound to its production receipt: " + name)
    audit = read_json(candidate / "complete_run_audit.json")
    for name, expected in COVERAGE.items():
        require(audit.get("counts", {}).get(name) == expected, "Candidate coverage is incomplete: " + name)
    require(audit.get("strict_numerical_comparison_pass") is workflow.get("strict_numeric_comparison_pass"),
            "Candidate comparison and coverage receipts contradict each other")
    checks = [compare_csv(baseline / "data" / name, data / name, keys) for name, keys in CSV_KEYS.items()]
    for name in ("sensitivity_summary.json", "budget_resource_profiles.json"):
        differences = json_differences(read_json(baseline / "data" / name), read_json(data / name))
        checks.append({"file": name, "status": "DIFFERENCES" if differences else "PASS",
                       "different_values": len(differences), "examples": differences[:20]})
    passed = all(r["status"] == "PASS" for r in checks)
    same = run_id == m["source_run_id"]
    return {"status": ("SOURCE_RUN_CONSISTENCY_PASS" if same else "NEW_RUN_NUMERICAL_AGREEMENT") if passed else "CURRENT_BASELINE_DIFFERENCES",
            "comparison_scope": "same_source_run" if same else "distinct_recorded_run",
            "baseline": verified, "candidate_run_id": run_id, "candidate_source_status": workflow["status"],
            "candidate_data_receipt_sha256": digest(candidate / "publication_data_receipt.json"),
            "candidate_workflow_checks": workflow_checks,
            "candidate_context_sha256": digest(candidate / "run_context.json"),
            "source_code_hashes_match": context.get("source_sha256") == source_context.get("source_sha256"),
            "package_manifests_match": context.get("package_manifest_sha256") == source_context.get("package_manifest_sha256"),
            "raw_bitbrains_sha256": context["raw_bitbrains_sha256"],
            "relative_tolerance": RTOL, "absolute_tolerance": ATOL, "checks": checks,
            "numeric_acceptance": "abs(candidate-reference) <= atol + rtol*abs(reference)",
            "timing_comparison": "EXCLUDED_FROM_EQUALITY_NEW_HARDWARE_MEASUREMENTS",
            "independent_scientific_validation_claimed": False}, 0 if passed else 2


def printed_numbers(path):
    if path.suffix == ".pdf":
        import fitz
        with fitz.open(path) as document:
            require(len(document) == 1, "Expected one-page experimental figure: " + path.name)
            text = " ".join(p.get_text(sort=True) for p in document)
    else:
        text = "\n".join(line for line in path.read_text(encoding="utf-8").splitlines() if not line.lstrip().startswith("%"))
    return NUMBER.findall(text.replace("\u2212", "-"))


def compare_replay(baseline, candidate):
    manifest, verified = validate_baseline(baseline)
    require(candidate.resolve() != baseline.resolve() and not candidate.resolve().is_relative_to(baseline.resolve()),
            "Replay output must be separate from the baseline")
    receipt = read_json(candidate / "CURRENT_RENDER_RECEIPT.json")
    require(receipt.get("status") == "CURRENT_BASELINE_RENDER_COMPLETE"
            and receipt.get("validation_only") is False,
            "Replay needs a completed formal current-render receipt")
    require(receipt.get("baseline_id") == manifest["baseline_id"]
            and receipt.get("source_run_id") == manifest["source_run_id"]
            and receipt.get("manifest_sha256") == verified["manifest_sha256"],
            "Replay was generated for another baseline identity")
    require(receipt.get("reference_pdfs_copied") is False
            and receipt.get("newly_trained") is False
            and receipt.get("independent_retraining_claimed") is False,
            "Replay receipt has an incompatible execution scope")
    generated = receipt.get("generated_files")
    require(isinstance(generated, list) and generated, "Missing generated-file receipt")
    bound = set()
    for row in generated:
        path = contained(candidate, row.get("path"))
        require(row["path"] not in bound, "Duplicate generated-file receipt entry")
        require(path.is_file() and path.stat().st_size == row.get("size")
                and digest(path) == row.get("sha256"), "Regenerated output receipt mismatch: " + row["path"])
        bound.add(row["path"])
    required = {"data/" + n for n in DERIVED_KEYS} | {"tables/" + n for n in TABLES} | {"figures/" + n for n in FIGURES}
    require(required <= bound, "Replay receipt does not cover all requested outputs")
    checks = [compare_csv(baseline / "data" / n, candidate / "data" / n, k) for n, k in DERIVED_KEYS.items()]
    for folder, names in (("tables", TABLES), ("figures", FIGURES)):
        for name in names:
            reference, regenerated = baseline / folder / name, candidate / folder / name
            require(regenerated.is_file(), "Missing regenerated asset: " + str(regenerated))
            before, after = printed_numbers(reference), printed_numbers(regenerated)
            require(before and after, "No extracted numeric content: " + name)
            checks.append({"file": folder + "/" + name, "status": "PASS" if before == after else "DIFFERENCES",
                           "reference_sha256": digest(reference), "regenerated_sha256": digest(regenerated),
                           "check": "printed_numeric_sequence"})
    passed = all(r["status"] == "PASS" for r in checks)
    return {"status": "CURRENT_REPLAY_CONSISTENCY_PASS" if passed else "CURRENT_REPLAY_DIFFERENCES",
            "baseline": verified, "checks": checks,
            "render_receipt_sha256": digest(candidate / "CURRENT_RENDER_RECEIPT.json"),
            "scope": "Re-derived plot inputs and recomputed table/figure printed numbers from adopted run records",
            "independent_retraining_verified": False, "visual_layout_review": "SEPARATE_REQUIRED_REVIEW"}, 0 if passed else 2


def write_report(report, output, baseline):
    if output:
        output = output.resolve()
        require(not output.is_relative_to(baseline.resolve()), "Reports must not modify the adopted baseline")
        output.parent.mkdir(parents=True, exist_ok=True)
        require(not output.exists(), "Refusing to overwrite an existing report: " + str(output))
        with output.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False, allow_nan=False)
            stream.write("\n")
    print(json.dumps(report, ensure_ascii=False, allow_nan=False))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--mode", choices=("baseline", "replay", "run"), default="baseline")
    parser.add_argument("--candidate-dir", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    baseline = (args.baseline or args.root / "results/current").resolve()
    try:
        if args.mode == "baseline":
            require(args.candidate_dir is None, "baseline mode takes no candidate directory")
            _, report = validate_baseline(baseline)
            code = 0
        else:
            require(args.candidate_dir is not None, "A candidate directory is required")
            report, code = (compare_replay if args.mode == "replay" else compare_run)(baseline, args.candidate_dir)
        write_report(report, args.output, baseline)
        return code
    except Exception as exc:
        print(json.dumps({"status": "CURRENT_VALIDATION_FAILED_CLOSED", "error": str(exc)}, ensure_ascii=False))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
