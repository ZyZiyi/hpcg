#!/usr/bin/env python3
"""Parse HPCG 3.1 flat report files (key1::key2=value), verify V&V, and summarize CSVs."""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, Dict, List


RAW_CSV_COLUMNS = [
    "timestamp",
    "variant",
    "git_commit",
    "nx",
    "ny",
    "nz",
    "runtime_arg_sec",
    "threads",
    "repeat",
    "wall_sec",
    "nrow",
    "nnz",
    "k_avg",
    "opt_iters_per_set",
    "total_opt_iters",
    "cg_sets",
    "spmv_calls",
    "time_total_s",
    "time_spmv_s",
    "time_mg_s",
    "time_ddot_s",
    "time_waxpby_s",
    "time_opt_s",
    "spmv_ms_per_call",
    "gflops_spmv_raw",
    "gflops_total_raw",
    "gflops_final",
    "bw_cg_total_raw_gbs",
    "spmv_bw_csr64_gbs",
    "spmv_bw_csr32_gbs",
    "spmv_bw_hpcg_gbs",
    "spmv_ai_csr64",
    "spmv_ai_csr32",
    "is_spmv_optimized",
    "vv_spectral",
    "vv_symmetry",
    "vv_iter_count",
    "vv_repro",
    "valid_run",
    "report_file",
]


def parse_report(report_path: Path) -> Dict[str, Any]:
    kv: Dict[str, str] = {}
    with report_path.open("r", encoding="utf-8", errors="replace") as f:
        for raw_line in f:
            line = raw_line.strip()
            if "=" not in line:
                continue
            key, val = line.split("=", 1)
            kv[key.strip()] = val.strip()

    def get_float(key: str, default: float = float("nan")) -> float:
        val = kv.get(key)
        if val is None or val == "":
            return default
        return float(val)

    def get_int(key: str, default: int = 0) -> int:
        val = kv.get(key)
        if val is None or val == "":
            return default
        return int(float(val))

    def find_prefix_key(prefix: str, suffix: str) -> str:
        for k, v in kv.items():
            if k.startswith(prefix) and k.endswith(suffix):
                return v
        return "MISSING"

    vv_spectral = kv.get("Spectral Convergence Tests::Result", "MISSING")
    vv_symmetry = find_prefix_key("Departure from Symmetry", "::Result")
    vv_iter_count = kv.get("Iteration Count Information::Result", "MISSING")
    vv_repro = kv.get("Reproducibility Information::Result", "MISSING")

    final_valid_key = "Final Summary::HPCG result is VALID with a GFLOP/s rating of"
    gflops_final = get_float(final_valid_key)

    valid_run = (
        vv_spectral == "PASSED"
        and vv_symmetry == "PASSED"
        and vv_iter_count == "PASSED"
        and vv_repro == "PASSED"
        and math.isfinite(gflops_final)
        and gflops_final > 0
    )

    nx = get_int("Global Problem Dimensions::Global nx")
    ny = get_int("Global Problem Dimensions::Global ny")
    nz = get_int("Global Problem Dimensions::Global nz")
    threads = get_int("Machine Summary::Threads per processes")
    nrow = get_int("Linear System Information::Number of Equations")
    nnz = get_int("Linear System Information::Number of Nonzero Terms")

    opt_iters_per_set = get_int("Iteration Count Information::Optimized CG iterations per set")
    total_opt_iters = get_int("Iteration Count Information::Total number of optimized iterations")
    cg_sets = (total_opt_iters // opt_iters_per_set) if opt_iters_per_set > 0 else 0
    # CG.cpp calls ComputeSPMV once in preamble per CG set + once per CG iteration
    spmv_calls = total_opt_iters + cg_sets

    time_total_s = get_float("Benchmark Time Summary::Total")
    time_spmv_s = get_float("Benchmark Time Summary::SpMV")
    time_mg_s = get_float("Benchmark Time Summary::MG")
    time_ddot_s = get_float("Benchmark Time Summary::DDOT")
    time_waxpby_s = get_float("Benchmark Time Summary::WAXPBY")
    time_opt_s = get_float("Benchmark Time Summary::Optimization phase")

    gflops_spmv_raw = get_float("GFLOP/s Summary::Raw SpMV")
    gflops_total_raw = get_float("GFLOP/s Summary::Raw Total")
    bw_cg_total_raw_gbs = get_float("GB/s Summary::Raw Total B/W")

    # A truncated report can retain all four banners but lack usable timings.
    valid_run = (
        valid_run
        and min(nx, ny, nz, threads, nrow, nnz, opt_iters_per_set, cg_sets) > 0
        and total_opt_iters == cg_sets * opt_iters_per_set
        and all(math.isfinite(v) and v > 0 for v in (time_total_s, time_spmv_s, gflops_spmv_raw))
    )

    k_avg = (nnz / nrow) if nrow > 0 else float("nan")
    spmv_ms_per_call = (time_spmv_s * 1000.0 / spmv_calls) if spmv_calls > 0 else float("nan")

    # Unified SI GB/s (10^9 B/s) effective bandwidth models
    bytes_csr64 = 12.0 * nnz + 24.0 * nrow
    bytes_csr32 = 12.0 * nnz + 20.0 * nrow
    bytes_hpcg = 12.0 * nnz + 16.0 * nrow

    if time_spmv_s > 0 and spmv_calls > 0:
        spmv_bw_csr64_gbs = (spmv_calls * bytes_csr64) / (time_spmv_s * 1e9)
        spmv_bw_csr32_gbs = (spmv_calls * bytes_csr32) / (time_spmv_s * 1e9)
        spmv_bw_hpcg_gbs = (spmv_calls * bytes_hpcg) / (time_spmv_s * 1e9)
    else:
        spmv_bw_csr64_gbs = float("nan")
        spmv_bw_csr32_gbs = float("nan")
        spmv_bw_hpcg_gbs = float("nan")

    spmv_ai_csr64 = (2.0 * nnz / bytes_csr64) if bytes_csr64 > 0 else float("nan")
    spmv_ai_csr32 = (2.0 * nnz / bytes_csr32) if bytes_csr32 > 0 else float("nan")

    is_spmv_optimized = "Final Summary::Reference version of ComputeSPMV used" not in kv

    return {
        "nx": nx,
        "ny": ny,
        "nz": nz,
        "threads": threads,
        "nrow": nrow,
        "nnz": nnz,
        "k_avg": round(k_avg, 4),
        "opt_iters_per_set": opt_iters_per_set,
        "total_opt_iters": total_opt_iters,
        "cg_sets": cg_sets,
        "spmv_calls": spmv_calls,
        "time_total_s": time_total_s,
        "time_spmv_s": time_spmv_s,
        "time_mg_s": time_mg_s,
        "time_ddot_s": time_ddot_s,
        "time_waxpby_s": time_waxpby_s,
        "time_opt_s": time_opt_s,
        "spmv_ms_per_call": round(spmv_ms_per_call, 4),
        "gflops_spmv_raw": gflops_spmv_raw,
        "gflops_total_raw": gflops_total_raw,
        "gflops_final": gflops_final,
        "bw_cg_total_raw_gbs": bw_cg_total_raw_gbs,
        "spmv_bw_csr64_gbs": round(spmv_bw_csr64_gbs, 4),
        "spmv_bw_csr32_gbs": round(spmv_bw_csr32_gbs, 4),
        "spmv_bw_hpcg_gbs": round(spmv_bw_hpcg_gbs, 4),
        "spmv_ai_csr64": round(spmv_ai_csr64, 6),
        "spmv_ai_csr32": round(spmv_ai_csr32, 6),
        "is_spmv_optimized": is_spmv_optimized,
        "vv_spectral": vv_spectral,
        "vv_symmetry": vv_symmetry,
        "vv_iter_count": vv_iter_count,
        "vv_repro": vv_repro,
        "valid_run": valid_run,
        "report_file": report_path.name,
    }


def append_csv(csv_path: Path, row: Dict[str, Any]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    file_exists = csv_path.exists() and csv_path.stat().st_size > 0
    with csv_path.open("a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=RAW_CSV_COLUMNS)
        if not file_exists:
            writer.writeheader()
        writer.writerow({col: row.get(col, "") for col in RAW_CSV_COLUMNS})


def summarize_csv(
    raw_csv: Path,
    out_summary: Path,
    baseline_variant: str,
    baseline_threads: int,
) -> None:
    groups: Dict[tuple, List[Dict[str, str]]] = {}
    with raw_csv.open("r", newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            key = (
                r["variant"],
                int(r["nx"]),
                int(r["ny"]),
                int(r["nz"]),
                int(r["runtime_arg_sec"]),
                int(r["threads"]),
            )
            groups.setdefault(key, []).append(r)

    if not groups or any(r["valid_run"].lower() != "true" for group in groups.values() for r in group):
        raise ValueError(f"Cannot summarize an empty or failed V&V run set: {raw_csv}")

    def stats(vals: List[float]) -> Dict[str, float]:
        med = statistics.median(vals)
        mean = statistics.fmean(vals)
        std = statistics.stdev(vals) if len(vals) > 1 else 0.0
        cv_pct = (std / mean * 100.0) if mean > 0 else 0.0
        return {
            "median": med,
            "min": min(vals),
            "max": max(vals),
            "mean": mean,
            "std": std,
            "cv_pct": cv_pct,
        }

    # Find baseline median SpMV GFLOP/s per (nx, ny, nz, runtime_arg_sec)
    baselines: Dict[tuple, float] = {}
    for key, rows in groups.items():
        variant, nx, ny, nz, rt, threads = key
        if variant == baseline_variant and threads == baseline_threads:
            gflops_vals = [float(x["gflops_spmv_raw"]) for x in rows]
            baselines[(nx, ny, nz, rt)] = statistics.median(gflops_vals)

    summary_cols = [
        "variant",
        "grid",
        "runtime_arg_sec",
        "threads",
        "repeats",
        "all_valid",
        "spmv_gflops_median",
        "spmv_gflops_min",
        "spmv_gflops_max",
        "spmv_gflops_std",
        "spmv_gflops_cv_pct",
        "spmv_ms_median",
        "spmv_bw_csr64_median_gbs",
        "spmv_bw_csr32_median_gbs",
        "spmv_bw_hpcg_median_gbs",
        "spmv_ai_csr64",
        "spmv_ai_csr32",
        "speedup_vs_baseline",
        "hpcg_final_gflops_median",
    ]

    summary_rows: List[Dict[str, Any]] = []
    for key in sorted(groups.keys(), key=lambda x: (x[0], x[1], x[2], x[3], x[4], x[5])):
        variant, nx, ny, nz, rt, threads = key
        rows = groups[key]
        gf = stats([float(x["gflops_spmv_raw"]) for x in rows])
        ms = stats([float(x["spmv_ms_per_call"]) for x in rows])
        bw64 = stats([float(x["spmv_bw_csr64_gbs"]) for x in rows])
        bw32 = stats([float(x["spmv_bw_csr32_gbs"]) for x in rows])
        bwh = stats([float(x["spmv_bw_hpcg_gbs"]) for x in rows])
        final_gf = stats([float(x["gflops_final"]) for x in rows])
        all_valid = all(x["valid_run"].lower() == "true" for x in rows)

        base = baselines.get((nx, ny, nz, rt))
        speedup = (gf["median"] / base) if (base and base > 0) else float("nan")

        summary_rows.append(
            {
                "variant": variant,
                "grid": f"{nx}x{ny}x{nz}",
                "runtime_arg_sec": rt,
                "threads": threads,
                "repeats": len(rows),
                "all_valid": all_valid,
                "spmv_gflops_median": round(gf["median"], 4),
                "spmv_gflops_min": round(gf["min"], 4),
                "spmv_gflops_max": round(gf["max"], 4),
                "spmv_gflops_std": round(gf["std"], 4),
                "spmv_gflops_cv_pct": round(gf["cv_pct"], 2),
                "spmv_ms_median": round(ms["median"], 4),
                "spmv_bw_csr64_median_gbs": round(bw64["median"], 4),
                "spmv_bw_csr32_median_gbs": round(bw32["median"], 4),
                "spmv_bw_hpcg_median_gbs": round(bwh["median"], 4),
                "spmv_ai_csr64": round(float(rows[0]["spmv_ai_csr64"]), 6),
                "spmv_ai_csr32": round(float(rows[0]["spmv_ai_csr32"]), 6),
                "speedup_vs_baseline": "" if math.isnan(speedup) else round(speedup, 3),
                "hpcg_final_gflops_median": round(final_gf["median"], 4),
            }
        )

    out_summary.parent.mkdir(parents=True, exist_ok=True)
    with out_summary.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=summary_cols)
        writer.writeheader()
        writer.writerows(summary_rows)

    print("\n=== Aggregated HPCG SpMV Summary ===")
    header = (
        f"{'Variant':<16} {'Threads':>7} {'N':>3} {'Valid':>6} "
        f"{'SpMV GFLOP/s':>13} {'CV%':>6} {'ms/call':>9} "
        f"{'BW(CSR64) GB/s':>15} {'Speedup':>8}"
    )
    print(header)
    print("-" * len(header))
    for r in summary_rows:
        sp = f"{r['speedup_vs_baseline']}x" if r["speedup_vs_baseline"] != "" else "-"
        print(
            f"{r['variant']:<16} {r['threads']:>7} {r['repeats']:>3} {str(r['all_valid']):>6} "
            f"{r['spmv_gflops_median']:>13.4f} {r['spmv_gflops_cv_pct']:>6.2f} "
            f"{r['spmv_ms_median']:>9.4f} {r['spmv_bw_csr64_median_gbs']:>15.4f} {sp:>8}"
        )


def main() -> int:
    parser = argparse.ArgumentParser(description="HPCG 3.1 report parser and CSV aggregator.")
    parser.add_argument("--report", type=Path, help="Path to HPCG-Benchmark_3.1_*.txt")
    parser.add_argument("--check-vv", action="store_true", help="Exit non-zero if any of the 4 V&V checks fail")
    parser.add_argument("--expect-threads", type=int, help="Check the reported OpenMP team size")
    parser.add_argument("--expect-grid", nargs=3, type=int, metavar=("NX", "NY", "NZ"))
    parser.add_argument("--json", action="store_true", help="Print parsed result as JSON")
    parser.add_argument("--append-csv", type=Path, help="Append parsed metrics row to CSV")
    parser.add_argument("--timestamp", default="")
    parser.add_argument("--variant", default="v0_ref")
    parser.add_argument("--git-commit", default="")
    parser.add_argument("--runtime-arg", type=int, default=0)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--wall-sec", type=float, default=0.0)
    parser.add_argument("--summarize-csv", type=Path, help="Read raw CSV and write summary CSV")
    parser.add_argument("--out-summary", type=Path, help="Output path for summary CSV")
    parser.add_argument("--baseline-variant", default="v0_ref")
    parser.add_argument("--baseline-threads", type=int, default=1)

    args = parser.parse_args()

    if args.summarize_csv:
        if not args.out_summary:
            parser.error("--out-summary is required with --summarize-csv")
        summarize_csv(
            args.summarize_csv,
            args.out_summary,
            args.baseline_variant,
            args.baseline_threads,
        )
        return 0

    if not args.report:
        parser.error("Provide --report or --summarize-csv")

    data = parse_report(args.report)
    if args.expect_threads is not None and data["threads"] != args.expect_threads:
        parser.error(f"expected {args.expect_threads} threads, got {data['threads']}")
    if args.expect_grid is not None and [data[k] for k in ("nx", "ny", "nz")] != args.expect_grid:
        parser.error(f"reported grid differs from {args.expect_grid}")
    data.update(
        {
            "timestamp": args.timestamp,
            "variant": args.variant,
            "git_commit": args.git_commit,
            "runtime_arg_sec": args.runtime_arg,
            "repeat": args.repeat,
            "wall_sec": round(args.wall_sec, 3),
        }
    )

    if args.json:
        print(json.dumps(data, indent=2))
    else:
        print(
            f"[HPCG] grid={data['nx']}x{data['ny']}x{data['nz']} threads={data['threads']} "
            f"valid={data['valid_run']} (spec={data['vv_spectral']}, sym={data['vv_symmetry']}, "
            f"iter={data['vv_iter_count']}, repro={data['vv_repro']}) | "
            f"SpMV={data['gflops_spmv_raw']:.4f} GFLOP/s, {data['spmv_ms_per_call']:.3f} ms/call, "
            f"BW(CSR64)={data['spmv_bw_csr64_gbs']:.2f} GB/s"
        )

    if args.check_vv and not data["valid_run"]:
        print("ERROR: HPCG V&V verification FAILED! Row NOT appended to CSV.", file=sys.stderr)
        return 2

    if args.append_csv:
        append_csv(args.append_csv, data)
    return 0


if __name__ == "__main__":
    sys.exit(main())
