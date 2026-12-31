#!/usr/bin/env python3
"""
Generate all publication-grade Step 2 & Step 3 figures (300 DPI) for the SpMV/CSR
Computer Architecture project report.

Pure stdlib (csv, json, math, pathlib) + numpy + matplotlib (zero pandas dependency).
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np


def configure_style() -> None:
    plt.rcParams.update({
        "font.sans-serif": ["Microsoft YaHei", "SimHei", "DejaVu Sans", "Arial"],
        "axes.unicode_minus": False,
        "figure.dpi": 300,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
        "axes.grid": True,
        "grid.alpha": 0.28,
        "grid.linestyle": "--",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.labelsize": 10.5,
        "axes.titlesize": 11.5,
        "legend.fontsize": 8.8,
        "xtick.labelsize": 9.2,
        "ytick.labelsize": 9.2,
    })


def load_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError(f"Empty CSV: {path}")
    for i, row in enumerate(rows, 2):
        if "kernel" in row and row.get("verified") != "1":
            raise ValueError(f"Unverified SpMV result: {path}:{i}")
        if "variant" in row and (row.get("all_valid") != "True" or row.get("grid") != "104x104x104"):
            raise ValueError(f"Expected valid 104^3 results: {path}:{i}")
        if "max_rel_err" in row and not (0 <= float(row["max_rel_err"]) < 1e-12):
            raise ValueError(f"Failed numerical check: {path}:{i}")
    return rows


def fval(row: Dict[str, str], key: str) -> float:
    return float(row[key])


def ival(row: Dict[str, str], key: str) -> int:
    return int(float(row[key]))


# ---------------------------------------------------------------------------
# Figure 4-1: Step 2 HPCG Progressive Optimization + 8P+8E Pinning Ablation
# ---------------------------------------------------------------------------
def plot_fig4_1(step2_dir: Path, pin_dir: Path, stream_levels: List[Dict[str, str]], out_path: Path) -> None:
    s2 = load_csv(step2_dir / "summary.csv")
    pin = load_csv(pin_dir / "summary.csv")

    dram_rfo = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "DRAM_384M" and ival(r, "threads") == 16)
    dram_nt = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "DRAM_384M_NT" and ival(r, "threads") == 16)

    def get_s2(var: str, t: int) -> Dict[str, str]:
        return next(r for r in s2 if r["variant"] == var and ival(r, "threads") == t)

    def get_pin(var: str, t: int) -> Dict[str, str]:
        return next(r for r in pin if r["variant"] == var and ival(r, "threads") == t)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2), gridspec_kw={"width_ratios": [1.32, 1.0]})

    # Left panel: Progressive HPCG SpMV optimization (Bandwidth & Speedup)
    order = [
        ("v0_ref", 1, "v0_ref\n1T"),
        ("v0_ref", 8, "v0_ref\n8T"),
        ("v0_ref", 16, "v0_ref\n16T"),
        ("v0_ref", 24, "v0_ref\n24T"),
        ("v1_csr", 1, "v1_csr\n1T"),
        ("v2_csr_simd", 1, "v2_simd\n1T"),
        ("v3_csr_omp_static", 8, "v3_stat\n8T"),
        ("v3_csr_omp_static", 16, "v3_stat\n16T"),
        ("v3_csr_omp_static", 24, "v3_stat\n24T"),
        ("v4_csr_omp_bal", 8, "v4_bal\n8T"),
        ("v4_csr_omp_bal", 16, "v4_bal\n16T"),
        ("v4_csr_omp_bal", 24, "v4_bal\n24T"),
    ]
    colors_map = {
        "v0_ref": "#7f8c8d",
        "v1_csr": "#3498db",
        "v2_csr_simd": "#2ecc71",
        "v3_csr_omp_static": "#f39c12",
        "v4_csr_omp_bal": "#e74c3c",
    }

    base_gf = fval(get_s2("v0_ref", 1), "spmv_gflops_median")
    x = np.arange(len(order))
    bws = [fval(get_s2(v, t), "spmv_bw_csr64_median_gbs") for v, t, _ in order]
    gfs = [fval(get_s2(v, t), "spmv_gflops_median") for v, t, _ in order]
    spds = [g / base_gf for g in gfs]
    cols = [colors_map[v] for v, _, _ in order]

    bars = ax1.bar(x, bws, color=cols, width=0.66, edgecolor="#222222", linewidth=0.6, zorder=3)
    ax1.axhline(89.6, color="#34495e", linestyle=":", linewidth=1.2, zorder=2, label="DDR5-5600 理论峰值 (89.6 GB/s)")
    ax1.axhline(dram_nt, color="#8e44ad", linestyle="--", linewidth=1.3, zorder=2, label=f"STREAM 变体 无RFO 16T ({dram_nt:.1f} GB/s)")
    ax1.axhline(dram_rfo, color="#16a085", linestyle="-.", linewidth=1.2, zorder=2, label=f"STREAM 变体 标准 16T ({dram_rfo:.1f} GB/s)")

    label_box = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="none", alpha=0.98)
    for bar, bw, spd in zip(bars, bws, spds):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            bw + 1.3,
            f"{bw:.1f}\n({spd:.2f}×)",
            ha="center",
            va="bottom",
            fontsize=7.1,
            fontweight="bold" if bw > 66.0 else "normal",
            color="#c0392b" if bw > 66.0 else "#222222",
            zorder=6,
            bbox=label_box,
        )

    ax1.set_xticks(x)
    ax1.set_xticklabels([lbl for _, _, lbl in order], fontsize=8.0)
    ax1.set_ylabel("SpMV 有效带宽 CSR64 (GB/s)")
    ax1.set_ylim(0, 102)
    ax1.set_title("(a) HPCG (104³) 分阶段优化效果与加速比 (相对 v0_ref_1T)")
    ax1.legend(loc="upper left", framealpha=0.94, fontsize=7.9)

    # Right panel: 8P+8E Win32 Pinning Ablation
    groups = [
        ("pcore_phys\n8T (8P)", get_pin("v3_pin_pcore_phys", 8), get_pin("v4_pin_pcore_phys", 8)),
        ("pcore_phys\n16T (8P+8E)", get_pin("v3_pin_pcore_phys", 16), get_pin("v4_pin_pcore_phys", 16)),
        ("pcore_phys\n24T (全核)", get_pin("v3_pin_pcore_phys", 24), get_pin("v4_pin_pcore_phys", 24)),
        ("pcore_smt\n16T (8P×2)*", get_pin("v3_pin_pcore_smt", 16), get_pin("v4_pin_pcore_smt", 16)),
        ("none (OS调度)\n16T 最佳", get_s2("v3_csr_omp_static", 16), get_s2("v4_csr_omp_bal", 16)),
    ]
    xg = np.arange(len(groups))
    w = 0.35
    v3_bws = [fval(g[1], "spmv_bw_csr64_median_gbs") for g in groups]
    v4_bws = [fval(g[2], "spmv_bw_csr64_median_gbs") for g in groups]

    b3 = ax2.bar(xg - w / 2, v3_bws, width=w, color="#f39c12", edgecolor="#222222", linewidth=0.6, label="v3_omp_static (均匀行静态)", zorder=3)
    b4 = ax2.bar(xg + w / 2, v4_bws, width=w, color="#e74c3c", edgecolor="#222222", linewidth=0.6, label="v4_omp_bal (等NNZ动态, K=8)", zorder=3)

    for i, (r3, r4) in enumerate(zip(v3_bws, v4_bws)):
        gain = (r4 / r3 - 1.0) * 100.0
        ax2.text(xg[i] - w / 2, r3 + 1.0, f"{r3:.1f}", ha="center", va="bottom",
                 fontsize=7.6, bbox=label_box, zorder=6)
        ax2.text(xg[i] + w / 2, r4 + 1.0, f"{r4:.1f}", ha="center", va="bottom",
                 fontsize=7.6, fontweight="bold", bbox=label_box, zorder=6)
        top_y = max(r3, r4) + 5.2
        if abs(top_y - dram_nt) < 1.6:
            top_y = dram_nt + 1.6
        ax2.text(
            xg[i],
            top_y,
            f"+{gain:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8.1,
            fontweight="bold",
            color="#c0392b" if gain > 25.0 else "#2c3e50",
            bbox=label_box,
            zorder=6,
        )

    ax2.axhline(dram_nt, color="#8e44ad", linestyle="--", linewidth=1.1, alpha=0.8, zorder=2)
    ax2.set_xticks(xg)
    ax2.set_xticklabels([g[0] for g in groups], fontsize=8.3)
    ax2.set_ylabel("SpMV 有效带宽 CSR64 (GB/s)")
    ax2.set_ylim(0, 92)
    ax2.set_title("(b) 8P+8E 异构核硬绑核与负载均衡消融 (*含MG频差)")
    ax2.legend(loc="upper center", ncol=2, framealpha=0.92, fontsize=8.0)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4-2: Multi-Sparsity Bandwidth (Banded vs Random) + Working-Set Sweep
# ---------------------------------------------------------------------------
def plot_fig4_2(
    sparsity: List[Dict[str, str]],
    ws_sweep: List[Dict[str, str]],
    stream_levels: List[Dict[str, str]],
    stream_sweep: List[Dict[str, str]],
    out_path: Path,
) -> None:
    dram_rfo = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "DRAM_384M" and ival(r, "threads") == 16)
    dram_nt = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "DRAM_384M_NT" and ival(r, "threads") == 16)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.7))

    # Left panel: Sparsity sweep k = 4..512
    def extract_sp(pat: str, t: int, kern: str) -> Tuple[List[float], List[float]]:
        pts = [(fval(r, "k_avg"), fval(r, "bw_csr64_gbs")) for r in sparsity
               if r["pattern"] == pat and ival(r, "threads") == t and r["kernel"] == kern]
        pts.sort(key=lambda z: z[0])
        return [p[0] for p in pts], [p[1] for p in pts]

    ks_b4, bw_b4 = extract_sp("banded", 16, "v4_omp_nnz_dyn")
    ks_bs, bw_bs = extract_sp("banded", 16, "v5_sell4_static")
    ks_r4, bw_r4 = extract_sp("random", 16, "v4_omp_nnz_dyn")
    ks_b2, bw_b2 = extract_sp("banded", 1, "v2_avx2")
    ks_r2, bw_r2 = extract_sp("random", 1, "v2_avx2")

    ax1.plot(ks_b4, bw_b4, "-o", color="#e74c3c", linewidth=2.1, markersize=5.8, label="Banded 16T (v4_nnz_dyn)")
    ax1.plot(ks_bs, bw_bs, "--^", color="#9b59b6", linewidth=1.6, markersize=5.2, label="Banded 16T (v5_SELL-4)")
    ax1.plot(ks_r4, bw_r4, "-s", color="#2980b9", linewidth=2.1, markersize=5.8, label="Random 16T (v4_nnz_dyn)")
    ax1.plot(ks_b2, bw_b2, ":o", color="#e67e22", linewidth=1.6, markersize=4.6, label="Banded 1T (v2_avx2)")
    ax1.plot(ks_r2, bw_r2, ":s", color="#16a085", linewidth=1.6, markersize=4.6, label="Random 1T (v2_avx2)")

    ax1.axhline(dram_nt, color="#8e44ad", linestyle="--", linewidth=1.2, alpha=0.85, label=f"STREAM 变体 无RFO 16T ({dram_nt:.1f})")
    ax1.axhline(dram_rfo, color="#7f8c8d", linestyle="-.", linewidth=1.1, alpha=0.85, label=f"STREAM 变体 标准 16T ({dram_rfo:.1f})")

    band = dict(zip(ks_b4, bw_b4))
    random = dict(zip(ks_r4, bw_r4))
    sell = dict(zip(ks_bs, bw_bs))
    # Annotate x-vector cache residency transitions (nnz=20M -> x = 8 * 20M / k)
    ax1.axvline(16, color="#2980b9", linestyle=":", linewidth=1.0, alpha=0.55)
    ax1.text(16.8, 48.0, "x=10 MB\n(<30MB L3)", fontsize=7.8, color="#1f618d",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    ax1.axvline(128, color="#2980b9", linestyle=":", linewidth=1.0, alpha=0.55)
    ax1.text(136, 40.0, f"x=1.25 MB (入 L2)\nRandom 恢复至 {random[128] / band[128]:.1%}", fontsize=7.8, color="#1f618d",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    ax1.annotate(f"SELL-4 短行无规约\n{sell[4]:.1f} GB/s ({sell[4] / band[4] - 1:+.1%})", xy=(4, round(sell[4], 2)), xytext=(6.2, 76.5),
                 arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.0), fontsize=7.9, color="#6c3483")
    ax1.annotate(f"x=40 MB > L3\n8× 缓存行浪费 ({random[4]:.1f} GB/s)", xy=(4, random[4]), xytext=(6.0, 9.0),
                 arrowprops=dict(arrowstyle="->", color="#2980b9", lw=1.0), fontsize=7.8, color="#1f618d",
                 bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))

    ax1.set_xscale("log", base=2)
    ax1.set_xticks([4, 8, 16, 27, 64, 128, 256, 512])
    ax1.get_xaxis().set_major_formatter(mticker.ScalarFormatter())
    ax1.set_xlabel("平均每行非零元数 $\\bar{k}$ (固定 nnz ≈ 20M, 总工作集 241–360 MB >> L3)")
    ax1.set_ylabel("有效带宽 CSR64 (GB/s)")
    ax1.set_ylim(0, 88)
    ax1.set_title("(a) 不同稀疏度下的有效带宽：带状局部 vs 随机访存")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.6, framealpha=0.94, ncol=2)

    # Right panel: Working-Set Cache-Hierarchy Transition (L2 -> L3 -> DRAM)
    def extract_ws(pat: str, t: int, kern: str) -> Tuple[List[float], List[float]]:
        pts = [(fval(r, "working_set_mb"), fval(r, "bw_csr64_gbs")) for r in ws_sweep
               if r["pattern"] == pat and ival(r, "threads") == t and r["kernel"] == kern]
        pts.sort(key=lambda z: z[0])
        return [p[0] for p in pts], [p[1] for p in pts]

    ws_st16_x = [fval(r, "working_set_mb") for r in stream_sweep if ival(r, "threads") == 16]
    ws_st16_y = [fval(r, "bw_median_gbs") for r in stream_sweep if ival(r, "threads") == 16]
    ws_b16_x, ws_b16_y = extract_ws("banded", 16, "v4_omp_nnz_dyn")
    ws_r16_x, ws_r16_y = extract_ws("random", 16, "v4_omp_nnz_dyn")
    ws_b1_x, ws_b1_y = extract_ws("banded", 1, "v2_avx2")
    ws_r1_x, ws_r1_y = extract_ws("random", 1, "v2_avx2")

    ax2.plot(ws_st16_x, ws_st16_y, "--d", color="#8e44ad", linewidth=1.6, markersize=4.5, alpha=0.85, label="STREAM Triad 变体 16T (无逐轮屏障)")
    ax2.plot(ws_b16_x, ws_b16_y, "-o", color="#e74c3c", linewidth=2.1, markersize=5.5, label="SpMV Banded 16T (v4)")
    ax2.plot(ws_r16_x, ws_r16_y, "-s", color="#2980b9", linewidth=2.0, markersize=5.2, label="SpMV Random 16T (v4)")
    ax2.plot(ws_b1_x, ws_b1_y, ":o", color="#e67e22", linewidth=1.5, markersize=4.2, label="SpMV Banded 1T (v2)")
    ax2.plot(ws_r1_x, ws_r1_y, ":s", color="#16a085", linewidth=1.5, markersize=4.2, label="SpMV Random 1T (v2)")

    ax2.axvspan(0.1, 24.0, color="#d6eaf8", alpha=0.22)
    ax2.axvspan(24.0, 30.0, color="#fcf3cf", alpha=0.35)
    ax2.axvline(24.0, color="#2980b9", linestyle="--", linewidth=1.0, alpha=0.7)
    ax2.axvline(30.0, color="#d35400", linestyle="--", linewidth=1.1, alpha=0.8)
    ax2.text(2.4, 1550, "L2 聚合 24 MB", fontsize=8.0, color="#1f618d", ha="center", va="center",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    ax2.text(33.5, 1150, "L3 = 30 MB\n→ DRAM 断崖", fontsize=8.0, color="#a04000", ha="left", va="top",
             bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.82))
    ax2.annotate("小工作集受\nwinpthreads\n屏障支配", xy=(0.52, 4.55), xytext=(0.14, 15),
                 arrowprops=dict(arrowstyle="->", color="#7f8c8d", lw=0.9), fontsize=7.5, color="#555555",
                 bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.82))

    ax2.set_xscale("log")
    ax2.set_yscale("log")
    ax2.set_xlim(0.1, 520)
    ax2.set_ylim(0.9, 2400)
    ax2.set_xlabel("矩阵/数组工作集大小 (MB, 对数坐标)")
    ax2.set_ylabel("有效带宽 (GB/s, 对数坐标)")
    ax2.set_title("(b) 工作集跨越缓存层次 (L2 → L3 → DRAM) 带宽跃迁")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.17), fontsize=7.6, framealpha=0.94, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4-3: Hybrid 8P+8E Thread Scaling + Power-Law & SuiteSparse Load Balancing
# ---------------------------------------------------------------------------
def plot_fig4_3(
    scaling: List[Dict[str, str]],
    powerlaw: List[Dict[str, str]],
    mtx: List[Dict[str, str]],
    stream_levels: List[Dict[str, str]],
    out_path: Path,
) -> None:
    dram_nt = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "DRAM_384M_NT" and ival(r, "threads") == 16)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 5.2), gridspec_kw={"width_ratios": [1.0, 1.28]})

    # Left panel: Hybrid 8P+8E Thread Scaling
    def extract_sc(aff: str, pin: str, kern: str) -> Tuple[List[int], List[float]]:
        aff_norm = aff.lower()
        pts = [(ival(r, "threads"), fval(r, "bw_csr64_gbs")) for r in scaling
               if r["affinity_hex"].lower() == aff_norm and r["pin_policy"] == pin and r["kernel"] == kern]
        pts.sort(key=lambda z: z[0])
        return [p[0] for p in pts], [p[1] for p in pts]

    # Combine 1T P-core (0xFFFF) with Hybrid (0xFFFFFF) for continuous Hybrid curve
    t_h_v4, bw_h_v4 = extract_sc("0xffffff", "none", "v4_omp_nnz_dyn")
    t_h_v3, bw_h_v3 = extract_sc("0xffffff", "none", "v3_omp_static")
    t1_v4 = next(fval(r, "bw_csr64_gbs") for r in scaling if ival(r, "threads") == 1 and r["affinity_hex"].lower() == "0xffff" and r["kernel"] == "v4_omp_nnz_dyn")
    t1_v3 = next(fval(r, "bw_csr64_gbs") for r in scaling if ival(r, "threads") == 1 and r["affinity_hex"].lower() == "0xffff" and r["kernel"] == "v3_omp_static")

    t_p_v4, bw_p_v4 = extract_sc("0xffff", "none", "v4_omp_nnz_dyn")
    t_p_v3, bw_p_v3 = extract_sc("0xffff", "none", "v3_omp_static")
    t_e_v4, bw_e_v4 = extract_sc("0xff0000", "none", "v4_omp_nnz_dyn")

    pin16_v3 = next(fval(r, "bw_csr64_gbs") for r in scaling if ival(r, "threads") == 16 and r["pin_policy"] == "pcore_phys" and r["kernel"] == "v3_omp_static")
    pin16_v4 = next(fval(r, "bw_csr64_gbs") for r in scaling if ival(r, "threads") == 16 and r["pin_policy"] == "pcore_phys" and r["kernel"] == "v4_omp_nnz_dyn")

    ax1.plot([1] + t_h_v4, [t1_v4] + bw_h_v4, "-o", color="#e74c3c", linewidth=2.2, markersize=5.8, label="Hybrid 混合核 (v4_nnz_dyn)")
    ax1.plot([1] + t_h_v3, [t1_v3] + bw_h_v3, "--o", color="#f39c12", linewidth=1.7, markersize=5.0, label="Hybrid 混合核 (v3_static)")
    ax1.plot(t_p_v4, bw_p_v4, "-^", color="#2980b9", linewidth=1.8, markersize=5.5, label="仅 P 核 0x00FFFF (v4_nnz_dyn)")
    ax1.plot(t_e_v4, bw_e_v4, "-s", color="#16a085", linewidth=2.0, markersize=5.5, label="仅 E 核 0xFF0000 (v4_nnz_dyn)")

    # Plot 16T hard-pinned 8P+8E points
    ax1.scatter([16], [pin16_v3], color="#d35400", marker="X", s=85, zorder=5, label=f"硬绑 8P+8E 16T v3 ({pin16_v3:.1f})")
    ax1.scatter([16], [pin16_v4], color="#8e44ad", marker="D", s=65, zorder=5, label=f"硬绑 8P+8E 16T v4 ({pin16_v4:.1f}, {pin16_v4 / pin16_v3 - 1:+.0%})")
    ax1.annotate("", xy=(16, pin16_v4 - 1.2), xytext=(16, pin16_v3 + 1.2),
                 arrowprops=dict(arrowstyle="->", color="#8e44ad", lw=1.4))

    ax1.axhline(dram_nt, color="#8e44ad", linestyle=":", linewidth=1.2, alpha=0.8)
    ax1.text(23.5, dram_nt + 1.2, f"NT-STREAM {dram_nt:.1f}", ha="right", fontsize=7.8, color="#6c3483")
    e = dict(zip(t_e_v4, bw_e_v4))
    comparison = ">" if t1_v4 > e[8] else "≤"
    ax1.annotate(f"单 P 核 ({t1_v4:.1f} GB/s)\n= {t1_v4 / e[1]:.1f}× 单 E 核 ({e[1]:.1f})\n{comparison} 8 E 核总和 ({e[8]:.1f})!",
                 xy=(8, round(e[8], 2)), xytext=(9.2, 10.5),
                 arrowprops=dict(arrowstyle="->", color="#16a085", lw=1.1), fontsize=7.8, color="#0e6251",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#e8f8f5", ec="#16a085", lw=0.7))

    ax1.set_xticks([1, 2, 4, 8, 12, 16, 24])
    ax1.set_xlabel("OpenMP 线程数 (Banded k=27, 257.8 MB DRAM 驻留)")
    ax1.set_ylabel("有效带宽 CSR64 (GB/s)")
    ax1.set_ylim(0, 79)
    ax1.set_title("(a) i7-14650HX (8P+8E) 线程扩展与 P/E 核带宽鸿沟")
    ax1.legend(loc="lower right", fontsize=7.3, framealpha=0.92)

    # Right panel: Power-Law Synthetic & Real SuiteSparse Load Balancing
    def get_pl(mname: str, t: int, kern: str) -> float:
        return next(fval(r, "bw_csr64_gbs") for r in powerlaw if r["matrix_name"] == mname and ival(r, "threads") == t and r["kernel"] == kern)

    def get_mtx(mname: str, t: int, kern: str) -> float:
        return next(fval(r, "bw_csr64_gbs") for r in mtx if r["matrix_name"] == mname and ival(r, "threads") == t and r["kernel"] == kern)

    cases = [
        ("powerlaw\nskewed (16T)", [
            get_pl("powerlaw_skewed", 16, "v3_omp_static"),
            get_pl("powerlaw_skewed", 16, "v3b_omp_guided"),
            get_pl("powerlaw_skewed", 16, "v4a_omp_nnz_static"),
            get_pl("powerlaw_skewed", 16, "v4_omp_nnz_dyn"),
            math.nan,
        ]),
        ("powerlaw\nskewed (24T)", [
            get_pl("powerlaw_skewed", 24, "v3_omp_static"),
            get_pl("powerlaw_skewed", 24, "v3b_omp_guided"),
            get_pl("powerlaw_skewed", 24, "v4a_omp_nnz_static"),
            get_pl("powerlaw_skewed", 24, "v4_omp_nnz_dyn"),
            math.nan,
        ]),
        ("G3_circuit\n(16T, k=4.8)", [
            get_mtx("G3_circuit", 16, "v3_omp_static"),
            get_mtx("G3_circuit", 16, "v3b_omp_guided"),
            get_mtx("G3_circuit", 16, "v4a_omp_nnz_static"),
            get_mtx("G3_circuit", 16, "v4_omp_nnz_dyn"),
            get_mtx("G3_circuit", 16, "v5_sell4_dyn"),
        ]),
        ("pwtk FEM\n(16T, k=53.4)", [
            get_mtx("pwtk", 16, "v3_omp_static"),
            get_mtx("pwtk", 16, "v3b_omp_guided"),
            get_mtx("pwtk", 16, "v4a_omp_nnz_static"),
            get_mtx("pwtk", 16, "v4_omp_nnz_dyn"),
            get_mtx("pwtk", 16, "v5_sell4_dyn"),
        ]),
        ("wiki-Talk 图\n(24T, max=100k)", [
            get_mtx("wiki-Talk", 24, "v3_omp_static"),
            get_mtx("wiki-Talk", 24, "v3b_omp_guided"),
            get_mtx("wiki-Talk", 24, "v4a_omp_nnz_static"),
            get_mtx("wiki-Talk", 24, "v4_omp_nnz_dyn"),
            get_mtx("wiki-Talk", 24, "v5_sell4_dyn"),
        ]),
    ]

    sched_labels = ["v3_static", "v3b_guided", "v4a_nnz_stat", "v4_nnz_dyn", "v5_SELL-4_dyn"]
    sched_colors = ["#95a5a6", "#f39c12", "#3498db", "#e74c3c", "#9b59b6"]
    xc = np.arange(len(cases))
    bw_w = 0.16

    for s_idx in range(5):
        vals = [c[1][s_idx] for c in cases]
        plot_x = [xc[i] + (s_idx - 2.0) * bw_w for i, v in enumerate(vals) if not math.isnan(v)]
        plot_v = [v for v in vals if not math.isnan(v)]
        plot_ci = [i for i, v in enumerate(vals) if not math.isnan(v)]
        ax2.bar(plot_x, plot_v, width=bw_w, color=sched_colors[s_idx], edgecolor="#222222", linewidth=0.5, label=sched_labels[s_idx], zorder=3)
        for ci, bx, bv in zip(plot_ci, plot_x, plot_v):
            if s_idx in (0, 3, 4) and not (ci == 3 and s_idx == 4):
                ax2.text(bx, bv + 1.0, f"{bv:.1f}", ha="center", va="bottom", fontsize=6.7, rotation=90 if bv < 55 else 0, zorder=5)

    # Highlight key speedup callouts
    pl, pw, wiki = cases[0][1], cases[3][1], cases[4][1]
    sell_label = "SELL-4 最佳" if pw[4] == max(pw) else "SELL-4"
    ax2.text(0, 62.5, f"{pl[3] / pl[0]:.2f}× vs static", ha="center", fontsize=8.0, fontweight="bold", color="#c0392b",
             bbox=dict(boxstyle="round,pad=0.2", fc="#fdecea", ec="none"))
    ax2.annotate(f"{sell_label}: {pw[4]:.1f} GB/s\n(pad 1.007×)", xy=(3 + 2.0 * bw_w, round(pw[4], 1) + 0.3), xytext=(3.05, 81.5),
                 ha="center", arrowprops=dict(arrowstyle="->", color="#6c3483", lw=1.0),
                 fontsize=7.7, fontweight="bold", color="#6c3483",
                 bbox=dict(boxstyle="round,pad=0.18", fc="#f5eef8", ec="none"))
    ax2.text(4, 37.5, f"{wiki[3] / wiki[0]:.2f}× vs static!\n(SELL-4 pad=3.15×)", ha="center", fontsize=7.8, fontweight="bold", color="#c0392b",
             bbox=dict(boxstyle="round,pad=0.2", fc="#fdecea", ec="none"))

    ax2.axhline(dram_nt, color="#8e44ad", linestyle=":", linewidth=1.1, alpha=0.8, zorder=1)
    ax2.set_xticks(xc)
    ax2.set_xticklabels([c[0] for c in cases], fontsize=8.4)
    ax2.set_ylabel("有效带宽 CSR64 (GB/s)")
    ax2.set_ylim(0, 92)
    ax2.set_title("(b) 幂律长尾与 SuiteSparse 真实矩阵负载均衡对比")
    ax2.legend(loc="upper left", fontsize=7.6, framealpha=0.92, ncol=2)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4-4: Multi-Level Log-Log Roofline Model (Hero Figure)
# ---------------------------------------------------------------------------
def plot_fig4_4(
    step2_dir: Path,
    stream_levels: List[Dict[str, str]],
    fp64_peak: List[Dict[str, str]],
    sparsity: List[Dict[str, str]],
    ws_sweep: List[Dict[str, str]],
    mtx: List[Dict[str, str]],
    out_path: Path,
) -> None:
    s2 = load_csv(step2_dir / "summary.csv")

    # Hardware ceilings
    pi_24t = next(fval(r, "gflops_median") for r in fp64_peak if r["label"] == "24T_Hybrid")
    pi_16t = next(fval(r, "gflops_median") for r in fp64_peak if r["label"] == "16T_Hybrid")
    pi_1t = next(fval(r, "gflops_median") for r in fp64_peak if r["label"] == "1T_P")

    bw_l2 = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "L3_12M" and ival(r, "threads") == 16)
    bw_l3 = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "L3_24M" and ival(r, "threads") == 16)
    bw_dram_nt = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "DRAM_384M_NT" and ival(r, "threads") == 16)
    bw_dram_rfo = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "DRAM_384M" and ival(r, "threads") == 16)
    bw_dram_1t = next(fval(r, "bw_median_gbs") for r in stream_levels if r["label"] == "DRAM_384M_NT" and ival(r, "threads") == 1)

    ridge_mt = pi_24t / bw_dram_nt
    ridge_1t = pi_1t / bw_dram_1t

    fig, ax = plt.subplots(figsize=(10.6, 6.6))
    ai = np.logspace(np.log10(0.05), np.log10(32.0), 600)

    # Multi-level Roofline envelopes
    roof_l2 = np.minimum(pi_24t, bw_l2 * ai)
    roof_l3 = np.minimum(pi_24t, bw_l3 * ai)
    roof_nt = np.minimum(pi_24t, bw_dram_nt * ai)
    roof_rfo = np.minimum(pi_24t, bw_dram_rfo * ai)
    roof_1t = np.minimum(pi_1t, bw_dram_1t * ai)

    ax.loglog(ai, roof_l2, color="#1abc9c", linestyle="-.", linewidth=1.6, label=f"L2 聚合缓存屋顶 (12MiB 变体, {bw_l2:.1f} GB/s)")
    ax.loglog(ai, roof_l3, color="#3498db", linestyle="--", linewidth=1.7, label=f"L3 共享缓存屋顶 (24MiB 变体, {bw_l3:.1f} GB/s)")
    ax.loglog(ai, roof_nt, color="#2c3e50", linestyle="-", linewidth=2.4, label=f"DRAM 无RFO 屋顶 (变体, {bw_dram_nt:.2f} GB/s) + 24T FP64 ({pi_24t:.1f} GF/s)")
    ax.loglog(ai, roof_rfo, color="#7f8c8d", linestyle=":", linewidth=1.5, label=f"DRAM 标准 STREAM 变体 ({bw_dram_rfo:.2f} GB/s)")
    ax.loglog(ai, roof_1t, color="#e67e22", linestyle=":", linewidth=1.5, label=f"单核 P-core 屋顶 ({bw_dram_1t:.1f} GB/s / {pi_1t:.1f} GF/s)")
    ax.axhline(pi_16t, xmin=0.65, xmax=0.98, color="#95a5a6", linestyle="--", linewidth=1.0, alpha=0.7)
    ax.text(28.5, pi_16t * 0.88, f"16T FP64={pi_16t:.0f} GF/s", ha="right", va="top", fontsize=7.6, color="#666666")

    # Shade SpMV AI region
    ax.axvspan(0.08, 0.175, color="#fdecea", alpha=0.45, zorder=0)
    ax.text(0.12, 0.40, f"SpMV CSR64 算术强度区\nAI ∈ [0.085, 0.166] FLOP/B\n(距多核脊点 {ridge_mt / 0.166:.0f}–{ridge_mt / 0.085:.0f}×，深度访存受限)",
            ha="center", va="bottom", fontsize=7.9, color="#922b21",
            bbox=dict(boxstyle="round,pad=0.22", fc="white", ec="#e6b0aa", alpha=0.94))

    # Mark Ridge Points
    ax.scatter([ridge_mt], [pi_24t], color="#2c3e50", s=55, zorder=6)
    ax.annotate(f"多核脊点 AI* = {ridge_mt:.2f} FLOP/B\n(24T Peak = {pi_24t:.1f} GF/s)",
                xy=(ridge_mt, pi_24t), xytext=(1.55, 610),
                arrowprops=dict(arrowstyle="->", color="#2c3e50", lw=1.1), fontsize=8.2, fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="none", alpha=0.88))
    ax.scatter([ridge_1t], [pi_1t], color="#e67e22", s=45, zorder=6)
    ax.annotate(f"单核脊点 AI* = {ridge_1t:.2f}", xy=(ridge_1t, pi_1t), xytext=(2.8, 42),
                arrowprops=dict(arrowstyle="->", color="#e67e22", lw=1.0), fontsize=8.0, color="#a04000",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.88))

    # 1) HPCG Step 2 Progression points
    def get_s2(v: str, t: int) -> Tuple[float, float]:
        r = next(x for x in s2 if x["variant"] == v and ival(x, "threads") == t)
        return fval(r, "spmv_ai_csr64"), fval(r, "spmv_gflops_median")

    hpcg_pts = [
        ("v0_1T", *get_s2("v0_ref", 1)),
        ("v1_1T", *get_s2("v1_csr", 1)),
        ("v2_1T", *get_s2("v2_csr_simd", 1)),
        ("v3_16T", *get_s2("v3_csr_omp_static", 16)),
        ("v4_16T", *get_s2("v4_csr_omp_bal", 16)),
    ]
    ax.scatter([p[1] for p in hpcg_pts], [p[2] for p in hpcg_pts], color="#e74c3c", marker="o", s=62, edgecolor="black", linewidth=0.7, zorder=7, label="HPCG 104³ 演进 (v0→v4)")
    ax.annotate("", xy=(hpcg_pts[-1][1], hpcg_pts[-1][2] * 0.94), xytext=(hpcg_pts[0][1], hpcg_pts[0][2] * 1.07),
                arrowprops=dict(arrowstyle="->", color="#e74c3c", lw=1.3, alpha=0.65))
    ax.annotate(f"HPCG v4_16T\n{hpcg_pts[-1][2]:.2f} GF/s ({hpcg_pts[-1][2] / hpcg_pts[-1][1] / bw_dram_nt:.1%} NT屋顶)", xy=(hpcg_pts[-1][1], hpcg_pts[-1][2]), xytext=(0.48, 8.6),
                arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1), fontsize=8.0, fontweight="bold", color="#c0392b",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#f5b7b1", alpha=0.92), zorder=9)
    ax.annotate(f"HPCG v0_1T ({hpcg_pts[0][2]:.2f} GF/s)", xy=(hpcg_pts[0][1], hpcg_pts[0][2]), xytext=(0.44, 1.95),
                arrowprops=dict(arrowstyle="->", color="#7f8c8d", lw=0.9), fontsize=7.7, color="#555555",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=9)
    ax.annotate(f"v2_1T ({hpcg_pts[2][2]:.2f})", xy=(hpcg_pts[2][1], hpcg_pts[2][2]), xytext=(0.44, 3.65),
                arrowprops=dict(arrowstyle="->", color="#e67e22", lw=0.9), fontsize=7.6, color="#a04000",
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.88), zorder=9)

    # 2) Banded & Random Sparsity Sweep (16T v4)
    b_pts = [(fval(r, "ai_csr64"), fval(r, "gflops_median"), ival(r, "k_avg"))
             for r in sparsity if r["pattern"] == "banded" and ival(r, "threads") == 16 and r["kernel"] == "v4_omp_nnz_dyn"
             and ival(r, "k_avg") in (4, 16, 64, 256)]
    r_pts = [(fval(r, "ai_csr64"), fval(r, "gflops_median"), ival(r, "k_avg"))
             for r in sparsity if r["pattern"] == "random" and ival(r, "threads") == 16 and r["kernel"] == "v4_omp_nnz_dyn"
             and ival(r, "k_avg") in (4, 16, 27, 64, 128)]
    ax.scatter([p[0] for p in b_pts], [p[1] for p in b_pts], color="#8e44ad", marker="^", s=58, edgecolor="black", linewidth=0.5, zorder=6, label="带状矩阵 16T (k=4,16,64,256)")
    ax.scatter([p[0] for p in r_pts], [p[1] for p in r_pts], color="#2980b9", marker="s", s=52, edgecolor="black", linewidth=0.5, zorder=6, label="随机矩阵 16T (k=4..128)")
    ax.annotate(f"Random k=4 ({r_pts[0][1]:.2f} GF/s, L3未命中)", xy=(r_pts[0][0], r_pts[0][1]), xytext=(0.26, 0.96),
                arrowprops=dict(arrowstyle="->", color="#2980b9", lw=0.9), fontsize=7.6, color="#1f618d",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=9)

    # 3) Real SuiteSparse Matrices (16T/24T best vs wiki-Talk static)
    g3_v4 = next(r for r in mtx if r["matrix_name"] == "G3_circuit" and ival(r, "threads") == 16 and r["kernel"] == "v4_omp_nnz_dyn")
    pw_s4 = next(r for r in mtx if r["matrix_name"] == "pwtk" and ival(r, "threads") == 16 and r["kernel"] == "v5_sell4_dyn")
    wt_st = next(r for r in mtx if r["matrix_name"] == "wiki-Talk" and ival(r, "threads") == 24 and r["kernel"] == "v3_omp_static")
    wt_v4 = next(r for r in mtx if r["matrix_name"] == "wiki-Talk" and ival(r, "threads") == 24 and r["kernel"] == "v4_omp_nnz_dyn")

    mtx_x = [fval(x, "ai_csr64") for x in (g3_v4, pw_s4, wt_st, wt_v4)]
    mtx_y = [fval(x, "gflops_median") for x in (g3_v4, pw_s4, wt_st, wt_v4)]
    ax.scatter(mtx_x, mtx_y, color="#27ae60", marker="D", s=62, edgecolor="black", linewidth=0.7, zorder=8, label="SuiteSparse 真实矩阵 (G3/pwtk/wiki-Talk)")
    ax.annotate(f"wiki-Talk\nstatic→v4 (+{fval(wt_v4, 'bw_csr64_gbs') / fval(wt_st, 'bw_csr64_gbs'):.2f}×)", xy=(mtx_x[3], mtx_y[3]), xytext=(0.053, 5.2),
                arrowprops=dict(arrowstyle="->", color="#1e8449", lw=1.0), fontsize=7.6, color="#145a32",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=9)
    ax.annotate("", xy=(mtx_x[3], mtx_y[3] * 0.90), xytext=(mtx_x[2], mtx_y[2] * 1.12),
                arrowprops=dict(arrowstyle="->", color="#27ae60", lw=1.2))
    ax.annotate(f"pwtk SELL-4 ({mtx_y[1]:.2f})", xy=(mtx_x[1], mtx_y[1]), xytext=(0.45, 22.0),
                arrowprops=dict(arrowstyle="->", color="#1e8449", lw=0.95), fontsize=7.8, color="#145a32",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=9)
    ax.annotate(f"G3_circuit ({mtx_y[0]:.2f})", xy=(mtx_x[0], mtx_y[0]), xytext=(0.053, 15.0),
                arrowprops=dict(arrowstyle="->", color="#1e8449", lw=0.9), fontsize=7.6, color="#145a32",
                bbox=dict(boxstyle="round,pad=0.14", fc="white", ec="none", alpha=0.90), zorder=9)

    # 4) L3-resident SpMV point from ws_sweep (25 MB banded 16T)
    ws_l3 = next(r for r in ws_sweep if r["pattern"] == "banded" and ival(r, "threads") == 16 and r["kernel"] == "v4_omp_nnz_dyn" and abs(fval(r, "working_set_mb") - 25.166) < 1.0)
    ws_gf = fval(ws_l3, "gflops_median")
    ax.scatter([fval(ws_l3, "ai_csr64")], [fval(ws_l3, "gflops_median")], color="#1abc9c", marker="*", s=145, edgecolor="black", linewidth=0.7, zorder=8, label=f"L3 驻留 SpMV (25 MB, {ws_gf:.1f} GF/s)")
    ax.annotate(f"L3 驻留 SpMV (25 MB)\n{ws_gf:.2f} GF/s (突破 DRAM 屋顶)", xy=(fval(ws_l3, "ai_csr64"), fval(ws_l3, "gflops_median")),
                xytext=(0.053, 112.0), arrowprops=dict(arrowstyle="->", color="#117864", lw=1.0), fontsize=7.8, color="#0e6251",
                bbox=dict(boxstyle="round,pad=0.16", fc="white", ec="#a3e4d7", alpha=0.92), zorder=9)

    ax.set_xlim(0.05, 32.0)
    ax.set_ylim(0.35, 950.0)
    ax.set_xlabel("算术强度 AI (FLOP / Byte, CSR64 主口径)")
    ax.set_ylabel("实测浮点吞吐 (GFLOP/s)")
    ax.set_title("Intel Core i7-14650HX (8P+8E, DDR5-5600) 多级 Roofline 模型与 SpMV 定位")
    ax.legend(loc="lower right", fontsize=7.7, framealpha=0.94, ncol=1)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


# ---------------------------------------------------------------------------
# Figure 4-5: Microarchitecture Cycles/NNZ & Iron Law (IC x CPI) Analysis
# ---------------------------------------------------------------------------
def plot_fig4_5(cpi: List[Dict[str, str]], fp64_peak: List[Dict[str, str]], out_path: Path) -> None:
    p1 = next(r for r in fp64_peak if r["label"] == "1T_P")
    tsc_ghz = fval(p1, "tsc_ghz")
    est_core_ghz = fval(p1, "est_core_ghz_1t")
    clk_ratio = est_core_ghz / tsc_ghz

    def get_cyc(mname: str, kern: str) -> float:
        return next(fval(r, "tsc_cycles_per_nnz") for r in cpi if r["matrix_name"] == mname and ival(r, "threads") == 1 and r["kernel"] == kern)

    regimes = [
        ("L2 驻留\nBanded 2MB", "banded_k27_cpi2MB"),
        ("L3 驻留\nBanded 12MB", "banded_k27_cpi12MB"),
        ("DRAM 驻留\nBanded 300MB", "banded_k27_cpi300MB"),
        ("DRAM 驻留\nRandom 300MB", "random_k27_cpi300MB"),
    ]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.0))

    # Left panel: Measured RDTSC Cycles/NNZ (1T P-core)
    xr = np.arange(len(regimes))
    w = 0.25
    k_info = [
        ("v0_ref_2d", "v0_ref_2d (二级指针)", "#7f8c8d"),
        ("v1_scalar", "v1_scalar (CSR 标量)", "#3498db"),
        ("v2_avx2", "v2_avx2 (CSR AVX2+FMA)", "#e74c3c"),
    ]
    for idx, (kname, klbl, kcol) in enumerate(k_info):
        vals = [get_cyc(m, kname) for _, m in regimes]
        bars = ax1.bar(xr + (idx - 1) * w, vals, width=w, color=kcol, edgecolor="#222222", linewidth=0.6, label=klbl, zorder=3)
        for b, v in zip(bars, vals):
            ax1.text(b.get_x() + b.get_width() / 2.0, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=7.6)

    ax1.set_xticks(xr)
    ax1.set_xticklabels([r[0] for r in regimes], fontsize=8.8)
    ax1.set_ylabel("实测 RDTSC 参考周期 / NNZ (越低越好)")
    ax1.set_ylim(0, 7.1)
    ax1.set_title(f"(a) 单核各优化版本每非零元周期开销 (TSC={tsc_ghz:.2f} GHz)")
    ax1.legend(loc="upper left", fontsize=8.3, framealpha=0.92)

    # Right panel: Iron Law Effective CPI (Core Cycles / Static IC per NNZ)
    # Static instruction model for the archived GCC 16.1 build, k=27 = 3*8 + 3.
    # v1_scalar: 7 inner + 9/27 outer = 7.333 inst/NNZ
    # v2_avx2: 4-wide skipped since 27%8=3. Recheck codegen after compiler changes.
    #           (8 + 3*13 + 2 + 2 + 10 + 11) / 27 = 72 / 27 = 2.667 inst/NNZ (2.75x / -63.6% IC)
    ic_v1 = 7.0 + 9.0 / 27.0
    ic_v2 = 72.0 / 27.0
    cpi_v1 = [get_cyc(m, "v1_scalar") * clk_ratio / ic_v1 for _, m in regimes]
    cpi_v2 = [get_cyc(m, "v2_avx2") * clk_ratio / ic_v2 for _, m in regimes]

    w2 = 0.34
    b1 = ax2.bar(xr - w2 / 2, cpi_v1, width=w2, color="#3498db", edgecolor="#222222", linewidth=0.6, label=f"v1_scalar (IC = {ic_v1:.2f} inst/NNZ)", zorder=3)
    b2 = ax2.bar(xr + w2 / 2, cpi_v2, width=w2, color="#e74c3c", edgecolor="#222222", linewidth=0.6, label=f"v2_avx2 (IC = {ic_v2:.2f} inst/NNZ, -63.6%)", zorder=3)
    for b, v in zip(b1, cpi_v1):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0)
    for b, v in zip(b2, cpi_v2):
        ax2.text(b.get_x() + b.get_width() / 2.0, v + 0.06, f"{v:.2f}", ha="center", va="bottom", fontsize=8.0, fontweight="bold")

    ax2.annotate(f"随机访存 DRAM 停顿主导：\nCPI 暴涨 {cpi_v2[3] / cpi_v2[0]:.1f}× ({cpi_v2[0]:.2f}→{cpi_v2[3]:.2f})\n抵消 SIMD 指令缩减红利",
                 xy=(3 + w2 / 2, cpi_v2[3]), xytext=(1.25, 2.45),
                 arrowprops=dict(arrowstyle="->", color="#c0392b", lw=1.1), fontsize=8.0, color="#922b21",
                 bbox=dict(boxstyle="round,pad=0.25", fc="#fdecea", ec="#e6b0aa"))

    ax2.set_xticks(xr)
    ax2.set_xticklabels([r[0] for r in regimes], fontsize=8.8)
    ax2.set_ylabel("估算有效 CPI (Core Cycles / Instruction)")
    ax2.set_ylim(0, 3.35)
    ax2.set_title(f"(b) Iron Law 剖析：静态 IC 缩减 2.75× 与访存 CPI 膨胀 (核频≈{est_core_ghz:.2f} GHz)")
    ax2.legend(loc="upper left", fontsize=8.2, framealpha=0.92)

    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Step 2 & Step 3 report figures.")
    docs = Path(__file__).resolve().parents[2] / "hpcg-docs"
    parser.add_argument("--step2-dir", type=Path, default=docs / "logs/step2_hpcg_opt")
    parser.add_argument("--pin-dir", type=Path, default=docs / "logs/step2_pinning_ablation")
    parser.add_argument("--step3-dir", type=Path, default=docs / "logs/step3_microbench")
    parser.add_argument("--out-dir", type=Path, default=docs / "report/figures")
    args = parser.parse_args()

    configure_style()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    stream_levels = load_csv(args.step3_dir / "stream_levels.csv")
    stream_sweep = load_csv(args.step3_dir / "stream_sweep.csv")
    fp64_peak = load_csv(args.step3_dir / "fp64_peak.csv")
    sparsity = load_csv(args.step3_dir / "sparsity.csv")
    powerlaw = load_csv(args.step3_dir / "powerlaw.csv")
    ws_sweep = load_csv(args.step3_dir / "ws_sweep.csv")
    scaling = load_csv(args.step3_dir / "scaling.csv")
    cpi = load_csv(args.step3_dir / "cpi.csv")
    mtx = load_csv(args.step3_dir / "mtx.csv")

    outputs = [
        ("fig4_1_hpcg_opt.png", lambda p: plot_fig4_1(args.step2_dir, args.pin_dir, stream_levels, p)),
        ("fig4_2_sparsity_bw.png", lambda p: plot_fig4_2(sparsity, ws_sweep, stream_levels, stream_sweep, p)),
        ("fig4_3_scaling_loadbal.png", lambda p: plot_fig4_3(scaling, powerlaw, mtx, stream_levels, p)),
        ("fig4_4_roofline.png", lambda p: plot_fig4_4(args.step2_dir, stream_levels, fp64_peak, sparsity, ws_sweep, mtx, p)),
        ("fig4_5_cpi_analysis.png", lambda p: plot_fig4_5(cpi, fp64_peak, p)),
    ]

    for fname, fn in outputs:
        out_p = args.out_dir / fname
        fn(out_p)
        print(f"Generated: {out_p} ({out_p.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
