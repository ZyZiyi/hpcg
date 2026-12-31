# HPCG SpMV / CSR 性能优化与 Roofline 分析（课程项目核心仓库）

> 本仓库为《计算机组成与体系结构》课程项目**核心仓库**，基于官方 [HPCG 3.1](https://github.com/hpcg-benchmark/hpcg)（commit `114602d`）fork，聚焦 **SpMV（稀疏矩阵向量乘）** 的 **CSR / 向量化（AVX2+FMA3）/ 多线程（OpenMP 与负载均衡）** 优化，以及不同稀疏度下的有效内存带宽与 **Roofline** 分析。

## 项目仓库索引

| 仓库角色 | 链接 | 说明 |
| :--- | :--- | :--- |
| **上游原始仓库** | https://github.com/hpcg-benchmark/hpcg | HPCG 3.1 官方参考实现（BSD-3-Clause） |
| **核心仓库（本仓库）** | https://github.com/ZyZiyi/hpcg | SpMV 优化代码、独立稀疏度微基准、构建/测试/复现与绘图脚本 |
| **资料仓库** | https://github.com/ZyZiyi/hpcg-docs | 项目规划、统一测法规范、数据来源与许可、实验日志、报告与 PPT |

**向上游 PR**：[#91](https://github.com/hpcg-benchmark/hpcg/pull/91)（基于上游基线 `114602d` 的纯净分支 `pr/spmv-csr-opt`，仅包含宏隔离的 SpMV/CSR 核心优化及 `src/init.cpp` OpenMP 竞态修复，当前 Open 等待审阅）；完整课程代码、微基准与脚本开发于 [`opt/spmv-csr`](https://github.com/ZyZiyi/hpcg/tree/opt/spmv-csr) 并合并至本仓库 `master`。

## 实验平台与工具链（Windows 11 本地基准环境）

- **CPU**：Intel Core i7-14650HX（16 核 24 线程：8P + 8E；L2 24 MB；共享 L3 30 MB；AVX2 + FMA3）
- **内存**：32 GB DDR5-5600 双通道（理论峰值 89.6 GB/s）
- **OS / 工具链**：Windows 11 64-bit，MinGW-w64 `g++ 16.1.0`（OpenMP 5.2），`CMake 4.3.2`，`Ninja 1.13.2`，Windows PowerShell 5.1，Git，`Python 3.12.10`。报告解析只用 Python 标准库，绘图实测使用 `numpy==1.26.4` 和 `matplotlib==3.9.2`，无需 pandas 或 SciPy。下载使用 `tar.exe` 和 `curl.exe`（可回退到 `Invoke-WebRequest`）。

## 核心优化与评测路线（基础版 / 进阶版）

- **核心改动位置**：
  - `src/SpMV_CSR.hpp`：独立零依赖的可复用 CSR 容器与核函数库（64 字节对齐分配、`int64_t row_ptr` + `int32_t col_idx` + `double values`、`diag_pos` 对角线同步、并行 First-Touch 构造、`nnz_splits` 按 NNZ 前缀和二分均分器、Win32 混合架构线程绑核工具 `pin_omp_threads`/`SPMV_PIN_POLICY`，以及 4 级渐进（阶段 1–3）全部 SpMV 核函数，供 HPCG 与 Step 3 独立微基准共用）。
  - `src/OptimizeProblem.cpp` / `src/SparseMatrix.hpp`：将原生二级指针行存储转换为连续 CSR（保留原始矩阵供 `ComputeMG_ref`/`ComputeSYMGS_ref` 使用；`VARIANT >= 3` 启用 OpenMP 并行 First-Touch 构建并按 `SPMV_PIN_POLICY` 执行可选线程绑核；`VARIANT == 4` 预计算 `8 × max_threads` 组等 NNZ 分块），在 `InitializeSparseMatrix` 初始化并在 `DeleteMatrix` 释放 `A.optimizationData`，在 `ReplaceMatrixDiagonal` 同步 CSR 对角元以保证 `TestCG` 严格正确，并在 `OptimizeProblemMemoryUse` 如实上报额外内存占用。
  - `src/ComputeSPMV.cpp`：通过编译宏 `-DHPCG_SPMV_VARIANT=1..4` 切换 4 级渐进 SpMV 核函数（`v1_csr` 标量 CSR → `v2_csr_simd` AVX2+FMA3 → `v3_csr_omp_static` OpenMP 静态行并行 → `v4_csr_omp_bal` 按 NNZ 分块动态负载均衡），保持 `A.isSpmvOptimized = true` 且全部通过 HPCG 4 项 V&V 验证。
- **独立评测与复现脚本**：
  - `scripts/build.ps1`：一键 CMake + Ninja + MinGW-w64 统一参数构建（支持 `-Variant v0_ref | v1_csr | v2_csr_simd | v3_csr_omp_static | v4_csr_omp_bal` 与 `-Clean`，自动输出精确 SpMV 编译命令）。
  - `scripts/test.ps1`：一键 V&V 正确性冒烟测试（`32×32×32`，默认 `1T`/`4T` 且支持 `-Threads "1,4,8,16,24"`，核验全部 4 项 `PASSED`，按构建目录隔离临时工作目录）。
  - `scripts/run_bench.ps1` & `scripts/parse_hpcg.py`：统一测法基准执行（内置 Windows 11 混合架构稳态控制：Win32 `SetProcessInformation` 关闭后台 EcoQoS、单线程动态绑定全部 P 核掩码 `GetLogicalProcessorInformationEx`、支持 `-PinPolicy none|pcore_phys|pcore_smt|compact` 线程绑核消融与 `-CooldownSec`）、原始报告归档、4 项 V&V 校验及中位数/CV%/有效带宽/加速比自动汇总。
  - `bench/` & `scripts/plot.py`：独立多稀疏度 SpMV 微基准（`bench/spmv_bench.cpp`，直接复用 `src/SpMV_CSR.hpp` 并附带 `bench/sell4.hpp` SELL-4 进阶对照与 `bench/mtx_reader.hpp` Matrix Market 读取器）、多级 STREAM 带宽（`bench/stream_triad.cpp`，含无写分配 NT 主存屋顶）、稳态 FP64 算力峰值（`bench/fp64_peak.cpp`）、一键脚本（`scripts/build_bench.ps1`、`download_suitesparse.ps1`、`run_microbench.ps1`）及自动 300 DPI 绘图脚本 `scripts/plot.py`（Step 3 已完成）。

## 快速构建、验证与 Step 2 / Step 3 一键复现（Windows PowerShell 5.1 + MinGW-w64）

在同一父目录下放置 `hpcg` 与 `hpcg-docs`。已有仓库时从核心仓库根目录运行下方命令，跳过克隆。首次准备环境可执行

```powershell
git clone -b opt/spmv-csr https://github.com/ZyZiyi/hpcg.git
git clone -b main https://github.com/ZyZiyi/hpcg-docs.git
Set-Location hpcg
python -m pip install numpy==1.26.4 matplotlib==3.9.2
```

本机完整套件针对上述 8P+8E 拓扑。`run_microbench.ps1` 使用 `0xFFFF`、`0xFF0000`、`0xFFFFFF` 进程掩码，换机须按实际拓扑调整。固定线程数，避免设置 `OMP_DYNAMIC=TRUE` 或过小的 `OMP_THREAD_LIMIT`。`-march=native` 在构建时选指令集，换机须重编。CSR 可在编译时回退到标量，`-CheckAsm` 则要求 AVX2 和 FMA。

```powershell
# --- Step 2: HPCG 内置 SpMV 优化 ---
# 1. 一键构建（切换 -Variant v0_ref | v1_csr | v2_csr_simd | v3_csr_omp_static | v4_csr_omp_bal）
powershell -ExecutionPolicy Bypass -File scripts/build.ps1 -Clean -Variant v4_csr_omp_bal

# 2. 一键 V&V 正确性快速校验（32x32x32，覆盖单线程与多核线程梯度，核验 4/4 PASSED）
powershell -ExecutionPolicy Bypass -File scripts/test.ps1 -Threads "1,4,8,16,24"

# 3. 一键运行 104x104x104 统一受控评测（--rt=30，3 次重复，默认关闭 EcoQoS + 1T 绑全 P 核；可追加 -PinPolicy 与 -ArchiveDir）
powershell -ExecutionPolicy Bypass -File scripts/run_bench.ps1 `
  -Variant v4_csr_omp_bal -Nx 104 -Ny 104 -Nz 104 -RuntimeSec 30 -Repeats 3 -Threads "1,8,16,24" -CooldownSec 5

# --- Step 3: 独立多稀疏度微基准 + Roofline / CPI + 报告自动绘图 ---
# 4. 构建全部微基准并执行汇编核验（-Wall -Wextra -Werror 零告警）
powershell -ExecutionPolicy Bypass -File scripts/build_bench.ps1 -Clean -CheckAsm

# 5. 下载并 SHA256 校验 3 个 SuiteSparse 真实矩阵（AMD/G3_circuit, Boeing/pwtk, SNAP/wiki-Talk -> data/suitesparse/）
powershell -ExecutionPolicy Bypass -File scripts/download_suitesparse.ps1

# 6. 一键执行 Step 3 自研微基准（STREAM 变体 + FP64 Peak + 稀疏度 + 幂律 + 工作集 + 8P+8E 扩展 + CPI + MTX）
powershell -ExecutionPolicy Bypass -File scripts/run_microbench.ps1 -Suites all -Warmup 5 -Samples 30 -CooldownSec 3

# 7. 读取同级 hpcg-docs/logs 下的归档，重新生成 hpcg-docs/report/figures 下的 5 张 300 DPI 报告图
python scripts/plot.py
```

**短时自检**可将上面的第 3、6 步换成以下命令。使用独立输出目录，短测值只用于检查通路。

```powershell
powershell -ExecutionPolicy Bypass -File scripts/run_bench.ps1 -Variant v4_csr_omp_bal -Nx 32 -Ny 32 -Nz 32 -RuntimeSec 2 -Threads 4 -Repeats 1 -OutDir bench_out/step4_smoke/hpcg
powershell -ExecutionPolicy Bypass -File scripts/run_microbench.ps1 -Suites fp64_peak -OutDir bench_out/step4_smoke -Warmup 1 -Samples 3 -CooldownSec 0 -PeakTargetMs 2
./build_bench/spmv_bench.exe --mode sparsity --pattern both --k-list 4,27 --target-nnz 300000 --kernels v1_scalar,v2_avx2,v3_omp_static,v4_omp_nnz_dyn,v5_sell4_static,v5_sell4_dyn --threads 4 --warmup 1 --samples 3 --target-ms 1 --csv bench_out/step4_smoke/sp.csv
```

**结果位置与可复现范围**

- 第 3 步仅测当前构建的 v4。HPCG 默认写 `bench_out/hpcg_bench`。要重采对照表，按版本先构建再运行，v0/v3/v4 分别用 1、8、16、24T，v1/v2 用 1T。首个版本写入新 `-OutDir`，后续版本共用此目录并加 `-AppendToExistingCsv`。绑核消融另用新目录和匹配的版本标签，例如 v4 构建搭配 `-Variant v4_pin_pcore_phys -PinPolicy pcore_phys`。避免将 `-ArchiveDir` 指向已归档目录。
- 第 5 步对已有及新解压的三个默认矩阵都比对 SHA256。可加 `-VerifyOnly` 离线核验。第 6 步写 `bench_out/step3_microbench`，重跑会替换选中套件的 CSV。官方未修改 STREAM 5.10 的结果单独归档在 `stream_official.txt`，源码和编译参数见 [数据来源](https://github.com/ZyZiyi/hpcg-docs/blob/main/docs/data_sources.md)。
- 第 7 步默认复绘归档图。若已采齐与归档同构的常规表、绑核表和全套微基准，可用 `python scripts/plot.py --step2-dir bench_out/step2_hpcg_opt --pin-dir bench_out/step2_pinning_ablation --step3-dir bench_out/step3_microbench --out-dir bench_out/figures`。图中硬件及工作集说明按本机正式参数编写。
- 正式课程测量的 `--rt=30` 用于版本比较，未达到官方 HPCG 榜单的运行时长和内存规模要求。表中加速比以 Raw SpMV 为准。CSR64 带宽按有效字节数换算，SELL-4 也采用同一口径，实际 DRAM 流量需另测。

> 手动调用注意事项：`xhpcg.exe` 从当前工作目录读取 `hpcg.dat` 并写入结果；命令行传入 `nx ny nz` 时必须同时传入 `"--rt=<秒数>"`（否则静默进入 `quickPath`），且各维度须为 8 的倍数；PowerShell 5.1 中手动调 `cmake` 须给 `"-DCMAKE_POLICY_VERSION_MINIMUM=3.5"` 加引号；请确保 MinGW `bin/` 在 `PATH` 中。

## 已验证 HPCG 成绩（`104×104×104`，`--rt=30`，3 次重复中位数，受控统一测法）

> 统一稳态测法：`DisableEcoQoS=True`、`1T` 动态绑定全部 8 个 P 核（本机 `0xFFFF`）、`MT` 全核（`PinPolicy=default/none`）、`CooldownSec=5`、AC 接电 + Windows 11 平衡电源方案（详见资料仓库 [`logs/step2_hpcg_opt/`](https://github.com/ZyZiyi/hpcg-docs/tree/main/logs/step2_hpcg_opt)、[`logs/step2_pinning_ablation/`](https://github.com/ZyZiyi/hpcg-docs/tree/main/logs/step2_pinning_ablation) 与 [`notes/decision_log.md`](https://github.com/ZyZiyi/hpcg-docs/blob/main/notes/decision_log.md) D-008 ~ D-010）。

| 配置 | 线程数 | SpMV GFLOP/s（中位数） | CV% | 单次耗时 (ms) | 有效带宽 CSR64 (GB/s) | 相对 `v0_ref_1T` 加速比 | V&V 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_ref_1T`（统一受控基线） | 1 | `2.4324` | `6.14%` | `24.50` | `15.70` | `1.000×` | 4/4 `PASSED` |
| `v0_ref_8T`（原版多线程参考） | 8 | `5.7140` | `2.80%` | `10.43` | `36.87` | `2.349×` | 4/4 `PASSED` |
| `v0_ref_16T`（原版多线程参考） | 16 | `5.4924` | `9.25%` | `10.85` | `35.44` | `2.258×` | 4/4 `PASSED` |
| `v0_ref_24T`（原版多线程参考） | 24 | `5.9911` | `3.42%` | `9.95` | `38.66` | `2.463×` | 4/4 `PASSED` |
| `v1_csr_1T`（阶段 1：标量 CSR） | 1 | `3.2578` | `3.56%` | `18.29` | `21.02` | `1.339×` | 4/4 `PASSED` |
| `v2_csr_simd_1T`（阶段 2：CSR + AVX2/FMA3） | 1 | `3.9070` | `0.83%` | `15.25` | `25.21` | `1.606×` | 4/4 `PASSED` |
| `v3_csr_omp_static_1T`（阶段 3：OpenMP 静态） | 1 | `3.8574` | `0.46%` | `15.45` | `24.89` | `1.586×` | 4/4 `PASSED` |
| `v3_csr_omp_static_8T`（阶段 3：OpenMP 静态） | 8 | `9.0653` | `0.78%` | `6.57` | `58.50` | `3.727×` | 4/4 `PASSED` |
| `v3_csr_omp_static_16T`（阶段 3：OpenMP 静态） | 16 | `9.2026` | `1.48%` | `6.47` | `59.38` | `3.783×` | 4/4 `PASSED` |
| `v3_csr_omp_static_24T`（阶段 3：OpenMP 静态） | 24 | `9.5496` | `0.39%` | `6.24` | `61.62` | `3.926×` | 4/4 `PASSED` |
| `v4_csr_omp_bal_1T`（阶段 3：NNZ 动态均衡） | 1 | `3.8186` | `0.67%` | `15.60` | `24.64` | `1.570×` | 4/4 `PASSED` |
| `v4_csr_omp_bal_8T`（阶段 3：NNZ 动态均衡） | 8 | `10.0220` | `0.94%` | `5.95` | `64.67` | `4.120×` | 4/4 `PASSED` |
| **`v4_csr_omp_bal_16T`（阶段 3：NNZ 动态均衡）** | **16** | **`10.4243`** | `5.04%` | **`5.72`** | **`67.27`** | **`4.286×`** | **4/4 `PASSED`** |
| `v4_csr_omp_bal_24T`（阶段 3：NNZ 动态均衡） | 24 | `9.2530` | `1.28%` | `6.44` | `59.71` | `3.804×` | 4/4 `PASSED` |

> - **阶段 1（`v1_csr`）**：通过在 `OptimizeProblem` 中构建 64 字节对齐连续 CSR 副本（保留原始数组供 `ComputeMG_ref`/`ComputeSYMGS_ref` 使用，额外占用 `0.37549 GB`，转换耗时 `0.083 s`），使 `ComputeSPMV` 绕过原版 `1,124,864` 行共 **225.0 万个**（`matrixValues`/`mtxIndL` 各 112.5 万个；加上 `mtxIndG` 共 337.5 万个）碎裂行级堆块与二级指针追踪，在不开启 SIMD 与多线程的前提下即带来 **+33.9%** 净加速（未改动对照组 `MG` 中位数偏差仅 `-2.3%`，同轮比值归一 `SpMV/MG` 提升 **`1.395×`**），但随即触及单累加器 3 周期 `vaddsd` 延迟墙（`~3.40 GFLOP/s`）。
> - **阶段 2（`v2_csr_simd`）**：经 Raptor Lake P 核两轮受控 A/B 实测选型，采用 **2 路累加器 8-wide 硬件 `vgatherdpd` + `vfmadd231pd` + 4-wide 清理 + 显式直通 0..3 尾项**（8-wide 主循环含 12 条非跳转指令及 1 条回跳，保留非 AVX2/FMA 标量回退），单线程中位数跃升至 **`3.9070 GFLOP/s`**（`CV=0.83%`，`BW(CSR64)=25.21 GB/s`，相对 `v0_ref_1T` 加速 **`1.606×`**、相对 `v1_csr_1T` 再提速 **`1.199×`**，同轮 `SpMV/MG` 较 `v0`/`v1` 提升 **`1.776×`** / **`1.274×`**）。
> - **阶段 3（`v3_csr_omp_static` / `v4_csr_omp_bal` + 8P+8E 异构核绑核消融）**：
>   1. **多线程扩展与并行 First-Touch 构建**：`v3_csr_omp_static` 在 OpenMP 并行函数内完整保留双累加器 AVX2+FMA3 gather 主循环，并通过并行 First-Touch 将 `OptimizeProblem` 耗时由 `0.083–0.091 s` 压缩至 `0.022–0.026 s`（同变体 `1T/MT` 提速 **`3.3–4.1×`**）；在 8/16/24T 下稳定达到 `9.07 / 9.20 / 9.55 GFLOP/s`（`58.50 / 59.38 / 61.62 GB/s`，`CV <= 1.48%`），相对同线程 `v0_ref` 提速 **`1.59–1.68×`**。
>   2. **按 NNZ 前缀和切分 + 动态调度（`v4_csr_omp_bal`）**：按 NNZ 前缀和二分将矩阵均分为 `8 × max_threads` 个连续行块（额外开销仅 `~1 KB`，24T 下 `OptimizeProblemMemoryUse = 0.375491 GB`）并以 `schedule(dynamic, 1)` 调度，兼顾长尾稀疏矩阵与 8P+8E 异构核速度差；在 `8T` 达 **`10.0220 GFLOP/s`**（`64.67 GB/s`，`4.120×`，`CV=0.94%`），在 `16T` 达到全局峰值 **`10.4243 GFLOP/s`**（`5.72 ms/call`，有效带宽 **`67.27 GB/s`** = DDR5-5600 理论峰值 `89.6 GB/s` 的 **`75.1%`**，相对 `v0_ref_1T` 加速 **`4.286×`**、相对 `v0_ref_16T` 加速 **`1.898×`**、相对 `v0_ref_24T` 加速 **`1.740×`**）；24T 下回落至 `9.2530 GFLOP/s`（但同轮 `SpMV/MG = 3.8441` 仍高于 `v3_24T` 的 `3.7754`）。此时 SpMV 在整次 CG 迭代中占比已缩至 ~4%（未改动 `MG` 占 ~94%），依 Amdahl 定律端到端总分主要受 `MG` 锚定。
>   3. **8P+8E 异构核 Win32 绑核消融（`logs/step2_pinning_ablation/`，9 种配置各 3 轮，每轮 `--rt=30`，共 27 轮）**：针对 MinGW `libgomp` 不支持 `OMP_PROC_BIND` 的限制，内置基于 Win32 `GetLogicalProcessorInformationEx` + `SetThreadAffinityMask` 的 `SPMV_PIN_POLICY` 工具。实测证实：当 `pcore_phys` 将 16 线程强制绑定到 8 个物理 P 核 + 8 个物理 E 核时，`v3` 静态划分因 P 核在屏障处苦等慢速 E 核而从 8P 的 `8.2798` 暴跌至 **`6.4860 GFLOP/s`**（`41.85 GB/s`，`SpMV/MG` 由 `3.45` 跌至 `2.52`）；而切换为 `v4` 按 NNZ 动态调度后，同绑核下 `16T` 立即拉回至 **`9.1047 GFLOP/s`**（**`+40.4%`**，同轮 `SpMV/MG` **`+50.0%`**），`24T` 由 `7.7202` 拉升至 **`10.0552 GFLOP/s`**（**`+30.2%`**）；同时对比可见，Windows 11 下开启 `DisableEcoQoS=True` 并将多线程交由 Intel Thread Director 动态调度（`PinPolicy=none`）搭配 `v4` 动态 NNZ 块，在本轮受控主表中取得最高 SpMV 有效带宽（`67.27 GB/s`，`CV=5.04%`）。硬绑核各配置的 `CV` 为 `1.35%–16.50%`，未采集 OS 中断计数。Step 1 初始历史基线归档仍完整保留在资料仓库 [`logs/step1_baseline/`](https://github.com/ZyZiyi/hpcg-docs/tree/main/logs/step1_baseline)。

## 已验证 Step 3 独立微基准与 Roofline 关键成绩（`logs/step3_microbench/`）

- **多级硬件屋顶**：官方 McCalpin STREAM 5.10（384 MiB）8T Triad **`67.50 GB/s`**（Copy `68.64 GB/s`）；无写分配 NT-STREAM 16T **`70.17 GB/s`**（24T 峰值 `74.93 GB/s` = DDR5 理论 `83.6%`）；片上缓存 16T L1/L2/L3 屋顶分别为 `1208.9 / 634.5 / 393.3 GB/s`；实测稳态 AVX2+FMA3 FP64 峰值 `1T = 68.47`、`16T = 439.79`、**`24T = 520.36 GFLOP/s`**（24T 算力与 16T 带宽组成的跨配置脊点 $\text{AI}^* = 7.42\;\text{FLOP/B}$，SpMV 位于脊点左侧 `45–87×`）。
- **多稀疏度（$\bar{k}=4..512$，工作集 `241–360 MB` $\gg$ L3）**：`16T v4` 带状矩阵稳定于 `62.3–71.6 GB/s`（$\bar{k}=27$ 为 `67.53 GB/s`，与 HPCG `67.27 GB/s` 误差仅 `0.4%`）；均匀随机矩阵于 $\bar{k}=4$（`x=40 MB > L3`）降至 **`19.42 GB/s`**，随 $N$ 缩小、`x` 容量降至单 P 核 L2 容量以内（$\bar{k}=128, x=1.25\text{ MB}$）恢复至 **`66.22 GB/s`**（达带状 `97.8%`）。
- **8P+8E 核扩展、长尾与 SuiteSparse 真实矩阵（100% 误差 `< 1.5e-14`）**：限定 P 核的单线程有效带宽（`25.9 GB/s`）为限定 E 核的单线程（`5.72 GB/s`）的 **`4.53×`**（8 E 核总和 `25.15 GB/s` 仍低于 1 P 核）；在合成长尾 `powerlaw_skewed`（16T）与真实图 `SNAP/wiki-Talk`（24T，$k_{\max}=100{,}022$）上，`v4_omp_nnz_dyn` 相对 `v3_omp_static` 分别实现 **`1.95×`**（`53.59 vs 27.49 GB/s`）与 **`3.01×`**（`29.08 vs 9.65 GB/s`；`16T` 为 `2.77×`）加速；规则结构力学矩阵 `Boeing/pwtk`（16T）上进阶格式 `SELL-4`（`pad=1.007×`）达 **`73.87 GB/s`（`11.87 GFLOP/s`）**，而在幂律图 `wiki-Talk` 上因 `3.152×` 零填充膨胀反跌至 `6.33 GB/s`（静态）。
- **全部 5 张 300 DPI 报告图表**：由 `python scripts/plot.py` 自动输出至资料仓库 [`report/figures/`](https://github.com/ZyZiyi/hpcg-docs/tree/main/report/figures)（`fig4_1` ~ `fig4_5`）。

> 完整的实验指标公式、预热与采样规范、数据出处及许可证信息请参见资料仓库中的 [`docs/benchmark_spec.md`](https://github.com/ZyZiyi/hpcg-docs/blob/main/docs/benchmark_spec.md) 与 [`docs/data_sources.md`](https://github.com/ZyZiyi/hpcg-docs/blob/main/docs/data_sources.md)。

---

## Upstream HPCG 3.1 README

########################################################
# High Performance Conjugate Gradient Benchmark (HPCG) #
########################################################

Jack Dongarra and Michael Heroux and Piotr Luszczek

Revision: 3.1

Date: March 28, 2019

## Introduction ##

HPCG is a software package that performs a fixed number of multigrid preconditioned
(using a symmetric Gauss-Seidel smoother) conjugate gradient (PCG) iterations using double
precision (64 bit) floating point values.

The HPCG rating is is a weighted GFLOP/s (billion floating operations per second) value
that is composed of the operations performed in the PCG iteration phase over
the time taken.  The overhead time of problem construction and any modifications to improve
performance are divided by 500 iterations (the amortization weight) and added to the runtime.

Integer arrays have global and local
scope (global indices are unique across the entire distributed memory system,
local indices are unique within a memory image).  Integer data for global/local
indices have three modes:

* 32/32 - global and local integers are 32-bit
* 64/32 - global integers are 64-bit, local are 32-bit
* 64/64 - global and local are 64-bit.

These various modes are required in order to address sufficiently big problems
if the range of indexing goes above 2^31 (roughly 2.1B), or to conserve storage
costs if the range of indexing is less than 2^31.

The  HPCG  software  package requires the availibility on your system of an
implementation of the  Message Passing Interface (MPI) if enabling the MPI
build of HPCG, and a compiler that supports OpenMP syntax. An implementation
compliant with MPI version 1.1 is sufficient.

## Installation ##

See the file `INSTALL` in this directory.

## Valid Runs ##

HPCG can be run in just a few minutes from start to finish.  However, official
runs must be at least 1800 seconds (30 minutes) as reported in the output file.
The Quick Path option is an exception for machines that are in production mode
prior to broad availability of an optimized version of HPCG 3.0 for a given platform.
In this situation (which should be confirmed by sending a note to the HPCG Benchmark
owners) the Quick Path option can be invoked by setting the run time parameter equal
to 0 (zero).

A valid run must also execute a problem size that is large enough so that data
arrays accessed in the CG iteration loop do not fit in the cache of the device
in a way that would be unrealistic in a real application setting.  Presently this
restriction means that the problem size should be large enough to occupy a
significant fraction of *main memory*, at least 1/4 of the total.

Future memory system architectures may require restatement of the specific memory
size requirements.  But the guiding principle will always be that the problem
size should reflect what would be reasonable for a real sparse iterative solver.

## Documentation ##

The source code documentation can be generated with a Doxygen (version 1.8 or
newer). In this directory type:

    doxygen tools/hpcg.dox

Doxygen will then generate various output formats in the `out` directory.

## Tuning ##

See the file `TUNING` in this directory.

## Bugs ##

Known problems and bugs with this release are documented in the file
`BUGS`.

## Further information ##

Check out  the website  http://www.hpcg-benchmark.org/ for the latest
information and performance results.
