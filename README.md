# HPCG SpMV / CSR 性能优化与 Roofline 分析（课程项目核心仓库）

> 本仓库为《计算机组成与体系结构》课程项目**核心仓库**，基于官方 [HPCG 3.1](https://github.com/hpcg-benchmark/hpcg)（commit `114602d`）fork，聚焦 **SpMV（稀疏矩阵向量乘）** 的 **CSR / 向量化（AVX2+FMA3）/ 多线程（OpenMP 与负载均衡）** 优化，以及不同稀疏度下的有效内存带宽与 **Roofline** 分析。

## 项目仓库索引

| 仓库角色 | 链接 | 说明 |
| :--- | :--- | :--- |
| **上游原始仓库** | https://github.com/hpcg-benchmark/hpcg | HPCG 3.1 官方参考实现（BSD-3-Clause） |
| **核心仓库（本仓库）** | https://github.com/ZyZiyi/hpcg | SpMV 优化代码、独立稀疏度微基准、构建/测试/复现与绘图脚本 |
| **资料仓库** | https://github.com/ZyZiyi/hpcg-docs | 项目规划、统一测法规范、数据来源与许可、实验日志、报告与 PPT |

## 实验平台与工具链（Windows 11 本地基准环境）

- **CPU**：Intel Core i7-14650HX（16 核 24 线程：8P + 8E；L2 24 MB；共享 L3 30 MB；AVX2 + FMA3）
- **内存**：32 GB DDR5-5600 双通道（理论峰值 89.6 GB/s）
- **OS / 工具链**：Windows 11 64-bit，MinGW-w64 `g++ 16.1.0`（OpenMP 5.2），`CMake 4.3.2`，`Ninja 1.13.2`，`Python 3.12`（`numpy`/`matplotlib`/`pandas`/`scipy`）

## 核心优化与评测路线（基础版 / 进阶版）

- **核心改动位置**：
  - `src/SpMV_CSR.hpp`：独立零依赖的可复用 CSR 容器与核函数库（64 字节对齐分配、`int64_t row_ptr` + `int32_t col_idx` + `double values`、`diag_pos` 对角线同步、以及分阶段 SpMV 核函数，供 HPCG 与 Step 3 独立微基准共用）。
  - `src/OptimizeProblem.cpp` / `src/SparseMatrix.hpp`：将原生二级指针行存储转换为连续 CSR（保留原始矩阵供 `ComputeMG_ref`/`ComputeSYMGS_ref` 使用），在 `InitializeSparseMatrix` 初始化并在 `DeleteMatrix` 释放 `A.optimizationData`，在 `ReplaceMatrixDiagonal` 同步 CSR 对角元以保证 `TestCG` 严格正确，并在 `OptimizeProblemMemoryUse` 如实上报额外内存占用。
  - `src/ComputeSPMV.cpp`：通过编译宏 `-DHPCG_SPMV_VARIANT=1..4` 切换多版本 SpMV 核函数（当前已完成阶段 1 `v1_csr` 标量 CSR 与阶段 2 `v2_csr_simd` AVX2+FMA3 向量化内核），保持 `A.isSpmvOptimized = true` 且全部通过 HPCG 4 项 V&V 验证。
- **独立评测与复现脚本**：
  - `scripts/build.ps1`：一键 CMake + Ninja + MinGW-w64 统一参数构建（支持 `-Variant v0_ref | v1_csr | ...` 与 `-Clean`，自动输出精确 SpMV 编译命令）。
  - `scripts/test.ps1`：一键 V&V 正确性冒烟测试（`32×32×32`，`1T`/`4T` 核验全部 4 项 `PASSED`，按构建目录隔离临时工作目录）。
  - `scripts/run_bench.ps1` & `scripts/parse_hpcg.py`：统一测法基准执行（内置 Windows 11 混合架构稳态控制：Win32 `SetProcessInformation` 关闭后台 EcoQoS、单线程动态绑定全部 P 核掩码 `GetLogicalProcessorInformationEx`、支持 `-CooldownSec`）、原始报告归档、4 项 V&V 校验及中位数/CV%/有效带宽/加速比自动汇总。
  - `bench/` & `scripts/plot.py`：独立多稀疏度 SpMV 微基准（带状 / 随机 / 长尾 / SuiteSparse 真实矩阵）、STREAM 带宽与 FP64 算力屋顶测试及自动画图脚本（Step 3 引入）。

## 快速构建、验证与基线/阶段 1–2 复现（Windows PowerShell 5.1 + MinGW-w64）

```powershell
# 1. 一键构建（切换 -Variant v0_ref | v1_csr | v2_csr_simd；PowerShell 5.1 的 CMake -D 引号已自动处理）
powershell -ExecutionPolicy Bypass -File scripts/build.ps1 -Clean -Variant v2_csr_simd

# 2. 一键 V&V 正确性快速校验（32x32x32，1T & 4T，核验 4/4 PASSED）
powershell -ExecutionPolicy Bypass -File scripts/test.ps1

# 3. 一键运行 104x104x104 统一受控评测（--rt=30，3 次重复，默认关闭 EcoQoS + 1T 绑全 P 核；可追加 -ArchiveDir 同步归档）
powershell -ExecutionPolicy Bypass -File scripts/run_bench.ps1 `
  -Variant v2_csr_simd -Nx 104 -Ny 104 -Nz 104 -RuntimeSec 30 -Repeats 3 -Threads "1" -CooldownSec 5
```

> 手动调用注意事项：`xhpcg.exe` 从当前工作目录读取 `hpcg.dat` 并写入结果；命令行传入 `nx ny nz` 时必须同时传入 `"--rt=<秒数>"`（否则静默进入 `quickPath`），且各维度须为 8 的倍数；PowerShell 5.1 中手动调 `cmake` 须给 `"-DCMAKE_POLICY_VERSION_MINIMUM=3.5"` 加引号；请确保 MinGW `bin/` 在 `PATH` 中。

## 已验证 HPCG 成绩（`104×104×104`，`--rt=30`，3 次重复中位数，受控统一测法）

> 统一稳态测法：`DisableEcoQoS=True`、`1T` 动态绑定全部 8 个 P 核（本机 `0xFFFF`）、`MT` 全核、`CooldownSec=5`、AC 接电 + Windows 11 平衡电源方案（详见资料仓库 [`logs/step2_hpcg_opt/`](https://github.com/ZyZiyi/hpcg-docs/tree/main/logs/step2_hpcg_opt) 与 [`notes/decision_log.md`](https://github.com/ZyZiyi/hpcg-docs/blob/main/notes/decision_log.md) D-008、D-009）。

| 配置 | 线程数 | SpMV GFLOP/s（中位数） | CV% | 单次耗时 (ms) | 有效带宽 CSR64 (GB/s) | 相对 `v0_ref_1T` 加速比 | V&V 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_ref_1T`（统一受控基线） | 1 | `2.4324` | `6.14%` | `24.50` | `15.70` | `1.000×` | 4/4 `PASSED` |
| `v0_ref_8T`（原版多线程参考） | 8 | `5.7140` | `2.80%` | `10.43` | `36.87` | `2.349×` | 4/4 `PASSED` |
| `v0_ref_16T`（原版多线程参考） | 16 | `5.4924` | `9.25%` | `10.85` | `35.44` | `2.258×` | 4/4 `PASSED` |
| `v0_ref_24T`（原版多线程参考） | 24 | `5.9911` | `3.42%` | `9.95` | `38.66` | `2.463×` | 4/4 `PASSED` |
| `v1_csr_1T`（阶段 1：标量 CSR） | 1 | `3.2578` | `3.56%` | `18.29` | `21.02` | `1.339×` | 4/4 `PASSED` |
| **`v2_csr_simd_1T`（阶段 2：CSR + AVX2/FMA3）** | **1** | **`3.9070`** | **`0.83%`** | **`15.25`** | **`25.21`** | **`1.606×`** | **4/4 `PASSED`** |

> - **阶段 1（`v1_csr`）**：通过在 `OptimizeProblem` 中构建 64 字节对齐连续 CSR 副本（保留原始数组供 `ComputeMG_ref`/`ComputeSYMGS_ref` 使用，额外占用 `0.37549 GB`，转换耗时 `0.083 s`），使 `ComputeSPMV` 绕过原版 `1,124,864` 行共 **225.0 万个**（`matrixValues`/`mtxIndL` 各 112.5 万个；加上 `mtxIndG` 共 337.5 万个）碎裂行级堆块与二级指针追踪，在不开启 SIMD 与多线程的前提下即带来 **+33.9%** 净加速（未改动对照组 `MG` 中位数偏差仅 `-2.3%`，按各轮 `SpMV/MG` 中位数计算的同频归一比值由 `1.0128` 提升至 `1.4124`，提升 **`1.395×`**），但随即触及单累加器 3 周期 `vaddsd` 延迟墙（`~3.40 GFLOP/s`）。
> - **阶段 2（`v2_csr_simd`）**：经 Raptor Lake P 核两轮受控 A/B 实测选型，采用 **2 路累加器 8-wide 硬件 `vgatherdpd` + `vfmadd231pd` + 4-wide 清理 + 显式直通 0..3 尾项**（8-wide 主循环仅 12 条指令，保留非 AVX2/FMA 标量回退），彻底冲破 `~3.40 GFLOP/s` 标量延迟墙：单线程中位数跃升至 **`3.9070 GFLOP/s`**（`CV=0.83%`，`BW(CSR64)=25.21 GB/s`，相对 `v0_ref_1T` 加速 **`1.606×`**、相对 `v1_csr_1T` 再提速 **`1.199×`**；该批连续热态运行下未改动对照组 `MG` 偏低 `7%–9%`，导致受 `MG` 占 89% 主导的 HPCG 端到端总分为 `2.3322`，但同轮 `SpMV/MG` 中位数仍达 `1.7988`，较 `v0`/`v1` 提升 **`1.776×`** / **`1.274×`**，说明 raw `1.606×` 为保守下界），且单线程性能已逼近单核 DDR5 访存带宽平台，为阶段 3–4 多线程并行拉满多核通道带宽奠定基础。Step 1 未关闭 EcoQoS 的初始基线归档仍完整保留在资料仓库 [`logs/step1_baseline/`](https://github.com/ZyZiyi/hpcg-docs/tree/main/logs/step1_baseline)。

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
