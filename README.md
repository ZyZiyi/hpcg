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
  - `src/OptimizeProblem.cpp` / `src/SparseMatrix.hpp`：将原生二级指针行存储转换为连续 CSR（及多线程 NNZ 切分元数据），并确保 `A.optimizationData` 正确初始化与释放。
  - `src/ComputeSPMV.cpp`：实现可切换的多版本 SpMV 核函数（标量 CSR、AVX2/FMA3 SIMD、OpenMP + 负载均衡），保持 `A.isSpmvOptimized = true` 且全部通过 HPCG V&V 验证。
- **独立评测与复现脚本**：
  - `scripts/build.ps1`：一键 CMake + Ninja + MinGW-w64 统一参数构建（支持 `-Variant` 与 `-Clean`，自动输出精确 SpMV 编译命令）。
  - `scripts/test.ps1`：一键 V&V 正确性冒烟测试（`32×32×32`，`1T`/`4T` 核验全部 4 项 `PASSED`）。
  - `scripts/run_bench.ps1` & `scripts/parse_hpcg.py`：统一测法基准执行、原始报告归档、4 项 V&V 校验及中位数/CV%/有效带宽/加速比自动汇总。
  - `bench/` & `scripts/plot.py`：独立多稀疏度 SpMV 微基准（带状 / 随机 / 长尾 / SuiteSparse 真实矩阵）、STREAM 带宽与 FP64 算力屋顶测试及自动画图脚本（Step 3 引入）。

## 快速构建、验证与基线复现（Windows PowerShell 5.1 + MinGW-w64）

```powershell
# 1. 一键构建（注意：PowerShell 5.1 传 CMake -D 参数已由脚本自动处理引号）
powershell -ExecutionPolicy Bypass -File scripts/build.ps1 -Clean -Variant v0_ref

# 2. 一键 V&V 正确性快速校验（32x32x32，1T & 4T）
powershell -ExecutionPolicy Bypass -File scripts/test.ps1

# 3. 一键运行 104x104x104 统一基线评测（--rt=30，3 次重复，1/8/16/24 线程）
powershell -ExecutionPolicy Bypass -File scripts/run_bench.ps1 `
  -Variant v0_ref -Nx 104 -Ny 104 -Nz 104 -RuntimeSec 30 -Repeats 3 -Threads "1,8,16,24"
```

> 手动调用注意事项：`xhpcg.exe` 从当前工作目录读取 `hpcg.dat` 并写入结果；命令行传入 `nx ny nz` 时必须同时传入 `"--rt=<秒数>"`（否则静默进入 `quickPath`），且各维度须为 8 的倍数；PowerShell 5.1 中手动调 `cmake` 须给 `"-DCMAKE_POLICY_VERSION_MINIMUM=3.5"` 加引号；请确保 MinGW `bin/` 在 `PATH` 中。

## Step 1 已验证基线成绩（`v0_ref`，`104×104×104`，`--rt=30`，3 次重复中位数）

| 配置（`ComputeSPMV_ref`） | 线程数 | SpMV GFLOP/s（中位数） | CV% | 单次耗时 (ms) | 有效带宽 CSR64 (GB/s) | 相对 1T 加速比 | V&V 状态 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `v0_ref_1T`（基线） | 1 | `1.9819` | `3.37%` | `30.06` | `12.79` | `1.00×` | 4/4 `PASSED` |
| `v0_ref_8T` | 8 | `5.3031` | `1.43%` | `11.24` | `34.22` | `2.68×` | 4/4 `PASSED` |
| `v0_ref_16T` | 16 | `5.8464` | `0.47%` | `10.19` | `37.73` | `2.95×` | 4/4 `PASSED` |
| `v0_ref_24T` | 24 | `6.0202` | `0.67%` | `9.90` | `38.85` | `3.04×` | 4/4 `PASSED` |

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
