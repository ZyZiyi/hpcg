/*!
 @file fp64_peak.cpp

 Pure register-resident AVX2+FMA3 FP64 sustained peak microbenchmark.
 - 12 independent __m256d accumulators (v0..v11)
 - 2 constant multipliers (vmul0, vmul1) + 2 constant addends (vadd0, vadd1)
   -> 16 YMM registers total, ZERO spills, ZERO memory traffic in hot loop
 - Inner loop unrolled 4x -> 48 vfmadd231pd = 384 FP64 FLOPs per iteration
 - Adaptive inner_iters targeting sustained steady-state (~35 ms/sample)
 - Dual timer: std::chrono::steady_clock + fenced __rdtsc()
*/

#include "../src/SpMV_CSR.hpp"
#include "bench_common.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct Options {
  int threads = 1;
  std::string pin_str = "none";
  std::string affinity_hex;
  int warmup = 5;
  int samples = 30;
  double target_ms = 35.0;
  std::string csv_path;
  std::string label = "default";
  bool disable_eco = true;
  bool pcore_1t_auto = true;
};

void print_usage(const char * prog) {
  std::fprintf(stderr,
      "Usage: %s [options]\n"
      "  --threads <t>             OpenMP thread count (default: 1)\n"
      "  --pin none|pcore_phys|pcore_smt|compact (default: none)\n"
      "  --affinity-hex <hex>      Explicit process affinity mask (e.g. 0x00FFFF)\n"
      "  --warmup <w>              Warmup samples (default: 5)\n"
      "  --samples <s>             Timed samples (default: 30)\n"
      "  --target-ms <ms>          Target sustained sample duration in ms (default: 35.0)\n"
      "  --csv <path>              Append results to CSV file\n"
      "  --label <str>             Label written to CSV (default: default)\n"
      "  --no-disable-ecoqos       Skip Win32 DisableEcoQoS\n"
      "  --no-pcore-1t-auto        Do not auto-bind 1T to P-cores\n",
      prog);
}

bool parse_i64(const char * s, int64_t & out) {
  if (!s || *s == '\0') return false;
  errno = 0;
  char * endp = nullptr;
  long long v = std::strtoll(s, &endp, 10);
  if (errno != 0 || !endp || *endp != '\0') return false;
  out = static_cast<int64_t>(v);
  return true;
}

bool parse_double(const char * s, double & out) {
  if (!s || *s == '\0') return false;
  errno = 0;
  char * endp = nullptr;
  double v = std::strtod(s, &endp);
  if (errno != 0 || !endp || *endp != '\0' || !std::isfinite(v)) return false;
  out = v;
  return true;
}

bool parse_args(int argc, char ** argv, Options & opt) {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    auto need_val = [&](const char * name) -> const char * {
      if (i + 1 >= argc) {
        std::fprintf(stderr, "Missing value for %s\n", name);
        return nullptr;
      }
      return argv[++i];
    };
    if (a == "--help" || a == "-h") {
      print_usage(argv[0]);
      std::exit(0);
    } else if (a == "--threads") {
      int64_t t = 0;
      const char * v = need_val("--threads");
      if (!v || !parse_i64(v, t) || t < 1 || t > 1024) return false;
      opt.threads = static_cast<int>(t);
    } else if (a == "--pin") {
      const char * v = need_val("--pin");
      if (!v) return false;
      opt.pin_str = v;
    } else if (a == "--affinity-hex") {
      const char * v = need_val("--affinity-hex");
      if (!v) return false;
      opt.affinity_hex = v;
    } else if (a == "--warmup") {
      int64_t w = 0;
      const char * v = need_val("--warmup");
      if (!v || !parse_i64(v, w) || w < 0 || w > (std::numeric_limits<int>::max)()) return false;
      opt.warmup = static_cast<int>(w);
    } else if (a == "--samples") {
      int64_t s = 0;
      const char * v = need_val("--samples");
      if (!v || !parse_i64(v, s) || s < 1 || s > (std::numeric_limits<int>::max)()) return false;
      opt.samples = static_cast<int>(s);
    } else if (a == "--target-ms") {
      const char * v = need_val("--target-ms");
      if (!v || !parse_double(v, opt.target_ms) || opt.target_ms <= 0.0) return false;
    } else if (a == "--csv") {
      const char * v = need_val("--csv");
      if (!v) return false;
      opt.csv_path = v;
    } else if (a == "--label") {
      const char * v = need_val("--label");
      if (!v) return false;
      opt.label = v;
    } else if (a == "--no-disable-ecoqos") {
      opt.disable_eco = false;
    } else if (a == "--no-pcore-1t-auto") {
      opt.pcore_1t_auto = false;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
      return false;
    }
  }
  return true;
}

#if SPMV_HAVE_AVX2_FMA
static constexpr double kFlopsPerIter = 384.0; // 48 vfmadd231pd * 4 double * 2 FLOP

#if defined(__GNUC__) || defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
double fp64_peak_kernel(int64_t iters, double seed) {
  __m256d v0  = _mm256_set1_pd(seed + 0.00);
  __m256d v1  = _mm256_set1_pd(seed + 0.01);
  __m256d v2  = _mm256_set1_pd(seed + 0.02);
  __m256d v3  = _mm256_set1_pd(seed + 0.03);
  __m256d v4  = _mm256_set1_pd(seed + 0.04);
  __m256d v5  = _mm256_set1_pd(seed + 0.05);
  __m256d v6  = _mm256_set1_pd(seed + 0.06);
  __m256d v7  = _mm256_set1_pd(seed + 0.07);
  __m256d v8  = _mm256_set1_pd(seed + 0.08);
  __m256d v9  = _mm256_set1_pd(seed + 0.09);
  __m256d v10 = _mm256_set1_pd(seed + 0.10);
  __m256d v11 = _mm256_set1_pd(seed + 0.11);

  __m256d vmul0 = _mm256_set1_pd(1.0 + 1e-12);
  __m256d vmul1 = _mm256_set1_pd(1.0 + 2e-12);
  __m256d vadd0 = _mm256_set1_pd(1e-12);
  __m256d vadd1 = _mm256_set1_pd(1.5e-12);

#if defined(__GNUC__) || defined(__clang__)
  // Prevent constant propagation of loop-invariant multiplier/addend pairs
  asm volatile("" : "+x"(vmul0), "+x"(vmul1), "+x"(vadd0), "+x"(vadd1));
#endif

  for (int64_t i = 0; i < iters; ++i) {
    // Round 1
    v0  = _mm256_fmadd_pd(vmul0, vadd0, v0);
    v1  = _mm256_fmadd_pd(vmul0, vadd0, v1);
    v2  = _mm256_fmadd_pd(vmul0, vadd0, v2);
    v3  = _mm256_fmadd_pd(vmul0, vadd0, v3);
    v4  = _mm256_fmadd_pd(vmul0, vadd0, v4);
    v5  = _mm256_fmadd_pd(vmul0, vadd0, v5);
    v6  = _mm256_fmadd_pd(vmul1, vadd1, v6);
    v7  = _mm256_fmadd_pd(vmul1, vadd1, v7);
    v8  = _mm256_fmadd_pd(vmul1, vadd1, v8);
    v9  = _mm256_fmadd_pd(vmul1, vadd1, v9);
    v10 = _mm256_fmadd_pd(vmul1, vadd1, v10);
    v11 = _mm256_fmadd_pd(vmul1, vadd1, v11);
    // Round 2
    v0  = _mm256_fmadd_pd(vmul0, vadd0, v0);
    v1  = _mm256_fmadd_pd(vmul0, vadd0, v1);
    v2  = _mm256_fmadd_pd(vmul0, vadd0, v2);
    v3  = _mm256_fmadd_pd(vmul0, vadd0, v3);
    v4  = _mm256_fmadd_pd(vmul0, vadd0, v4);
    v5  = _mm256_fmadd_pd(vmul0, vadd0, v5);
    v6  = _mm256_fmadd_pd(vmul1, vadd1, v6);
    v7  = _mm256_fmadd_pd(vmul1, vadd1, v7);
    v8  = _mm256_fmadd_pd(vmul1, vadd1, v8);
    v9  = _mm256_fmadd_pd(vmul1, vadd1, v9);
    v10 = _mm256_fmadd_pd(vmul1, vadd1, v10);
    v11 = _mm256_fmadd_pd(vmul1, vadd1, v11);
    // Round 3
    v0  = _mm256_fmadd_pd(vmul0, vadd0, v0);
    v1  = _mm256_fmadd_pd(vmul0, vadd0, v1);
    v2  = _mm256_fmadd_pd(vmul0, vadd0, v2);
    v3  = _mm256_fmadd_pd(vmul0, vadd0, v3);
    v4  = _mm256_fmadd_pd(vmul0, vadd0, v4);
    v5  = _mm256_fmadd_pd(vmul0, vadd0, v5);
    v6  = _mm256_fmadd_pd(vmul1, vadd1, v6);
    v7  = _mm256_fmadd_pd(vmul1, vadd1, v7);
    v8  = _mm256_fmadd_pd(vmul1, vadd1, v8);
    v9  = _mm256_fmadd_pd(vmul1, vadd1, v9);
    v10 = _mm256_fmadd_pd(vmul1, vadd1, v10);
    v11 = _mm256_fmadd_pd(vmul1, vadd1, v11);
    // Round 4
    v0  = _mm256_fmadd_pd(vmul0, vadd0, v0);
    v1  = _mm256_fmadd_pd(vmul0, vadd0, v1);
    v2  = _mm256_fmadd_pd(vmul0, vadd0, v2);
    v3  = _mm256_fmadd_pd(vmul0, vadd0, v3);
    v4  = _mm256_fmadd_pd(vmul0, vadd0, v4);
    v5  = _mm256_fmadd_pd(vmul0, vadd0, v5);
    v6  = _mm256_fmadd_pd(vmul1, vadd1, v6);
    v7  = _mm256_fmadd_pd(vmul1, vadd1, v7);
    v8  = _mm256_fmadd_pd(vmul1, vadd1, v8);
    v9  = _mm256_fmadd_pd(vmul1, vadd1, v9);
    v10 = _mm256_fmadd_pd(vmul1, vadd1, v10);
    v11 = _mm256_fmadd_pd(vmul1, vadd1, v11);
  }

  const __m256d s0 = _mm256_add_pd(_mm256_add_pd(v0, v1), _mm256_add_pd(v2, v3));
  const __m256d s1 = _mm256_add_pd(_mm256_add_pd(v4, v5), _mm256_add_pd(v6, v7));
  const __m256d s2 = _mm256_add_pd(_mm256_add_pd(v8, v9), _mm256_add_pd(v10, v11));
  return spmv_csr::detail::hsum256_pd(_mm256_add_pd(_mm256_add_pd(s0, s1), s2));
}
#else
static constexpr double kFlopsPerIter = 96.0; // 48 scalar FMAs * 2 FLOP

double fp64_peak_kernel(int64_t iters, double seed) {
  double v[12];
  for (int k = 0; k < 12; ++k) v[k] = seed + k * 0.01;
  volatile double m0 = 1.0 + 1e-12;
  volatile double a0 = 1e-12;
  const double cm0 = m0;
  const double ca0 = a0;
  for (int64_t i = 0; i < iters; ++i) {
    for (int r = 0; r < 4; ++r) {
      for (int k = 0; k < 12; ++k) {
        v[k] = std::fma(cm0, ca0, v[k]);
      }
    }
  }
  double sum = 0.0;
  for (int k = 0; k < 12; ++k) sum += v[k];
  return sum;
}
#endif

struct SampleResult {
  double sec = 0.0;
  uint64_t tsc_cycles = 0;
  double sink = 0.0;
};

SampleResult run_peak_sample(int64_t inner_iters, int active_threads) {
  (void)active_threads;
  SampleResult res;
  double t0 = 0.0;
  double t1 = 0.0;
  uint64_t c0 = 0;
  uint64_t c1 = 0;
  double sum_sink = 0.0;

#ifdef _OPENMP
  #pragma omp parallel reduction(+:sum_sink)
  {
    const int tid = omp_get_thread_num();
    const double seed = 1.0 + static_cast<double>(tid) * 1e-5;
    #pragma omp barrier
    #pragma omp single
    {
      c0 = bench::read_tsc_fenced();
      t0 = bench::now_sec();
    }
    const double local = fp64_peak_kernel(inner_iters, seed);
    sum_sink += local;
    #pragma omp barrier
    #pragma omp single
    {
      t1 = bench::now_sec();
      c1 = bench::read_tsc_fenced();
    }
  }
#else
  c0 = bench::read_tsc_fenced();
  t0 = bench::now_sec();
  sum_sink = fp64_peak_kernel(inner_iters, 1.0);
  t1 = bench::now_sec();
  c1 = bench::read_tsc_fenced();
#endif

  res.sec = t1 - t0;
  res.tsc_cycles = (c1 >= c0) ? (c1 - c0) : 0ULL;
  res.sink = sum_sink;
  return res;
}

} // namespace

int main(int argc, char ** argv) {
  Options opt;
  if (!parse_args(argc, argv, opt)) {
    print_usage(argv[0]);
    return 1;
  }

  bool pin_valid = false;
  const spmv_csr::PinPolicy pin_policy =
      spmv_csr::parse_pin_policy(opt.pin_str.c_str(), spmv_csr::PinPolicy::None, &pin_valid);
  if (!pin_valid) {
    std::fprintf(stderr, "Invalid --pin '%s'\n", opt.pin_str.c_str());
    return 1;
  }

  uint64_t explicit_mask = 0;
  if (!opt.affinity_hex.empty()) {
    if (!bench::parse_hex_mask(opt.affinity_hex, explicit_mask)) {
      std::fprintf(stderr, "Invalid --affinity-hex '%s'\n", opt.affinity_hex.c_str());
      return 1;
    }
  }

#ifdef _OPENMP
  omp_set_num_threads(opt.threads);
  const int active_threads = omp_get_max_threads();
#else
  const int active_threads = 1;
#endif

  const bench::ProcessControlResult ctl =
      bench::apply_bench_process_controls(opt.disable_eco, explicit_mask, opt.pcore_1t_auto);
  if (!bench::verify_bench_configuration(opt.threads, explicit_mask, ctl)) return 1;
  if (pin_policy != spmv_csr::PinPolicy::None) {
    const int rc = spmv_csr::pin_omp_threads(pin_policy);
    if (rc != opt.threads) {
      std::fprintf(stderr, "pin_omp_threads(%s) failed or unsupported\n", spmv_csr::pin_policy_name(pin_policy));
      return 1;
    }
  }

  const double tsc_ghz = bench::calibrate_tsc_ghz(25);
  const std::string affinity_hex = bench::format_hex_mask(ctl.effective_affinity_mask);
  const std::string pin_name = spmv_csr::pin_policy_name(pin_policy);

  // Adaptive inner_iters targeting ~target_ms per sample
  int64_t inner_iters = 100000;
  double probe_ms = 0.0;
  for (int attempt = 0; attempt < 24; ++attempt) {
    const SampleResult sr = run_peak_sample(inner_iters, active_threads);
    bench::consume_sink(sr.sink);
    probe_ms = sr.sec * 1e3;
    if (probe_ms >= 3.0 || inner_iters >= (1LL << 32)) {
      break;
    }
    inner_iters *= 2;
  }
  if (probe_ms > 0.0) {
    const double scaled = static_cast<double>(inner_iters) * (opt.target_ms / probe_ms);
    inner_iters = std::clamp<int64_t>(static_cast<int64_t>(std::llround(scaled)), 1000, (1LL << 32));
  }

  // Warmup samples
  double total_sink = 0.0;
  for (int w = 0; w < opt.warmup; ++w) {
    const SampleResult sr = run_peak_sample(inner_iters, active_threads);
    total_sink += sr.sink;
  }

  std::vector<double> wall_sec;
  std::vector<double> tsc_cycles;
  wall_sec.reserve(static_cast<size_t>(opt.samples));
  tsc_cycles.reserve(static_cast<size_t>(opt.samples));
  for (int s = 0; s < opt.samples; ++s) {
    const SampleResult sr = run_peak_sample(inner_iters, active_threads);
    total_sink += sr.sink;
    wall_sec.push_back(sr.sec);
    tsc_cycles.push_back(static_cast<double>(sr.tsc_cycles));
  }
  bench::consume_sink(total_sink);

  const double total_flops = static_cast<double>(active_threads) * static_cast<double>(inner_iters) * kFlopsPerIter;
  const bench::Stats st = bench::compute_stats(wall_sec);
  const bench::Stats cst = bench::compute_stats(tsc_cycles);

  const double median_ms = st.median * 1e3;
  const double min_ms = st.min_val * 1e3;
  const double mean_ms = st.mean * 1e3;
  const double gflops_med = (st.median > 0.0) ? (total_flops / (st.median * 1e9)) : 0.0;
  const double gflops_max = (st.min_val > 0.0) ? (total_flops / (st.min_val * 1e9)) : 0.0;
  const double gflops_mean = (st.mean > 0.0) ? (total_flops / (st.mean * 1e9)) : 0.0;
  const double est_core_ghz_1t = (SPMV_HAVE_AVX2_FMA && active_threads == 1) ? (gflops_med / 16.0) : 0.0;
  const double flops_per_tsc_cycle = (cst.median > 0.0) ? (total_flops / cst.median) : 0.0;

  std::printf("=== FP64 Peak (AVX2+FMA=%d) | label=%s | threads=%d | pin=%s | affinity=%s | ecoqos_off=%d ===\n",
      SPMV_HAVE_AVX2_FMA, opt.label.c_str(), active_threads, pin_name.c_str(),
      affinity_hex.c_str(), ctl.ecoqos_disabled ? 1 : 0);
  std::printf("  iters=%lld med=%.3f ms GFLOP/s=%.2f (max=%.2f mean=%.2f) CV=%.2f%% tsc=%.3f GHz est_1t_GHz=%.3f FLOP/tsc=%.2f\n",
      static_cast<long long>(inner_iters), median_ms, gflops_med, gflops_max, gflops_mean,
      st.cv_pct, tsc_ghz, est_core_ghz_1t, flops_per_tsc_cycle);

  if (!opt.csv_path.empty()) {
    const std::string header =
        "label,threads,pin_policy,affinity_hex,ecoqos_disabled,inner_iters,samples,"
        "median_ms,min_ms,mean_ms,cv_pct,gflops_median,gflops_max,gflops_mean,"
        "tsc_ghz,est_core_ghz_1t,flops_per_tsc_cycle";
    std::ofstream ofs = bench::open_csv_append(opt.csv_path, header);
    ofs << bench::csv_escape(opt.label) << ","
        << active_threads << ","
        << pin_name << ","
        << affinity_hex << ","
        << (ctl.ecoqos_disabled ? 1 : 0) << ","
        << inner_iters << ","
        << opt.samples << ","
        << std::fixed << std::setprecision(6) << median_ms << ","
        << std::fixed << std::setprecision(6) << min_ms << ","
        << std::fixed << std::setprecision(6) << mean_ms << ","
        << std::fixed << std::setprecision(3) << st.cv_pct << ","
        << std::fixed << std::setprecision(3) << gflops_med << ","
        << std::fixed << std::setprecision(3) << gflops_max << ","
        << std::fixed << std::setprecision(3) << gflops_mean << ","
        << std::fixed << std::setprecision(4) << tsc_ghz << ","
        << std::fixed << std::setprecision(4) << est_core_ghz_1t << ","
        << std::fixed << std::setprecision(4) << flops_per_tsc_cycle
        << "\n";
    ofs.flush();
  }

  return 0;
}
