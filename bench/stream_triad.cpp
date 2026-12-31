/*!
 @file stream_triad.cpp

 Multi-level STREAM Triad microbenchmark (based on a variant of the STREAM
 benchmark code by John D. McCalpin, STREAM License item 3b):
   a[i] = b[i] + scalar * c[i]   (24 B/elem = 2 reads + 1 write, SI GB/s)

 Features:
 - 64-byte aligned arrays via spmv_csr::aligned_new_array
 - OpenMP First-Touch initialization
 - Win32 EcoQoS disable + hybrid-CPU P/E-core affinity & thread pinning
 - std::chrono::steady_clock timer with adaptive batching (>= 15 ms/sample)
 - Exact result checksum verification (max_rel_err < 1e-12, NaN/Inf guarded)
 - Modes: levels (L1/L2/L3/DRAM + non-temporal DRAM_NT) and sweep (64 KiB .. 384 MiB)
   Note: On i7-14650HX (2 MB private L2/P-core, 24 MB total L2, 30 MB shared L3),
   1T private L2 is measured by WS_1M in sweep mode while L2_4M spills to L3;
   at 16T, L3_12M (12 MiB < 24 MB total L2) measures aggregate L2 and L3_24M measures L3.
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
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

struct SizeSpec {
  std::string label;
  int64_t n_elems;
  bool non_temporal = false;
};

struct Options {
  std::string mode = "levels";
  int64_t custom_n = 0;
  int threads = 1;
  std::string pin_str = "none";
  std::string affinity_hex;
  int warmup = 5;
  int samples = 30;
  double target_ms = 15.0;
  std::string csv_path;
  bool disable_eco = true;
  bool pcore_1t_auto = true;
};

void print_usage(const char * prog) {
  std::fprintf(stderr,
      "Usage: %s [options]\n"
      "  --mode levels|sweep       Benchmark mode (default: levels)\n"
      "  --n <count>               Override with a single custom element count\n"
      "  --threads <t>             OpenMP thread count (default: 1)\n"
      "  --pin none|pcore_phys|pcore_smt|compact (default: none)\n"
      "  --affinity-hex <hex>      Explicit process affinity mask (e.g. 0x00FFFF)\n"
      "  --warmup <w>              Warmup samples (default: 5)\n"
      "  --samples <s>             Timed samples (default: 30)\n"
      "  --target-ms <ms>          Adaptive batch target per sample (default: 15.0)\n"
      "  --csv <path>              Append results to CSV file\n"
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
    } else if (a == "--mode") {
      const char * v = need_val("--mode");
      if (!v) return false;
      opt.mode = v;
    } else if (a == "--n") {
      const char * v = need_val("--n");
      if (!v || !parse_i64(v, opt.custom_n) || opt.custom_n <= 0) return false;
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
    } else if (a == "--no-disable-ecoqos") {
      opt.disable_eco = false;
    } else if (a == "--no-pcore-1t-auto") {
      opt.pcore_1t_auto = false;
    } else {
      std::fprintf(stderr, "Unknown argument: %s\n", a.c_str());
      return false;
    }
  }
  if (opt.mode != "levels" && opt.mode != "sweep") {
    std::fprintf(stderr, "Invalid --mode '%s' (expected levels or sweep)\n", opt.mode.c_str());
    return false;
  }
  return true;
}

void run_triad_batch(
    double * SPMV_RESTRICT a,
    const double * SPMV_RESTRICT b,
    const double * SPMV_RESTRICT c,
    double scalar,
    int64_t n,
    int reps,
    bool non_temporal = false) {
#if SPMV_HAVE_AVX2_FMA
  if (non_temporal) {
    const int64_t n_vec = n & ~static_cast<int64_t>(3);
    const __m256d vscalar = _mm256_set1_pd(scalar);
#ifdef _OPENMP
    #pragma omp parallel
    {
      const int tid = omp_get_thread_num();
      const int nth = omp_get_num_threads();
      const int64_t vec_blocks = n_vec / 4;
      const int64_t blk_lo = (vec_blocks * tid) / nth;
      const int64_t blk_hi = (vec_blocks * (tid + 1)) / nth;
      const int64_t lo = blk_lo * 4;
      const int64_t hi = blk_hi * 4;
      for (int rep = 0; rep < reps; ++rep) {
        for (int64_t i = lo; i < hi; i += 4) {
          const __m256d vb = _mm256_load_pd(b + i);
          const __m256d vc = _mm256_load_pd(c + i);
          const __m256d va = _mm256_fmadd_pd(vscalar, vc, vb);
          _mm256_stream_pd(a + i, va);
        }
        if (tid == nth - 1) {
          for (int64_t i = n_vec; i < n; ++i) {
            a[i] = b[i] + scalar * c[i];
          }
        }
        _mm_sfence();
        bench::compiler_memory_barrier(a);
      }
    }
#else
    for (int rep = 0; rep < reps; ++rep) {
      for (int64_t i = 0; i < n_vec; i += 4) {
        const __m256d vb = _mm256_load_pd(b + i);
        const __m256d vc = _mm256_load_pd(c + i);
        const __m256d va = _mm256_fmadd_pd(vscalar, vc, vb);
        _mm256_stream_pd(a + i, va);
      }
      for (int64_t i = n_vec; i < n; ++i) {
        a[i] = b[i] + scalar * c[i];
      }
      _mm_sfence();
      bench::compiler_memory_barrier(a);
    }
#endif
    return;
  }
#else
  (void)non_temporal;
#endif
#ifdef _OPENMP
  #pragma omp parallel
  {
    const int tid = omp_get_thread_num();
    const int nth = omp_get_num_threads();
    const int64_t lo = (n * tid) / nth;
    const int64_t hi = (n * (tid + 1)) / nth;
    for (int rep = 0; rep < reps; ++rep) {
      for (int64_t i = lo; i < hi; ++i) {
        a[i] = b[i] + scalar * c[i];
      }
      bench::compiler_memory_barrier(a);
    }
  }
#else
  for (int rep = 0; rep < reps; ++rep) {
    for (int64_t i = 0; i < n; ++i) {
      a[i] = b[i] + scalar * c[i];
    }
    bench::compiler_memory_barrier(a);
  }
#endif
}

int choose_adaptive_reps(
    double * a,
    const double * b,
    const double * c,
    double scalar,
    int64_t n,
    double target_ms,
    bool non_temporal = false) {
  // Brief untimed wakeup so thread-pool spin/wakeup cost does not bias reps
  run_triad_batch(a, b, c, scalar, n, 2, non_temporal);
  int reps = 1;
  double dt_ms = 0.0;
  for (int attempt = 0; attempt < 24; ++attempt) {
    const double t0 = bench::now_sec();
    run_triad_batch(a, b, c, scalar, n, reps, non_temporal);
    const double t1 = bench::now_sec();
    dt_ms = (t1 - t0) * 1e3;
    if (dt_ms >= 2.0 || reps >= 500000) {
      break;
    }
    reps *= 2;
  }
  if (dt_ms <= 0.0) {
    return reps;
  }
  const double ms_per_rep = dt_ms / static_cast<double>(reps);
  const int64_t est = static_cast<int64_t>(std::ceil(target_ms / ms_per_rep));
  return static_cast<int>(std::clamp<int64_t>(est, 1, 1000000));
}

std::vector<SizeSpec> get_size_specs(const Options & opt) {
  if (opt.custom_n > 0) {
    return {{"CUSTOM_" + std::to_string(opt.custom_n), opt.custom_n, false}};
  }
  if (opt.mode == "levels") {
    return {
        {"L1_64K", 2730, false},
        {"L2_4M", 174762, false},
        {"L3_12M", 524288, false},
        {"L3_24M", 1048576, false},
        {"DRAM_384M", 16777216, false},
#if SPMV_HAVE_AVX2_FMA
        {"DRAM_384M_NT", 16777216, true},
#endif
    };
  }
  // Fine-grained sweep: 64 KiB .. 384 MiB
  return {
      {"WS_64K", 2730, false},
      {"WS_256K", 10922, false},
      {"WS_1M", 43690, false},
      {"WS_4M", 174762, false},
      {"WS_8M", 349525, false},
      {"WS_12M", 524288, false},
      {"WS_20M", 873813, false},
      {"WS_24M", 1048576, false},
      {"WS_32M", 1398101, false},
      {"WS_64M", 2796202, false},
      {"WS_128M", 5592405, false},
      {"WS_384M", 16777216, false},
  };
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

  const std::string affinity_hex = bench::format_hex_mask(ctl.effective_affinity_mask);
  const std::string pin_name = spmv_csr::pin_policy_name(pin_policy);
  const std::string csv_header =
      "label,n_elems,working_set_mib,working_set_mb,threads,pin_policy,affinity_hex,"
      "ecoqos_disabled,reps_per_sample,samples,median_ms,min_ms,mean_ms,cv_pct,"
      "bw_median_gbs,bw_max_gbs,bw_mean_gbs,max_rel_err";

  std::ofstream csv_ofs;
  if (!opt.csv_path.empty()) {
    csv_ofs = bench::open_csv_append(opt.csv_path, csv_header);
  }

  const auto sizes = get_size_specs(opt);
  const double scalar = 3.0;
  bool all_ok = true;

  std::printf("=== STREAM Triad (variant of McCalpin STREAM) | mode=%s | threads=%d | pin=%s | affinity=%s | ecoqos_off=%d ===\n",
      opt.mode.c_str(), active_threads, pin_name.c_str(), affinity_hex.c_str(),
      ctl.ecoqos_disabled ? 1 : 0);

  for (const auto & spec : sizes) {
    const int64_t n = spec.n_elems;
    const size_t nu = static_cast<size_t>(n);
    const double bytes = 24.0 * static_cast<double>(n);
    const double ws_mib = bytes / (1024.0 * 1024.0);
    const double ws_mb = bytes / 1e6;

    double * a = spmv_csr::aligned_new_array<double>(nu);
    double * b = spmv_csr::aligned_new_array<double>(nu);
    double * c = spmv_csr::aligned_new_array<double>(nu);

    // First-Touch initialization across OpenMP threads
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < n; ++i) {
      a[i] = 0.0;
      b[i] = 1.0 + static_cast<double>(i % 1024) * 1e-3;
      c[i] = 2.0 + static_cast<double>(i % 997) * 1e-3;
    }

    const int reps = choose_adaptive_reps(a, b, c, scalar, n, opt.target_ms, spec.non_temporal);

    for (int w = 0; w < opt.warmup; ++w) {
      run_triad_batch(a, b, c, scalar, n, reps, spec.non_temporal);
    }

    std::vector<double> per_rep_sec;
    per_rep_sec.reserve(static_cast<size_t>(opt.samples));
    for (int s = 0; s < opt.samples; ++s) {
      const double t0 = bench::now_sec();
      run_triad_batch(a, b, c, scalar, n, reps, spec.non_temporal);
      const double t1 = bench::now_sec();
      per_rep_sec.push_back((t1 - t0) / static_cast<double>(reps));
    }

    // Consume output and verify exact numerical result
    double max_rel_err = 0.0;
    double checksum_sink = 0.0;
#ifdef _OPENMP
    #pragma omp parallel for schedule(static) reduction(max:max_rel_err) reduction(+:checksum_sink)
#endif
    for (int64_t i = 0; i < n; ++i) {
      const double expected = (1.0 + static_cast<double>(i % 1024) * 1e-3)
          + scalar * (2.0 + static_cast<double>(i % 997) * 1e-3);
      if (!std::isfinite(a[i])) {
        max_rel_err = std::numeric_limits<double>::infinity();
      } else {
        const double denom = std::max(std::fabs(expected), 1e-30);
        const double err = std::fabs(a[i] - expected) / denom;
        if (err > max_rel_err) {
          max_rel_err = err;
        }
      }
      if ((i & 1023) == 0) {
        checksum_sink += a[i];
      }
    }
    bench::consume_sink(checksum_sink);

    const bench::Stats st = bench::compute_stats(per_rep_sec);
    const double median_ms = st.median * 1e3;
    const double min_ms = st.min_val * 1e3;
    const double mean_ms = st.mean * 1e3;
    const double bw_med = bench::calc_bw_gbs(bytes, st.median);
    const double bw_max = bench::calc_bw_gbs(bytes, st.min_val);
    const double bw_mean = bench::calc_bw_gbs(bytes, st.mean);

    std::printf("  %-10s N=%10lld WS=%7.2f MiB (%7.2f MB) reps=%6d med=%8.4f ms BW=%7.2f GB/s (max=%7.2f) CV=%5.2f%% err=%.2e\n",
        spec.label.c_str(),
        static_cast<long long>(n),
        ws_mib,
        ws_mb,
        reps,
        median_ms,
        bw_med,
        bw_max,
        st.cv_pct,
        max_rel_err);

    if (csv_ofs.is_open()) {
      csv_ofs << bench::csv_escape(spec.label) << ","
              << n << ","
              << std::fixed << std::setprecision(4) << ws_mib << ","
              << std::fixed << std::setprecision(4) << ws_mb << ","
              << active_threads << ","
              << pin_name << ","
              << affinity_hex << ","
              << (ctl.ecoqos_disabled ? 1 : 0) << ","
              << reps << ","
              << opt.samples << ","
              << std::fixed << std::setprecision(6) << median_ms << ","
              << std::fixed << std::setprecision(6) << min_ms << ","
              << std::fixed << std::setprecision(6) << mean_ms << ","
              << std::fixed << std::setprecision(3) << st.cv_pct << ","
              << std::fixed << std::setprecision(3) << bw_med << ","
              << std::fixed << std::setprecision(3) << bw_max << ","
              << std::fixed << std::setprecision(3) << bw_mean << ","
              << std::scientific << std::setprecision(3) << max_rel_err
              << "\n";
      csv_ofs.flush();
    }

    spmv_csr::aligned_free_64(a);
    spmv_csr::aligned_free_64(b);
    spmv_csr::aligned_free_64(c);

    if (!(max_rel_err < 1e-12)) {
      std::fprintf(stderr, "ERROR: STREAM Triad verification failed for %s (max_rel_err=%.3e)\n",
          spec.label.c_str(), max_rel_err);
      all_ok = false;
    }
  }

  return all_ok ? 0 : 2;
}
