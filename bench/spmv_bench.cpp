/*!
 @file spmv_bench.cpp

 Step 3 standalone SpMV microbenchmark suite reusing ../src/SpMV_CSR.hpp.
 Modes:
 - sparsity : sweep k_avg across banded and/or random matrices
 - powerlaw : heavy-tailed skewed vs shuffled row lengths
 - ws_sweep : working-set sweep from L2 -> L3 -> DRAM at fixed k
 - scaling  : banded k=27 scaling run under specified thread/affinity/pin settings
 - cpi      : v0_ref_2d vs v1..v4 on banded & random (L2 2 MB, L3 12 MB, DRAM 300 MB)
 - mtx      : real Matrix Market (.mtx) matrices with optional SELL-4 auto-skip
*/

#include "../src/SpMV_CSR.hpp"
#include "bench_common.hpp"
#include "mtx_reader.hpp"
#include "sell4.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace {

// ============================================================================
// Faithful HPCG Pointer-Chasing 2D Matrix (for v0_ref_2d in cpi mode)
// ============================================================================

struct Ref2DMatrix {
  int64_t nrows = 0;
  int64_t ncols = 0;
  int64_t nnz = 0;
  int32_t * nonzerosInRow = nullptr;
  int32_t ** mtxIndL = nullptr;
  double ** matrixValues = nullptr;

  ~Ref2DMatrix() {
    if (mtxIndL) {
      for (int64_t i = 0; i < nrows; ++i) {
        delete[] mtxIndL[i];
      }
      delete[] mtxIndL;
    }
    if (matrixValues) {
      for (int64_t i = 0; i < nrows; ++i) {
        delete[] matrixValues[i];
      }
      delete[] matrixValues;
    }
    delete[] nonzerosInRow;
  }
};

Ref2DMatrix * build_ref2d_from_csr(const spmv_csr::CSRMatrix & csr) {
  Ref2DMatrix * m = new Ref2DMatrix();
  m->nrows = csr.nrows;
  m->ncols = csr.ncols;
  m->nnz = csr.nnz;
  const size_t nr = static_cast<size_t>(csr.nrows);
  m->nonzerosInRow = new int32_t[nr]();
  m->mtxIndL = new int32_t *[nr]();
  m->matrixValues = new double *[nr]();

  for (int64_t i = 0; i < csr.nrows; ++i) {
    const int64_t start = csr.row_ptr[i];
    const int64_t end = csr.row_ptr[i + 1];
    const int64_t len = end - start;
    m->nonzerosInRow[i] = static_cast<int32_t>(len);
    if (len > 0) {
      m->mtxIndL[i] = new int32_t[static_cast<size_t>(len)];
      m->matrixValues[i] = new double[static_cast<size_t>(len)];
      for (int64_t j = 0; j < len; ++j) {
        m->mtxIndL[i][j] = csr.col_idx[start + j];
        m->matrixValues[i][j] = csr.values[start + j];
      }
    }
  }
  return m;
}

#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline))
#endif
void spmv_ref2d_omp(
    const Ref2DMatrix & A,
    const double * const x,
    double * const y) {
  const int64_t nrow = A.nrows;
#ifdef _OPENMP
  #pragma omp parallel for
#endif
  for (int64_t i = 0; i < nrow; ++i) {
    double sum = 0.0;
    const double * const cur_vals = A.matrixValues[i];
    const int32_t * const cur_inds = A.mtxIndL[i];
    const int32_t cur_nnz = A.nonzerosInRow[i];
    for (int32_t j = 0; j < cur_nnz; ++j) {
      sum += cur_vals[j] * x[cur_inds[j]];
    }
    y[i] = sum;
  }
}

// ============================================================================
// Deterministic Synthetic Matrix Generators (SplitMix64)
// ============================================================================

void fill_first_touch_x(double * x, int64_t ncols) {
#ifdef _OPENMP
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < ncols; ++i) {
    const uint64_t h = bench::SplitMix64::mix(1337ULL + static_cast<uint64_t>(i));
    const double u = static_cast<double>(h >> 11) * (1.0 / 9007199254740992.0);
    x[i] = 2.0 * u - 1.0;
  }
}

spmv_csr::CSRMatrix * generate_banded(int64_t target_nnz, int64_t k_avg) {
  k_avg = std::max<int64_t>(1, k_avg);
  const int64_t nrows = std::max<int64_t>(k_avg + 1, target_nnz / k_avg);
  const int64_t ncols = nrows;
  const int64_t total_nnz = nrows * k_avg;

  spmv_csr::CSRMatrix * csr = spmv_csr::allocate_csr(nrows, ncols, total_nnz, false);
  csr->row_ptr[0] = 0;
  for (int64_t i = 0; i < nrows; ++i) {
    csr->row_ptr[i + 1] = (i + 1) * k_avg;
  }

  const double off_val = -0.1 / static_cast<double>(k_avg);
#ifdef _OPENMP
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < nrows; ++i) {
    int64_t start = i - k_avg / 2;
    if (start < 0) start = 0;
    if (start > ncols - k_avg) start = ncols - k_avg;
    const int64_t base = i * k_avg;
    for (int64_t j = 0; j < k_avg; ++j) {
      const int64_t col = start + j;
      csr->col_idx[base + j] = static_cast<int32_t>(col);
      csr->values[base + j] = (col == i) ? 2.0 : off_val;
    }
  }
  return csr;
}

spmv_csr::CSRMatrix * generate_random(int64_t target_nnz, int64_t k_avg, uint64_t seed = 42ULL) {
  k_avg = std::max<int64_t>(1, k_avg);
  const int64_t nrows = std::max<int64_t>(k_avg + 1, target_nnz / k_avg);
  const int64_t ncols = nrows;
  const int64_t total_nnz = nrows * k_avg;

  spmv_csr::CSRMatrix * csr = spmv_csr::allocate_csr(nrows, ncols, total_nnz, false);
  csr->row_ptr[0] = 0;
  for (int64_t i = 0; i < nrows; ++i) {
    csr->row_ptr[i + 1] = (i + 1) * k_avg;
  }

  // Deterministic per-row generation with O(k) stamp dedup (handles any k <= ncols)
  bench::SplitMix64 rng(seed);
  std::vector<uint32_t> stamp(static_cast<size_t>(ncols), 0);
  uint32_t tag = 1;
  const double off_val = -0.1 / static_cast<double>(k_avg);
  std::vector<int32_t> row_buf(static_cast<size_t>(k_avg));

  for (int64_t i = 0; i < nrows; ++i) {
    if (++tag == 0) {
      std::fill(stamp.begin(), stamp.end(), 0);
      tag = 1;
    }
    const int64_t base = i * k_avg;
    if (k_avg * 2 <= ncols) {
      int64_t picked = 0;
      while (picked < k_avg) {
        const int64_t c = static_cast<int64_t>(rng.next_bounded(static_cast<uint64_t>(ncols)));
        if (stamp[static_cast<size_t>(c)] != tag) {
          stamp[static_cast<size_t>(c)] = tag;
          row_buf[static_cast<size_t>(picked++)] = static_cast<int32_t>(c);
        }
      }
    } else {
      const int64_t excl = ncols - k_avg;
      int64_t marked = 0;
      while (marked < excl) {
        const int64_t c = static_cast<int64_t>(rng.next_bounded(static_cast<uint64_t>(ncols)));
        if (stamp[static_cast<size_t>(c)] != tag) {
          stamp[static_cast<size_t>(c)] = tag;
          ++marked;
        }
      }
      int64_t picked = 0;
      for (int64_t c = 0; c < ncols; ++c) {
        if (stamp[static_cast<size_t>(c)] != tag) {
          row_buf[static_cast<size_t>(picked++)] = static_cast<int32_t>(c);
        }
      }
    }
    std::sort(row_buf.begin(), row_buf.end());
    for (int64_t j = 0; j < k_avg; ++j) {
      csr->col_idx[base + j] = row_buf[static_cast<size_t>(j)];
      csr->values[base + j] = (row_buf[static_cast<size_t>(j)] == static_cast<int32_t>(i)) ? 2.0 : off_val;
    }
  }
  return csr;
}

spmv_csr::CSRMatrix * generate_powerlaw(int64_t target_nnz, bool skewed, uint64_t seed = 42ULL) {
  const int64_t nrows = (target_nnz >= 5000000)
      ? 500000
      : std::max<int64_t>(1000, target_nnz / 40);
  const int64_t ncols = nrows;
  const int64_t num_hubs = std::max<int64_t>(1, nrows / 500);
  const int64_t num_normal = nrows - num_hubs;

  bench::SplitMix64 rng(seed);
  std::vector<int64_t> hub_lens(static_cast<size_t>(num_hubs));
  std::vector<double> weights(static_cast<size_t>(num_hubs));
  double w_sum = 0.0;
  for (int64_t h = 0; h < num_hubs; ++h) {
    const double w = 1.0 / std::pow(static_cast<double>(h) + 80.0, 0.85);
    weights[static_cast<size_t>(h)] = w;
    w_sum += w;
  }
  const double hub_target = 0.50 * static_cast<double>(target_nnz);
  for (int64_t h = 0; h < num_hubs; ++h) {
    const int64_t len = static_cast<int64_t>(std::llround(hub_target * (weights[static_cast<size_t>(h)] / w_sum)));
    hub_lens[static_cast<size_t>(h)] = std::clamp<int64_t>(len, 1, ncols);
  }

  std::vector<int64_t> row_lens(static_cast<size_t>(nrows), 1);
  const int64_t rem_target = std::max<int64_t>(num_normal, target_nnz - target_nnz / 2);
  const double avg_norm = static_cast<double>(rem_target) / static_cast<double>(std::max<int64_t>(1, num_normal));

  if (skewed) {
    // Place hub rows inside the first 10% of row indices (severe static imbalance)
    const int64_t front_window = std::max<int64_t>(num_hubs, nrows / 10);
    std::vector<int64_t> front_idx(static_cast<size_t>(front_window));
    for (int64_t i = 0; i < front_window; ++i) front_idx[static_cast<size_t>(i)] = i;
    for (int64_t i = front_window - 1; i > 0; --i) {
      const int64_t j = static_cast<int64_t>(rng.next_bounded(static_cast<uint64_t>(i + 1)));
      std::swap(front_idx[static_cast<size_t>(i)], front_idx[static_cast<size_t>(j)]);
    }
    for (int64_t i = 0; i < nrows; ++i) {
      const int64_t jitter = static_cast<int64_t>(rng.next_bounded(11)) - 5;
      row_lens[static_cast<size_t>(i)] = std::clamp<int64_t>(
          static_cast<int64_t>(std::llround(avg_norm)) + jitter, 1, ncols);
    }
    for (int64_t h = 0; h < num_hubs; ++h) {
      row_lens[static_cast<size_t>(front_idx[static_cast<size_t>(h)])] = hub_lens[static_cast<size_t>(h)];
    }
  } else {
    for (int64_t h = 0; h < num_hubs; ++h) {
      row_lens[static_cast<size_t>(h)] = hub_lens[static_cast<size_t>(h)];
    }
    for (int64_t i = num_hubs; i < nrows; ++i) {
      const int64_t jitter = static_cast<int64_t>(rng.next_bounded(11)) - 5;
      row_lens[static_cast<size_t>(i)] = std::clamp<int64_t>(
          static_cast<int64_t>(std::llround(avg_norm)) + jitter, 1, ncols);
    }
    // Uniform Fisher-Yates shuffle across all rows
    for (int64_t i = nrows - 1; i > 0; --i) {
      const int64_t j = static_cast<int64_t>(rng.next_bounded(static_cast<uint64_t>(i + 1)));
      std::swap(row_lens[static_cast<size_t>(i)], row_lens[static_cast<size_t>(j)]);
    }
  }

  int64_t total_nnz = 0;
  for (int64_t i = 0; i < nrows; ++i) total_nnz += row_lens[static_cast<size_t>(i)];

  spmv_csr::CSRMatrix * csr = spmv_csr::allocate_csr(nrows, ncols, total_nnz, false);
  csr->row_ptr[0] = 0;
  for (int64_t i = 0; i < nrows; ++i) {
    csr->row_ptr[i + 1] = csr->row_ptr[i] + row_lens[static_cast<size_t>(i)];
  }

  // Deterministic sorted distinct columns: 50% local banded + 50% long-range random jumps
  std::vector<uint32_t> stamp(static_cast<size_t>(ncols), 0);
  uint32_t tag = 1;
  std::vector<int32_t> row_buf;

  for (int64_t i = 0; i < nrows; ++i) {
    if (++tag == 0) {
      std::fill(stamp.begin(), stamp.end(), 0);
      tag = 1;
    }
    const int64_t k = row_lens[static_cast<size_t>(i)];
    const int64_t base = csr->row_ptr[i];
    row_buf.clear();
    row_buf.reserve(static_cast<size_t>(k));

    if (k >= ncols) {
      for (int64_t c = 0; c < ncols; ++c) row_buf.push_back(static_cast<int32_t>(c));
    } else {
      const int64_t local_target = k / 2;
      int64_t lstart = i - local_target / 2;
      if (lstart < 0) lstart = 0;
      if (lstart > ncols - local_target) lstart = ncols - local_target;
      for (int64_t c = lstart; c < lstart + local_target; ++c) {
        stamp[static_cast<size_t>(c)] = tag;
        row_buf.push_back(static_cast<int32_t>(c));
      }
      while (static_cast<int64_t>(row_buf.size()) < k) {
        const int64_t c = static_cast<int64_t>(rng.next_bounded(static_cast<uint64_t>(ncols)));
        if (stamp[static_cast<size_t>(c)] != tag) {
          stamp[static_cast<size_t>(c)] = tag;
          row_buf.push_back(static_cast<int32_t>(c));
        }
      }
      std::sort(row_buf.begin(), row_buf.end());
    }

    const double off_val = -0.1 / static_cast<double>(k);
    for (int64_t j = 0; j < k; ++j) {
      const int32_t c = row_buf[static_cast<size_t>(j)];
      csr->col_idx[base + j] = c;
      csr->values[base + j] = (c == static_cast<int32_t>(i)) ? 2.0 : off_val;
    }
  }

  return csr;
}

// ============================================================================
// CLI & Helpers
// ============================================================================

struct Options {
  std::string mode = "sparsity";
  std::string pattern = "both";
  std::string k_list_str = "4,8,16,27,64,128,256,512";
  int64_t k_fixed = 27;
  std::string ws_list_str;
  int64_t target_nnz = 20000000;
  std::string kernels_str;
  std::string mtx_path;
  std::string mtx_name;
  int threads = 1;
  std::string pin_str = "none";
  std::string affinity_hex;
  int warmup = 5;
  int samples = 30;
  double target_ms = 15.0;
  double sell4_max_pad = 5.0;
  std::string csv_path;
  bool disable_eco = true;
  bool pcore_1t_auto = true;
};

void print_usage(const char * prog) {
  std::fprintf(stderr,
      "Usage: %s [options]\n"
      "  --mode sparsity|powerlaw|ws_sweep|scaling|cpi|mtx\n"
      "  --pattern banded|random|both     (default: both)\n"
      "  --k-list <csv>                   (default: 4,8,16,27,64,128,256,512)\n"
      "  --k <int>                        Fixed k for ws_sweep/scaling/cpi (default: 27)\n"
      "  --ws-list <csv>                  Byte targets e.g. 128K,512K,2M,12M,384M\n"
      "  --target-nnz <int>               (default: 20000000)\n"
      "  --kernels <csv>                  Override mode default kernel list\n"
      "  --mtx <filepath>                 Matrix Market file for --mode mtx\n"
      "  --mtx-name <label>               Label for --mode mtx\n"
      "  --threads <t>                    OpenMP threads (default: 1)\n"
      "  --pin none|pcore_phys|pcore_smt|compact (default: none)\n"
      "  --affinity-hex <hex>             Explicit process affinity mask\n"
      "  --warmup <w>                     Warmup samples (default: 5)\n"
      "  --samples <s>                    Timed samples (default: 30)\n"
      "  --target-ms <ms>                 Adaptive batch target ms (default: 15.0)\n"
      "  --sell4-max-pad <ratio>          SELL-4 auto-skip threshold (default: 5.0)\n"
      "  --csv <path>                     Append results to CSV file\n"
      "  --no-disable-ecoqos              Skip Win32 DisableEcoQoS\n"
      "  --no-pcore-1t-auto               Do not auto-bind 1T to P-cores\n",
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

bool parse_byte_size(const std::string & s, double & out_bytes) {
  if (s.empty()) return false;
  size_t pos = 0;
  while (pos < s.size() && (std::isdigit(static_cast<unsigned char>(s[pos])) || s[pos] == '.')) {
    ++pos;
  }
  if (pos == 0) return false;
  double num = 0.0;
  if (!parse_double(s.substr(0, pos).c_str(), num) || num <= 0.0) return false;
  std::string suf = s.substr(pos);
  for (char & c : suf) c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
  double mult = 1.0;
  if (suf.empty() || suf == "B") mult = 1.0;
  else if (suf == "K" || suf == "KIB") mult = 1024.0;
  else if (suf == "KB") mult = 1e3;
  else if (suf == "M" || suf == "MIB") mult = 1024.0 * 1024.0;
  else if (suf == "MB") mult = 1e6;
  else if (suf == "G" || suf == "GIB") mult = 1024.0 * 1024.0 * 1024.0;
  else if (suf == "GB") mult = 1e9;
  else return false;
  out_bytes = num * mult;
  return true;
}

// Synthetic matrices are square and store column indices in int32_t.
bool valid_shape(int64_t k, int64_t target_nnz) {
  constexpr int64_t limit = (std::numeric_limits<int32_t>::max)();
  return k > 0 && k < limit && target_nnz / k <= limit;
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
    } else if (a == "--pattern") {
      const char * v = need_val("--pattern");
      if (!v) return false;
      opt.pattern = v;
    } else if (a == "--k-list") {
      const char * v = need_val("--k-list");
      if (!v) return false;
      opt.k_list_str = v;
    } else if (a == "--k") {
      const char * v = need_val("--k");
      if (!v || !parse_i64(v, opt.k_fixed) || !valid_shape(opt.k_fixed, 1)) return false;
    } else if (a == "--ws-list") {
      const char * v = need_val("--ws-list");
      if (!v) return false;
      opt.ws_list_str = v;
    } else if (a == "--target-nnz") {
      const char * v = need_val("--target-nnz");
      if (!v || !parse_i64(v, opt.target_nnz) || opt.target_nnz < 1) return false;
    } else if (a == "--kernels") {
      const char * v = need_val("--kernels");
      if (!v) return false;
      opt.kernels_str = v;
    } else if (a == "--mtx") {
      const char * v = need_val("--mtx");
      if (!v) return false;
      opt.mtx_path = v;
    } else if (a == "--mtx-name") {
      const char * v = need_val("--mtx-name");
      if (!v) return false;
      opt.mtx_name = v;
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
    } else if (a == "--sell4-max-pad") {
      const char * v = need_val("--sell4-max-pad");
      if (!v || !parse_double(v, opt.sell4_max_pad) || opt.sell4_max_pad < 1.0) return false;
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
  if (opt.mode != "sparsity" && opt.mode != "powerlaw" && opt.mode != "ws_sweep" &&
      opt.mode != "scaling" && opt.mode != "cpi" && opt.mode != "mtx") {
    std::fprintf(stderr, "Invalid --mode '%s'\n", opt.mode.c_str());
    return false;
  }
  if (opt.pattern != "banded" && opt.pattern != "random" && opt.pattern != "both") {
    std::fprintf(stderr, "Invalid --pattern '%s'\n", opt.pattern.c_str());
    return false;
  }
  if (opt.mode == "scaling" && !valid_shape(opt.k_fixed, opt.target_nnz)) {
    std::fprintf(stderr, "Synthetic matrix exceeds int32_t index limit.\n");
    return false;
  }
  if (opt.mode == "mtx" && opt.mtx_path.empty()) {
    std::fprintf(stderr, "--mode mtx requires --mtx <filepath>\n");
    return false;
  }
  return true;
}

bool is_known_kernel(const std::string & k) {
  return k == "v0_ref_2d" || k == "v1_scalar" || k == "v2_avx2" ||
         k == "v3_omp_static" || k == "v3b_omp_guided" ||
         k == "v4a_omp_nnz_static" || k == "v4_omp_nnz_dyn" ||
         k == "v5_sell4_static" || k == "v5_sell4_dyn";
}

bool is_single_thread_kernel(const std::string & k) {
  return k == "v1_scalar" || k == "v2_avx2";
}

std::vector<std::string> get_default_kernels(const std::string & mode) {
  if (mode == "sparsity") {
    return {"v1_scalar", "v2_avx2", "v3_omp_static", "v4_omp_nnz_dyn"};
  }
  if (mode == "powerlaw") {
    return {"v3_omp_static", "v3b_omp_guided", "v4a_omp_nnz_static", "v4_omp_nnz_dyn"};
  }
  if (mode == "ws_sweep") {
    return {"v1_scalar", "v2_avx2", "v3_omp_static", "v4_omp_nnz_dyn"};
  }
  if (mode == "scaling") {
    return {"v1_scalar", "v2_avx2", "v3_omp_static", "v3b_omp_guided", "v4a_omp_nnz_static", "v4_omp_nnz_dyn"};
  }
  if (mode == "cpi") {
    return {"v0_ref_2d", "v1_scalar", "v2_avx2", "v3_omp_static", "v4_omp_nnz_dyn"};
  }
  return {
      "v1_scalar", "v2_avx2", "v3_omp_static", "v3b_omp_guided",
      "v4a_omp_nnz_static", "v4_omp_nnz_dyn", "v5_sell4_static", "v5_sell4_dyn"
  };
}

double compute_max_rel_err(const double * y, const double * y_ref, int64_t nrows) {
  // Vector infinity-norm relative error per docs/benchmark_spec.md §4:
  //   ||y_opt - y_ref||_inf / max(||y_ref||_inf, 1e-30)
  double max_diff = 0.0;
  double max_ref = 0.0;
  for (int64_t i = 0; i < nrows; ++i) {
    if (!std::isfinite(y[i]) || !std::isfinite(y_ref[i])) {
      return std::numeric_limits<double>::infinity();
    }
    const double diff = std::fabs(y[i] - y_ref[i]);
    const double ref_abs = std::fabs(y_ref[i]);
    if (diff > max_diff) max_diff = diff;
    if (ref_abs > max_ref) max_ref = ref_abs;
  }
  return max_diff / std::max(max_ref, 1e-30);
}

struct RunEnv {
  int active_threads = 1;
  std::string pin_name;
  std::string affinity_hex;
  bool ecoqos_disabled = false;
  double tsc_ghz = 0.0;
  std::ofstream csv_ofs;
};

template <typename Fn>
void run_kernel_batch(Fn && fn, double * y, int reps) {
  for (int r = 0; r < reps; ++r) {
    fn();
    bench::compiler_memory_barrier(y);
  }
}

bool benchmark_matrix(
    const std::string & mode,
    const std::string & matrix_name,
    const std::string & pattern,
    spmv_csr::CSRMatrix & csr,
    const std::vector<std::string> & kernels,
    const Options & opt,
    RunEnv & env) {
  const bench::MatrixStats ms = bench::compute_matrix_stats(csr);
  const double b_csr64 = bench::bytes_csr64(csr.nrows, csr.ncols, csr.nnz);
  const double b_csr32 = bench::bytes_csr32(csr.nrows, csr.ncols, csr.nnz);
  const double b_hpcg = bench::bytes_hpcg(csr.nrows, csr.ncols, csr.nnz);
  const double ws_mb = b_csr64 / 1e6;

  std::printf("\n--- Matrix: %s (pattern=%s) | N=%lld x %lld | nnz=%lld | k_avg=%.2f k_min=%lld k_max=%lld k_cv=%.3f k_p50=%.1f k_p99=%.1f max/avg=%.2f | WS=%.2f MB | AI=%.4f ---\n",
      matrix_name.c_str(), pattern.c_str(),
      static_cast<long long>(ms.nrows), static_cast<long long>(ms.ncols),
      static_cast<long long>(ms.nnz), ms.k_avg,
      static_cast<long long>(ms.k_min), static_cast<long long>(ms.k_max),
      ms.k_cv, ms.k_p50, ms.k_p99, ms.max_to_avg, ws_mb, ms.ai_csr64);

  double * x = spmv_csr::aligned_new_array<double>(static_cast<size_t>(std::max<int64_t>(1, csr.ncols)));
  double * y = spmv_csr::aligned_new_array<double>(static_cast<size_t>(std::max<int64_t>(1, csr.nrows)));
  double * y_ref = spmv_csr::aligned_new_array<double>(static_cast<size_t>(std::max<int64_t>(1, csr.nrows)));

  if (csr.ncols > 0) {
    fill_first_touch_x(x, csr.ncols);
  } else {
    x[0] = 0.0;
  }
  if (csr.nrows > 0) {
#ifdef _OPENMP
    #pragma omp parallel for schedule(static)
#endif
    for (int64_t i = 0; i < csr.nrows; ++i) {
      y[i] = 0.0;
      y_ref[i] = 0.0;
    }
    spmv_csr::spmv_csr_scalar(csr, x, y_ref);
  }

  // Lazily build optional Ref2D and SELL-4 representations only if requested
  bool need_ref2d = false;
  bool need_sell4 = false;
  for (const auto & k : kernels) {
    if (k == "v0_ref_2d") need_ref2d = true;
    if (k == "v5_sell4_static" || k == "v5_sell4_dyn") need_sell4 = true;
  }

  Ref2DMatrix * ref2d = need_ref2d ? build_ref2d_from_csr(csr) : nullptr;
  bench::SELL4Matrix * sell4 = nullptr;
  double sell4_pad_ratio = 1.0;
  if (need_sell4) {
    sell4 = bench::build_sell4_from_csr(csr, opt.sell4_max_pad, &sell4_pad_ratio);
    if (!sell4) {
      std::printf("  [SELL-4] auto-skipped: theoretical padding_ratio=%.3f > %.2f\n",
          sell4_pad_ratio, opt.sell4_max_pad);
    }
  }

  bool all_ok = true;
  bool ran_kernel = false;

  for (const auto & kname : kernels) {
    if ((kname == "v5_sell4_static" || kname == "v5_sell4_dyn") && !sell4) {
      continue;
    }

    ran_kernel = true;
    double pad_ratio = 1.0;
    if (kname == "v5_sell4_static" || kname == "v5_sell4_dyn") {
      pad_ratio = sell4->padding_ratio;
    }

    // Prepare NNZ-balanced splits outside timed loop so split search is not timed
    if (kname == "v4a_omp_nnz_static") {
      spmv_csr::prepare_nnz_splits(&csr, env.active_threads);
    } else if (kname == "v4_omp_nnz_dyn") {
      spmv_csr::prepare_nnz_splits(&csr, 8 * static_cast<int64_t>(env.active_threads));
    }

    auto dispatch = [&]() {
      if (kname == "v0_ref_2d") {
        spmv_ref2d_omp(*ref2d, x, y);
      } else if (kname == "v1_scalar") {
        spmv_csr::spmv_csr_scalar(csr, x, y);
      } else if (kname == "v2_avx2") {
        spmv_csr::spmv_csr_avx2(csr, x, y);
      } else if (kname == "v3_omp_static") {
        spmv_csr::spmv_csr_avx2_omp_static(csr, x, y);
      } else if (kname == "v3b_omp_guided") {
        spmv_csr::spmv_csr_avx2_omp_guided(csr, x, y);
      } else if (kname == "v4a_omp_nnz_static") {
        spmv_csr::spmv_csr_avx2_omp_nnz_static(csr, x, y);
      } else if (kname == "v4_omp_nnz_dyn") {
        spmv_csr::spmv_csr_avx2_omp_nnz_dynamic(csr, x, y, 8);
      } else if (kname == "v5_sell4_static") {
        bench::spmv_sell4_avx2_omp_static(*sell4, x, y);
      } else if (kname == "v5_sell4_dyn") {
        bench::spmv_sell4_avx2_omp_dynamic(*sell4, x, y);
      }
    };

    // A missing store must fail verification even for an empty row.
    std::fill_n(y, csr.nrows, std::numeric_limits<double>::quiet_NaN());
    dispatch();
    const double max_rel_err = (csr.nrows > 0) ? compute_max_rel_err(y, y_ref, csr.nrows) : 0.0;
    const bool verified = (max_rel_err < 1e-12);

    // Adaptive batch calibration (2 untimed wakeup passes first so OS jitter does not distort reps)
    run_kernel_batch(dispatch, y, 2);
    int reps = 1;
    double probe_ms = 0.0;
    for (int attempt = 0; attempt < 24; ++attempt) {
      const double t0 = bench::now_sec();
      run_kernel_batch(dispatch, y, reps);
      const double t1 = bench::now_sec();
      probe_ms = (t1 - t0) * 1e3;
      if (probe_ms >= 2.0 || reps >= 200000) {
        break;
      }
      reps *= 2;
    }
    if (probe_ms > 0.0) {
      const double ms_per_rep = probe_ms / static_cast<double>(reps);
      reps = static_cast<int>(std::clamp<int64_t>(
          static_cast<int64_t>(std::ceil(opt.target_ms / ms_per_rep)), 1, 500000));
    }

    for (int w = 0; w < opt.warmup; ++w) {
      run_kernel_batch(dispatch, y, reps);
    }

    std::vector<double> per_rep_sec;
    std::vector<double> per_rep_tsc;
    per_rep_sec.reserve(static_cast<size_t>(opt.samples));
    per_rep_tsc.reserve(static_cast<size_t>(opt.samples));
    for (int s = 0; s < opt.samples; ++s) {
      const uint64_t c0 = bench::read_tsc_fenced();
      const double t0 = bench::now_sec();
      run_kernel_batch(dispatch, y, reps);
      const double t1 = bench::now_sec();
      const uint64_t c1 = bench::read_tsc_fenced();
      per_rep_sec.push_back((t1 - t0) / static_cast<double>(reps));
      per_rep_tsc.push_back(static_cast<double>(c1 >= c0 ? (c1 - c0) : 0ULL) / static_cast<double>(reps));
    }

    if (csr.nrows > 0) {
      bench::consume_sink(y[csr.nrows / 2]);
    }

    const bench::Stats st = bench::compute_stats(per_rep_sec);
    const bench::Stats cst = bench::compute_stats(per_rep_tsc);
    const double median_ms = st.median * 1e3;
    const double min_ms = st.min_val * 1e3;
    const double mean_ms = st.mean * 1e3;
    const double gf_med = bench::calc_gflops(csr.nnz, st.median);
    const double gf_max = bench::calc_gflops(csr.nnz, st.min_val);
    const double bw64 = bench::calc_bw_gbs(b_csr64, st.median);
    const double bw32 = bench::calc_bw_gbs(b_csr32, st.median);
    const double bwh = bench::calc_bw_gbs(b_hpcg, st.median);
    const double tsc_per_nnz = (csr.nnz > 0) ? (cst.median / static_cast<double>(csr.nnz)) : 0.0;
    const int report_threads = is_single_thread_kernel(kname) ? 1 : env.active_threads;

    std::printf("  %-19s T=%2d reps=%5d med=%8.4f ms GF=%6.2f (max=%6.2f) BW64=%6.2f GB/s cyc/nnz=%5.2f CV=%5.2f%% pad=%.2f err=%.2e %s\n",
        kname.c_str(), report_threads, reps, median_ms, gf_med, gf_max, bw64, tsc_per_nnz,
        st.cv_pct, pad_ratio, max_rel_err, verified ? "OK" : "FAIL");

    if (env.csv_ofs.is_open()) {
      env.csv_ofs << bench::csv_escape(mode) << ","
                  << bench::csv_escape(matrix_name) << ","
                  << bench::csv_escape(pattern) << ","
                  << ms.nrows << ","
                  << ms.ncols << ","
                  << ms.nnz << ","
                  << std::fixed << std::setprecision(4) << ms.k_avg << ","
                  << ms.k_max << ","
                  << std::fixed << std::setprecision(4) << ms.k_cv << ","
                  << std::fixed << std::setprecision(4) << ms.max_to_avg << ","
                  << std::fixed << std::setprecision(4) << ws_mb << ","
                  << std::fixed << std::setprecision(6) << ms.ai_csr64 << ","
                  << kname << ","
                  << report_threads << ","
                  << env.pin_name << ","
                  << env.affinity_hex << ","
                  << (env.ecoqos_disabled ? 1 : 0) << ","
                  << reps << ","
                  << opt.samples << ","
                  << std::fixed << std::setprecision(6) << median_ms << ","
                  << std::fixed << std::setprecision(6) << min_ms << ","
                  << std::fixed << std::setprecision(6) << mean_ms << ","
                  << std::fixed << std::setprecision(3) << st.cv_pct << ","
                  << std::fixed << std::setprecision(3) << gf_med << ","
                  << std::fixed << std::setprecision(3) << gf_max << ","
                  << std::fixed << std::setprecision(3) << bw64 << ","
                  << std::fixed << std::setprecision(3) << bw32 << ","
                  << std::fixed << std::setprecision(3) << bwh << ","
                  << std::fixed << std::setprecision(4) << env.tsc_ghz << ","
                  << std::fixed << std::setprecision(4) << tsc_per_nnz << ","
                  << std::fixed << std::setprecision(4) << pad_ratio << ","
                  << std::scientific << std::setprecision(3) << max_rel_err << ","
                  << (verified ? 1 : 0)
                  << "\n";
      env.csv_ofs.flush();
    }

    if (!verified) {
      std::fprintf(stderr, "ERROR: Verification failed for kernel=%s matrix=%s (max_rel_err=%.3e)\n",
          kname.c_str(), matrix_name.c_str(), max_rel_err);
      all_ok = false;
    }
  }

  delete ref2d;
  bench::destroy_sell4(sell4);
  spmv_csr::aligned_free_64(x);
  spmv_csr::aligned_free_64(y);
  spmv_csr::aligned_free_64(y_ref);
  return all_ok && ran_kernel;
}

std::vector<std::string> pattern_list(const std::string & pattern) {
  if (pattern == "both") return {"banded", "random"};
  return {pattern};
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

  std::vector<std::string> kernels = opt.kernels_str.empty()
      ? get_default_kernels(opt.mode)
      : bench::split_csv_arg(opt.kernels_str);
  if (kernels.empty()) {
    std::fprintf(stderr, "Kernel list cannot be empty\n");
    return 1;
  }
  for (const auto & k : kernels) {
    if (!is_known_kernel(k)) {
      std::fprintf(stderr, "Unknown kernel '%s'\n", k.c_str());
      return 1;
    }
  }

#ifdef _OPENMP
  omp_set_num_threads(opt.threads);
#endif
  RunEnv env;
#ifdef _OPENMP
  env.active_threads = omp_get_max_threads();
#else
  env.active_threads = 1;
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

  env.pin_name = spmv_csr::pin_policy_name(pin_policy);
  env.affinity_hex = bench::format_hex_mask(ctl.effective_affinity_mask);
  env.ecoqos_disabled = ctl.ecoqos_disabled;
  env.tsc_ghz = bench::calibrate_tsc_ghz(25);

  if (!opt.csv_path.empty()) {
    const std::string header =
        "mode,matrix_name,pattern,nrows,ncols,nnz,k_avg,k_max,k_cv,max_to_avg,"
        "working_set_mb,ai_csr64,kernel,threads,pin_policy,affinity_hex,ecoqos_disabled,"
        "reps_per_sample,samples,median_ms,min_ms,mean_ms,cv_pct,gflops_median,gflops_max,"
        "bw_csr64_gbs,bw_csr32_gbs,bw_hpcg_gbs,tsc_ghz,tsc_cycles_per_nnz,padding_ratio,"
        "max_rel_err,verified";
    env.csv_ofs = bench::open_csv_append(opt.csv_path, header);
  }

  std::printf("=== SpMV Microbench | mode=%s | threads=%d | pin=%s | affinity=%s | ecoqos_off=%d | tsc=%.3f GHz ===\n",
      opt.mode.c_str(), env.active_threads, env.pin_name.c_str(),
      env.affinity_hex.c_str(), env.ecoqos_disabled ? 1 : 0, env.tsc_ghz);

  bool all_ok = true;

  if (opt.mode == "sparsity") {
    const auto k_tokens = bench::split_csv_arg(opt.k_list_str);
    if (k_tokens.empty()) {
      std::fprintf(stderr, "Empty --k-list\n");
      return 1;
    }
    for (const auto & kt : k_tokens) {
      int64_t k = 0;
      if (!parse_i64(kt.c_str(), k) || !valid_shape(k, opt.target_nnz)) {
        std::fprintf(stderr, "Invalid k value '%s'\n", kt.c_str());
        return 1;
      }
      for (const auto & pat : pattern_list(opt.pattern)) {
        spmv_csr::CSRMatrix * csr = (pat == "banded")
            ? generate_banded(opt.target_nnz, k)
            : generate_random(opt.target_nnz, k, 42ULL);
        const std::string name = pat + "_k" + std::to_string(k);
        if (!benchmark_matrix(opt.mode, name, pat, *csr, kernels, opt, env)) {
          all_ok = false;
        }
        spmv_csr::destroy_csr(csr);
      }
    }
  } else if (opt.mode == "powerlaw") {
    for (bool skewed : {true, false}) {
      const std::string name = skewed ? "powerlaw_skewed" : "powerlaw_shuffled";
      spmv_csr::CSRMatrix * csr = generate_powerlaw(opt.target_nnz, skewed, 42ULL);
      if (!benchmark_matrix(opt.mode, name, name, *csr, kernels, opt, env)) {
        all_ok = false;
      }
      spmv_csr::destroy_csr(csr);
    }
  } else if (opt.mode == "ws_sweep") {
    const std::string ws_src = opt.ws_list_str.empty()
        ? "128K,512K,2M,6M,12M,24M,48M,128M,256M,384M"
        : opt.ws_list_str;
    const auto ws_tokens = bench::split_csv_arg(ws_src);
    const int64_t k = opt.k_fixed;
    for (const auto & wt : ws_tokens) {
      double target_bytes = 0.0;
      if (!parse_byte_size(wt, target_bytes)) {
        std::fprintf(stderr, "Invalid --ws-list entry '%s'\n", wt.c_str());
        return 1;
      }
      const double bytes_per_row = 12.0 * static_cast<double>(k) + 24.0;
      if (!(target_bytes / bytes_per_row <= (std::numeric_limits<int32_t>::max)())) {
        std::fprintf(stderr, "Working set exceeds int32_t index limit.\n");
        return 1;
      }
      const int64_t nrows = std::max<int64_t>(k + 1, static_cast<int64_t>(std::llround(target_bytes / bytes_per_row)));
      const int64_t target_nnz = nrows * k;
      for (const auto & pat : pattern_list(opt.pattern)) {
        spmv_csr::CSRMatrix * csr = (pat == "banded")
            ? generate_banded(target_nnz, k)
            : generate_random(target_nnz, k, 42ULL);
        const std::string name = pat + "_k" + std::to_string(k) + "_ws" + wt;
        if (!benchmark_matrix(opt.mode, name, pat, *csr, kernels, opt, env)) {
          all_ok = false;
        }
        spmv_csr::destroy_csr(csr);
      }
    }
  } else if (opt.mode == "scaling") {
    const int64_t k = opt.k_fixed;
    spmv_csr::CSRMatrix * csr = generate_banded(opt.target_nnz, k);
    const std::string name = "banded_k" + std::to_string(k);
    if (!benchmark_matrix(opt.mode, name, "banded", *csr, kernels, opt, env)) {
      all_ok = false;
    }
    spmv_csr::destroy_csr(csr);
  } else if (opt.mode == "cpi") {
    const std::string ws_src = opt.ws_list_str.empty() ? "2MB,12MB,300MB" : opt.ws_list_str;
    const auto ws_tokens = bench::split_csv_arg(ws_src);
    const int64_t k = opt.k_fixed;
    for (const auto & wt : ws_tokens) {
      double target_bytes = 0.0;
      if (!parse_byte_size(wt, target_bytes)) {
        std::fprintf(stderr, "Invalid --ws-list entry '%s'\n", wt.c_str());
        return 1;
      }
      const double bytes_per_row = 12.0 * static_cast<double>(k) + 24.0;
      if (!(target_bytes / bytes_per_row <= (std::numeric_limits<int32_t>::max)())) {
        std::fprintf(stderr, "Working set exceeds int32_t index limit.\n");
        return 1;
      }
      const int64_t nrows = std::max<int64_t>(k + 1, static_cast<int64_t>(std::llround(target_bytes / bytes_per_row)));
      const int64_t target_nnz = nrows * k;
      for (const auto & pat : pattern_list(opt.pattern)) {
        spmv_csr::CSRMatrix * csr = (pat == "banded")
            ? generate_banded(target_nnz, k)
            : generate_random(target_nnz, k, 42ULL);
        const std::string name = pat + "_k" + std::to_string(k) + "_cpi" + wt;
        if (!benchmark_matrix(opt.mode, name, pat, *csr, kernels, opt, env)) {
          all_ok = false;
        }
        spmv_csr::destroy_csr(csr);
      }
    }
  } else if (opt.mode == "mtx") {
    std::string err;
    spmv_csr::CSRMatrix * csr = bench::read_mtx_to_csr(opt.mtx_path, err);
    if (!csr) {
      std::fprintf(stderr, "ERROR loading MTX '%s': %s\n", opt.mtx_path.c_str(), err.c_str());
      return 1;
    }
    const std::string label = opt.mtx_name.empty()
        ? std::filesystem::path(opt.mtx_path).stem().string()
        : opt.mtx_name;
    if (!benchmark_matrix(opt.mode, label, "mtx", *csr, kernels, opt, env)) {
      all_ok = false;
    }
    spmv_csr::destroy_csr(csr);
  }

  return all_ok ? 0 : 2;
}
