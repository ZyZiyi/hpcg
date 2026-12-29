#ifndef BENCH_COMMON_HPP
#define BENCH_COMMON_HPP

/*!
 @file bench_common.hpp

 Shared utilities for the Step 3 standalone microbenchmark suite:
 - Win32 EcoQoS disabling and hybrid-CPU (P/E core) topology inspection/affinity
 - High-resolution steady_clock timer (avoids MinGW libgomp 1 ms omp_get_wtick())
 - RDTSC cycle counter & calibration
 - Deterministic compiler-independent SplitMix64 PRNG
 - Summary statistics (median, mean, min, max, stddev, CV%, IQR)
 - Unified SI metrics matching docs/benchmark_spec.md §3.1-3.2
 - Safe CSV appending with automatic parent directory creation
*/

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#if defined(_MSC_VER)
#include <intrin.h>
#else
#include <x86intrin.h>
#endif
#define BENCH_HAVE_RDTSC 1
#else
#define BENCH_HAVE_RDTSC 0
#endif

namespace bench {

// ============================================================================
// High-Resolution Timing & RDTSC
// ============================================================================

inline double now_sec() {
  using Clock = std::chrono::steady_clock;
  static const Clock::time_point t0 = Clock::now();
  return std::chrono::duration<double>(Clock::now() - t0).count();
}

inline uint64_t read_tsc() {
#if BENCH_HAVE_RDTSC
  return static_cast<uint64_t>(__rdtsc());
#else
  return 0ULL;
#endif
}

inline uint64_t read_tsc_fenced() {
#if BENCH_HAVE_RDTSC && (defined(__SSE2__) || defined(_M_X64) || defined(_M_IX86))
  _mm_lfence();
  const uint64_t t = static_cast<uint64_t>(__rdtsc());
  _mm_lfence();
  return t;
#else
  return read_tsc();
#endif
}

inline double calibrate_tsc_ghz(int ms = 25) {
#if !BENCH_HAVE_RDTSC
  (void)ms;
  return 0.0;
#else
  const double target_sec = static_cast<double>(std::max(1, ms)) * 1e-3;
  // Brief warmup spin so TSC/QPC paths are hot
  const double warm_end = now_sec() + 0.002;
  while (now_sec() < warm_end) {
  }
  const uint64_t c0 = read_tsc_fenced();
  const double s0 = now_sec();
  double s1 = s0;
  do {
    s1 = now_sec();
  } while ((s1 - s0) < target_sec);
  const uint64_t c1 = read_tsc_fenced();
  const double dt = s1 - s0;
  if (dt <= 0.0 || c1 <= c0) {
    return 0.0;
  }
  return static_cast<double>(c1 - c0) / (dt * 1e9);
#endif
}

// ============================================================================
// Compiler Dead-Code-Elimination Barrier
// ============================================================================

inline volatile double g_dce_sink = 0.0;

inline void consume_sink(double v) {
  g_dce_sink = v;
}

inline void compiler_memory_barrier(const void * ptr = nullptr) {
#if defined(__GNUC__) || defined(__clang__)
  if (ptr) {
    asm volatile("" : : "r"(ptr) : "memory");
  } else {
    asm volatile("" : : : "memory");
  }
#else
  (void)ptr;
#endif
}

// ============================================================================
// Win32 EcoQoS Control & Hybrid-CPU Topology
// ============================================================================

struct TopologyMasks {
  uint64_t pcore_mask = 0;
  uint64_t ecore_mask = 0;
  uint64_t all_mask = 0;
  int pcore_phys = 0;
  int ecore_phys = 0;
  int total_logical = 0;
};

struct ProcessControlResult {
  bool ecoqos_disabled = false;
  uint64_t effective_affinity_mask = 0;
  TopologyMasks topo;
};

inline bool disable_ecoqos() {
#ifdef _WIN32
  struct BenchPowerThrottlingState {
    ULONG Version;
    ULONG ControlMask;
    ULONG StateMask;
  };
  using SetProcInfoFn = BOOL(WINAPI *)(HANDLE, int, LPVOID, DWORD);
  HMODULE k32 = GetModuleHandleA("kernel32.dll");
  if (!k32) {
    return false;
  }
  const FARPROC proc = GetProcAddress(k32, "SetProcessInformation");
  if (!proc) {
    return false;
  }
  SetProcInfoFn set_proc_info = nullptr;
  std::memcpy(&set_proc_info, &proc, sizeof(set_proc_info));
  BenchPowerThrottlingState state{};
  state.Version = 1;
  state.ControlMask = 1; // PROCESS_POWER_THROTTLING_EXECUTION_SPEED
  state.StateMask = 0;   // Disable EcoQoS power throttling
  // ProcessPowerThrottling = 4
  const BOOL ok = set_proc_info(
      GetCurrentProcess(),
      4,
      &state,
      static_cast<DWORD>(sizeof(state)));
  return ok != 0;
#else
  return false;
#endif
}

inline int popcount_u64(uint64_t x) {
  int c = 0;
  while (x != 0) {
    x &= (x - 1);
    ++c;
  }
  return c;
}

inline TopologyMasks query_topology_masks() {
  TopologyMasks res;
#ifdef _WIN32
  DWORD len = 0;
  GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &len);
  if (len == 0) {
    return res;
  }
  std::vector<unsigned char> buf(len);
  auto * base = buf.data();
  if (!GetLogicalProcessorInformationEx(
          RelationProcessorCore,
          reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(base),
          &len)) {
    return res;
  }

  const DWORD min_proc_record_size = static_cast<DWORD>(
      offsetof(SYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX, Processor) +
      sizeof(PROCESSOR_RELATIONSHIP));

  // Pass 1: find maximum EfficiencyClass across processor-group-0 cores
  uint8_t max_eff = 0;
  bool found_any = false;
  DWORD offset = 0;
  while (offset + sizeof(DWORD) * 2 <= len) {
    auto * entry = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(base + offset);
    if (entry->Size < sizeof(DWORD) * 2 || offset + entry->Size > len) {
      break;
    }
    if (entry->Relationship == RelationProcessorCore &&
        entry->Size >= min_proc_record_size &&
        entry->Processor.GroupCount > 0 &&
        entry->Processor.GroupMask[0].Group == 0) {
      const uint8_t eff = static_cast<uint8_t>(entry->Processor.EfficiencyClass);
      if (!found_any || eff > max_eff) {
        max_eff = eff;
        found_any = true;
      }
    }
    offset += entry->Size;
  }

  if (!found_any) {
    return res;
  }

  // Pass 2: accumulate P-core, E-core, and total masks and counts
  offset = 0;
  while (offset + sizeof(DWORD) * 2 <= len) {
    auto * entry = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(base + offset);
    if (entry->Size < sizeof(DWORD) * 2 || offset + entry->Size > len) {
      break;
    }
    if (entry->Relationship == RelationProcessorCore &&
        entry->Size >= min_proc_record_size &&
        entry->Processor.GroupCount > 0 &&
        entry->Processor.GroupMask[0].Group == 0) {
      const uint64_t mask = static_cast<uint64_t>(entry->Processor.GroupMask[0].Mask);
      const uint8_t eff = static_cast<uint8_t>(entry->Processor.EfficiencyClass);
      if (mask != 0) {
        res.all_mask |= mask;
        if (eff == max_eff) {
          res.pcore_mask |= mask;
          ++res.pcore_phys;
        } else {
          res.ecore_mask |= mask;
          ++res.ecore_phys;
        }
      }
    }
    offset += entry->Size;
  }
  res.total_logical = popcount_u64(res.all_mask);
#endif
  return res;
}

inline uint64_t get_process_affinity_mask() {
#ifdef _WIN32
  DWORD_PTR proc_mask = 0;
  DWORD_PTR sys_mask = 0;
  if (!GetProcessAffinityMask(GetCurrentProcess(), &proc_mask, &sys_mask)) {
    return 0;
  }
  return static_cast<uint64_t>(proc_mask);
#else
  return 0;
#endif
}

inline bool set_process_affinity_mask(uint64_t mask) {
#ifdef _WIN32
  if (mask == 0) {
    return false;
  }
  return SetProcessAffinityMask(GetCurrentProcess(), static_cast<DWORD_PTR>(mask)) != 0;
#else
  (void)mask;
  return false;
#endif
}

inline ProcessControlResult apply_bench_process_controls(
    bool disable_eco,
    uint64_t explicit_affinity_mask,
    bool pcore_1t_auto) {
  ProcessControlResult out;
  if (disable_eco) {
    out.ecoqos_disabled = disable_ecoqos();
  }
  out.topo = query_topology_masks();

  int max_threads = 1;
#ifdef _OPENMP
  max_threads = omp_get_max_threads();
#endif

  if (explicit_affinity_mask != 0) {
    set_process_affinity_mask(explicit_affinity_mask);
  } else if (max_threads == 1 && pcore_1t_auto && out.topo.pcore_mask != 0) {
    set_process_affinity_mask(out.topo.pcore_mask);
  }

  out.effective_affinity_mask = get_process_affinity_mask();
  return out;
}

// Check the actual team after applying process affinity, before any timed region.
inline bool verify_bench_configuration(int requested, uint64_t mask, const ProcessControlResult & ctl) {
  if (mask && ctl.effective_affinity_mask != mask) {
    std::fprintf(stderr, "Requested process affinity was not applied.\n");
    return false;
  }
  int actual = 1;
#ifdef _OPENMP
  if (omp_get_dynamic()) {
    std::fprintf(stderr, "Benchmark requires fixed teams. Set OMP_DYNAMIC=FALSE.\n");
    return false;
  }
  #pragma omp parallel
  {
    #pragma omp single
    { actual = omp_get_num_threads(); }
  }
#endif
  if (actual != requested) {
    std::fprintf(stderr, "Requested %d threads, got %d. Check OMP_THREAD_LIMIT.\n", requested, actual);
    return false;
  }
  return true;
}

inline std::string format_hex_mask(uint64_t mask) {
  std::ostringstream oss;
  oss << "0x" << std::uppercase << std::hex << mask;
  return oss.str();
}

inline bool parse_hex_mask(const std::string & s, uint64_t & out_mask) {
  if (s.empty()) {
    return false;
  }
  std::string clean = s;
  if (clean.size() >= 2 && clean[0] == '0' && (clean[1] == 'x' || clean[1] == 'X')) {
    clean = clean.substr(2);
  }
  if (clean.empty()) {
    return false;
  }
  for (unsigned char ch : clean) {
    const bool is_hex = (ch >= '0' && ch <= '9') ||
                        (ch >= 'a' && ch <= 'f') ||
                        (ch >= 'A' && ch <= 'F');
    if (!is_hex) {
      return false;
    }
  }
  errno = 0;
  char * endptr = nullptr;
  const unsigned long long val = std::strtoull(clean.c_str(), &endptr, 16);
  if (errno != 0 || !endptr || *endptr != '\0' || val == 0ULL) {
    return false;
  }
  out_mask = static_cast<uint64_t>(val);
  return true;
}

// ============================================================================
// Deterministic Compiler-Independent PRNG (SplitMix64)
// ============================================================================

struct SplitMix64 {
  uint64_t state;

  explicit SplitMix64(uint64_t seed = 42ULL) : state(seed) {}

  static uint64_t mix(uint64_t x) {
    uint64_t z = x + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  uint64_t next_u64() {
    state += 0x9e3779b97f4a7c15ULL;
    uint64_t z = state;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
  }

  double next_double_01() {
    return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
  }

  double next_double_range(double lo, double hi) {
    return lo + (hi - lo) * next_double_01();
  }

  uint64_t next_bounded(uint64_t bound) {
    if (bound <= 1) {
      return 0;
    }
    const uint64_t threshold = (0ULL - bound) % bound;
    for (;;) {
      const uint64_t r = next_u64();
      if (r >= threshold) {
        return r % bound;
      }
    }
  }
};

// ============================================================================
// Summary Statistics
// ============================================================================

struct Stats {
  size_t n = 0;
  double median = 0.0;
  double mean = 0.0;
  double min_val = 0.0;
  double max_val = 0.0;
  double stddev = 0.0;
  double cv_pct = 0.0;
  double iqr = 0.0;
};

inline double sorted_quantile(const std::vector<double> & sorted, double q) {
  if (sorted.empty()) {
    return 0.0;
  }
  if (sorted.size() == 1) {
    return sorted[0];
  }
  const double pos = q * static_cast<double>(sorted.size() - 1);
  const size_t lo = static_cast<size_t>(std::floor(pos));
  const size_t hi = std::min(lo + 1, sorted.size() - 1);
  const double frac = pos - static_cast<double>(lo);
  return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

inline Stats compute_stats(std::vector<double> values) {
  Stats s;
  s.n = values.size();
  if (s.n == 0) {
    return s;
  }
  std::sort(values.begin(), values.end());
  s.min_val = values.front();
  s.max_val = values.back();
  s.median = sorted_quantile(values, 0.5);
  s.iqr = sorted_quantile(values, 0.75) - sorted_quantile(values, 0.25);

  double sum = 0.0;
  for (double v : values) {
    sum += v;
  }
  s.mean = sum / static_cast<double>(s.n);

  if (s.n > 1) {
    double ss = 0.0;
    for (double v : values) {
      const double d = v - s.mean;
      ss += d * d;
    }
    s.stddev = std::sqrt(ss / static_cast<double>(s.n - 1));
  }
  if (s.mean != 0.0) {
    s.cv_pct = 100.0 * s.stddev / std::fabs(s.mean);
  }
  return s;
}

// ============================================================================
// Unified SI Metrics (docs/benchmark_spec.md §3.1 - §3.2)
// ============================================================================

inline double bytes_csr64(int64_t nrows, int64_t ncols, int64_t nnz) {
  return 12.0 * static_cast<double>(nnz)
       + 16.0 * static_cast<double>(nrows)
       +  8.0 * static_cast<double>(ncols);
}

inline double bytes_csr32(int64_t nrows, int64_t ncols, int64_t nnz) {
  return 12.0 * static_cast<double>(nnz)
       + 12.0 * static_cast<double>(nrows)
       +  8.0 * static_cast<double>(ncols);
}

inline double bytes_hpcg(int64_t nrows, int64_t ncols, int64_t nnz) {
  return 12.0 * static_cast<double>(nnz)
       +  8.0 * static_cast<double>(nrows)
       +  8.0 * static_cast<double>(ncols);
}

inline double calc_gflops(int64_t nnz, double sec) {
  if (sec <= 0.0) {
    return 0.0;
  }
  return (2.0 * static_cast<double>(nnz)) / (sec * 1e9);
}

inline double calc_bw_gbs(double bytes, double sec) {
  if (sec <= 0.0) {
    return 0.0;
  }
  return bytes / (sec * 1e9);
}

inline double calc_ai(int64_t nnz, double bytes) {
  if (bytes <= 0.0) {
    return 0.0;
  }
  return (2.0 * static_cast<double>(nnz)) / bytes;
}

// ============================================================================
// CSV Output Helpers
// ============================================================================

inline std::ofstream open_csv_append(const std::string & path, const std::string & header) {
  namespace fs = std::filesystem;
  const fs::path p(path);
  if (p.has_parent_path()) {
    fs::create_directories(p.parent_path());
  }
  bool write_header = true;
  if (fs::exists(p)) {
    std::error_code ec;
    const auto sz = fs::file_size(p, ec);
    if (!ec && sz > 0) {
      write_header = false;
    }
  }
  std::ofstream ofs(path, std::ios::out | std::ios::app);
  if (!ofs.is_open()) {
    throw std::runtime_error("Failed to open CSV file for writing: " + path);
  }
  if (write_header) {
    ofs << header << "\n";
  }
  return ofs;
}

inline std::string csv_escape(const std::string & s) {
  if (s.find_first_of(",\"\r\n") == std::string::npos) {
    return s;
  }
  std::string out;
  out.reserve(s.size() + 2);
  out.push_back('"');
  for (char c : s) {
    if (c == '"') {
      out.push_back('"');
    }
    out.push_back(c);
  }
  out.push_back('"');
  return out;
}

inline std::vector<std::string> split_csv_arg(const std::string & arg) {
  std::vector<std::string> parts;
  std::string cur;
  for (char c : arg) {
    if (c == ',' || c == ';' || c == ' ' || c == '\t') {
      if (!cur.empty()) {
        parts.push_back(cur);
        cur.clear();
      }
    } else {
      cur.push_back(c);
    }
  }
  if (!cur.empty()) {
    parts.push_back(cur);
  }
  return parts;
}

} // namespace bench

#endif // BENCH_COMMON_HPP
