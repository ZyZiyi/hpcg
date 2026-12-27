#ifndef SPMV_CSR_HPP
#define SPMV_CSR_HPP

/*!
 @file SpMV_CSR.hpp

 Standalone, reusable CSR (Compressed Sparse Row) container and SpMV kernels.
 Designed with zero dependency on HPCG internal headers so the exact same kernels
 can be invoked both by HPCG (src/OptimizeProblem.cpp, src/ComputeSPMV.cpp) and
 by the standalone multi-sparsity microbenchmark (bench/spmv_bench.cpp).

 Index widths follow docs/benchmark_spec.md:
 - row_ptr : int64_t (8 B, avoids 32-bit overflow at high nnz in microbenchmarks)
 - col_idx : int32_t (4 B, matches AVX2 _mm256_i32gather_pd & HPCG local_int_t)
 - values  : double  (8 B, IEEE 754 FP64)
*/

#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <new>

#ifdef _WIN32
#include <malloc.h>
#endif

#if defined(__AVX2__) && (defined(__FMA__) || defined(_MSC_VER))
#define SPMV_HAVE_AVX2_FMA 1
#include <immintrin.h>
#else
#define SPMV_HAVE_AVX2_FMA 0
#endif

#if defined(_MSC_VER)
#define SPMV_RESTRICT __restrict
#elif defined(__GNUC__) || defined(__clang__)
#define SPMV_RESTRICT __restrict__
#else
#define SPMV_RESTRICT
#endif

namespace spmv_csr {

static const size_t kCacheLineBytes = 64;

inline void * aligned_alloc_64(size_t bytes) {
  if (bytes == 0) {
    return nullptr;
  }
#ifdef _WIN32
  void * ptr = _aligned_malloc(bytes, kCacheLineBytes);
  if (!ptr) {
    throw std::bad_alloc();
  }
  return ptr;
#else
  void * ptr = nullptr;
  if (posix_memalign(&ptr, kCacheLineBytes, bytes) != 0 || !ptr) {
    throw std::bad_alloc();
  }
  return ptr;
#endif
}

inline void aligned_free_64(void * ptr) {
  if (!ptr) {
    return;
  }
#ifdef _WIN32
  _aligned_free(ptr);
#else
  std::free(ptr);
#endif
}

template <typename T>
inline T * aligned_new_array(size_t count) {
  if (count == 0) {
    return nullptr;
  }
  if (count > std::numeric_limits<size_t>::max() / sizeof(T)) {
    throw std::bad_alloc();
  }
  return static_cast<T *>(aligned_alloc_64(count * sizeof(T)));
}

struct CSRMatrix {
  int64_t nrows;
  int64_t ncols;
  int64_t nnz;
  int64_t * row_ptr;        //!< length nrows + 1, 64-byte aligned
  int32_t * col_idx;        //!< length nnz, 64-byte aligned
  double  * values;         //!< length nnz, 64-byte aligned
  int64_t * diag_pos;       //!< optional length nrows, 64-byte aligned (-1 if absent)
  size_t    allocated_bytes; //!< exact retained heap bytes (for OptimizeProblemMemoryUse)
};

inline void destroy_csr(CSRMatrix * csr) {
  if (!csr) {
    return;
  }
  aligned_free_64(csr->row_ptr);
  aligned_free_64(csr->col_idx);
  aligned_free_64(csr->values);
  aligned_free_64(csr->diag_pos);
  delete csr;
}

inline CSRMatrix * allocate_csr(
    int64_t nrows,
    int64_t ncols,
    int64_t nnz,
    bool with_diag_pos) {
  if (nrows < 0 || ncols < 0 || nnz < 0) {
    return nullptr;
  }
  CSRMatrix * csr = new CSRMatrix();
  csr->nrows = nrows;
  csr->ncols = ncols;
  csr->nnz = nnz;
  csr->row_ptr = nullptr;
  csr->col_idx = nullptr;
  csr->values = nullptr;
  csr->diag_pos = nullptr;
  csr->allocated_bytes = 0;

  try {
    const size_t row_ptr_len = static_cast<size_t>(nrows) + 1;
    const size_t nnz_len = static_cast<size_t>(nnz);
    const size_t diag_len = with_diag_pos ? static_cast<size_t>(nrows) : 0;

    csr->row_ptr = aligned_new_array<int64_t>(row_ptr_len);
    csr->col_idx = aligned_new_array<int32_t>(nnz_len);
    csr->values = aligned_new_array<double>(nnz_len);
    csr->diag_pos = aligned_new_array<int64_t>(diag_len);

    csr->allocated_bytes = sizeof(CSRMatrix)
        + row_ptr_len * sizeof(int64_t)
        + nnz_len * sizeof(int32_t)
        + nnz_len * sizeof(double)
        + diag_len * sizeof(int64_t);
  } catch (...) {
    destroy_csr(csr);
    throw;
  }
  return csr;
}

inline double memory_use_bytes(const CSRMatrix * csr) {
  return csr ? static_cast<double>(csr->allocated_bytes) : 0.0;
}

/*!
  Synchronize diagonal entries in CSR storage after ReplaceMatrixDiagonal()
  mutates A.matrixDiagonal in place (critical for HPCG TestCG).
*/
inline void sync_diagonal(
    CSRMatrix * csr,
    const double * diag_values,
    int64_t nrows) {
  if (!csr || !csr->diag_pos || !diag_values) {
    return;
  }
  assert(nrows == csr->nrows);
  if (nrows != csr->nrows) {
    return;
  }
  const int64_t nnz = csr->nnz;
  const int64_t * const diag_pos = csr->diag_pos;
  double * const values = csr->values;
  for (int64_t i = 0; i < nrows; ++i) {
    const int64_t pos = diag_pos[i];
    if (pos >= 0 && pos < nnz) {
      values[pos] = diag_values[i];
    }
  }
}

/*!
  Build a contiguous 64-byte aligned CSR matrix from row-pointer arrays
  (such as HPCG's double** matrixValues and local_int_t** mtxIndL).
  Does NOT free or mutate the caller's original arrays.

  Notes for reuse (e.g. Step 3 microbenchmark):
  - Avoid signed char for RowLenT if any row can have >= 128 nonzeros (use int32_t/int64_t/uint8_t).
  - Pass mtx_diag = nullptr when diagonal tracking is not needed; when non-null, each
    mtx_diag[i] must point to the diagonal element within mtx_vals[i] (as in HPCG).
*/
template <typename RowLenT, typename ColIdxT>
inline CSRMatrix * build_csr_from_row_pointers(
    int64_t nrows,
    int64_t ncols,
    const RowLenT * nonzeros_in_row,
    ColIdxT * const * mtx_ind,
    double * const * mtx_vals,
    double * const * mtx_diag) {
  if (nrows < 0 || ncols < 0) {
    return nullptr;
  }
  if (nrows > 0 && (!nonzeros_in_row || !mtx_ind || !mtx_vals)) {
    return nullptr;
  }
  if (ncols > static_cast<int64_t>(std::numeric_limits<int32_t>::max()) + 1) {
    return nullptr;
  }

  int64_t total_nnz = 0;
  for (int64_t i = 0; i < nrows; ++i) {
    const int64_t row_len = static_cast<int64_t>(nonzeros_in_row[i]);
    if (row_len < 0 || row_len > std::numeric_limits<int64_t>::max() - total_nnz) {
      return nullptr;
    }
    total_nnz += row_len;
  }

  const bool track_diag = (mtx_diag != nullptr);
  CSRMatrix * csr = allocate_csr(nrows, ncols, total_nnz, track_diag);
  if (!csr) {
    return nullptr;
  }

  int64_t * const row_ptr = csr->row_ptr;
  int32_t * const col_idx = csr->col_idx;
  double  * const values  = csr->values;
  int64_t * const diag_pos = csr->diag_pos;

  int64_t offset = 0;
  row_ptr[0] = 0;
  for (int64_t i = 0; i < nrows; ++i) {
    const int64_t row_len = static_cast<int64_t>(nonzeros_in_row[i]);
    const ColIdxT * const cur_inds = mtx_ind[i];
    const double  * const cur_vals = mtx_vals[i];
    const double  * const cur_diag = track_diag ? mtx_diag[i] : nullptr;

    int64_t found_diag = -1;
    for (int64_t j = 0; j < row_len; ++j) {
      const int64_t col = static_cast<int64_t>(cur_inds[j]);
      assert(col >= 0 && col < ncols);
      if (col < 0 || col >= ncols) {
        destroy_csr(csr);
        return nullptr;
      }
      col_idx[offset + j] = static_cast<int32_t>(col);
      values[offset + j] = cur_vals[j];
      if (track_diag && (cur_vals + j == cur_diag)) {
        found_diag = offset + j;
      }
    }
    if (track_diag) {
      assert(cur_diag == nullptr || found_diag >= 0);
      diag_pos[i] = found_diag;
    }
    offset += row_len;
    row_ptr[i + 1] = offset;
  }

  assert(offset == total_nnz);
  return csr;
}

/*!
  Stage 1 (v1_csr): Pure scalar sequential CSR SpMV kernel.
  Explicitly disables auto-vectorization locally so Stage 1 cleanly isolates
  contiguous CSR memory layout & hardware prefetching from Stage 2 SIMD gains.
*/
#if defined(__GNUC__) && !defined(__clang__)
__attribute__((noinline, optimize("no-tree-vectorize")))
#elif defined(__clang__)
__attribute__((noinline))
#elif defined(_MSC_VER)
__declspec(noinline)
#endif
inline void spmv_csr_scalar(
    const CSRMatrix & csr,
    const double * SPMV_RESTRICT x,
    double * SPMV_RESTRICT y) {
  const int64_t nrows = csr.nrows;
  const int64_t * SPMV_RESTRICT row_ptr = csr.row_ptr;
  const int32_t * SPMV_RESTRICT col_idx = csr.col_idx;
  const double  * SPMV_RESTRICT values  = csr.values;

  for (int64_t i = 0; i < nrows; ++i) {
    const int64_t start = row_ptr[i];
    const int64_t end   = row_ptr[i + 1];
    double sum = 0.0;
#if defined(__clang__)
#pragma clang loop vectorize(disable)
#elif defined(_MSC_VER)
#pragma loop(no_vector)
#endif
    for (int64_t j = start; j < end; ++j) {
      sum += values[j] * x[col_idx[j]];
    }
    y[i] = sum;
  }
}

#if SPMV_HAVE_AVX2_FMA
namespace detail {

inline double hsum256_pd(__m256d v) {
  const __m128d lo = _mm256_castpd256_pd128(v);
  const __m128d hi = _mm256_extractf128_pd(v, 1);
  const __m128d s2 = _mm_add_pd(lo, hi);
  const __m128d sh = _mm_unpackhi_pd(s2, s2);
  return _mm_cvtsd_f64(_mm_add_sd(s2, sh));
}

} // namespace detail
#endif

/*!
  Stage 2 (v2_csr_simd): Single-threaded AVX2+FMA3 general CSR SpMV kernel.
  Design (selected via controlled 1T Raptor Lake A/B benchmarking on 104^3):
  - 2-accumulator 8-wide unrolled main loop using hardware gather
    (_mm_loadu_si128 + _mm256_i32gather_pd) + _mm256_loadu_pd + _mm256_fmadd_pd.
    On i7-14650HX (Raptor Cove, unaffected by GDS/Downfall), gather cuts loop
    body to 12 instructions and beats manual scalar packing at both 4-wide and
    8-wide (up to +16.6% vs 8-wide set_pd). Two accumulators break the FP64
    FMA latency chain for longer L1/L2-resident rows in general CSR workloads.
  - 4-wide cleanup loop followed by explicit straight-line 0..3 scalar tail
    (avoids GCC rolling scalar vmulsd/vaddsd loop observed when using an `if`
    4-wide block; tail accumulates independently of hsum256_pd).
  - Strictly unaligned loads (row_ptr[i] need not be 4-element aligned) and
    overflow-safe bounds checks (end - j >= 8/4, never reads past end). Handles
    nrows == 0, empty rows, and short rows (len < 4, len < 8) safely.
  - Preconditions (for general reuse in Step 3 microbenchmarks):
    1) x and y must not alias (SPMV_RESTRICT contract);
    2) 0 <= row_ptr[i] <= row_ptr[i + 1] <= nnz for all 0 <= i < nrows;
    3) 0 <= col_idx[k] < len(x) for all 0 <= k < nnz (gather sign-extends int32_t).
  - Cleanly falls back to spmv_csr_scalar when AVX2 or FMA3 is unavailable
    (SPMV_HAVE_AVX2_FMA handles GCC/Clang __AVX2__+__FMA__ and MSVC /arch:AVX2).
*/
inline void spmv_csr_avx2(
    const CSRMatrix & csr,
    const double * SPMV_RESTRICT x,
    double * SPMV_RESTRICT y) {
#if SPMV_HAVE_AVX2_FMA
  const int64_t nrows = csr.nrows;
  const int64_t * SPMV_RESTRICT row_ptr = csr.row_ptr;
  const int32_t * SPMV_RESTRICT col_idx = csr.col_idx;
  const double  * SPMV_RESTRICT values  = csr.values;

  for (int64_t i = 0; i < nrows; ++i) {
    const int64_t start = row_ptr[i];
    const int64_t end   = row_ptr[i + 1];
    int64_t j = start;
    __m256d acc0 = _mm256_setzero_pd();
    __m256d acc1 = _mm256_setzero_pd();

    for (; end - j >= 8; j += 8) {
      const __m128i idx0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(col_idx + j));
      const __m256d x0   = _mm256_i32gather_pd(x, idx0, 8);
      const __m256d v0   = _mm256_loadu_pd(values + j);
      acc0 = _mm256_fmadd_pd(v0, x0, acc0);

      const __m128i idx1 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(col_idx + j + 4));
      const __m256d x1   = _mm256_i32gather_pd(x, idx1, 8);
      const __m256d v1   = _mm256_loadu_pd(values + j + 4);
      acc1 = _mm256_fmadd_pd(v1, x1, acc1);
    }

    for (; end - j >= 4; j += 4) {
      const __m128i idx0 = _mm_loadu_si128(reinterpret_cast<const __m128i *>(col_idx + j));
      const __m256d x0   = _mm256_i32gather_pd(x, idx0, 8);
      const __m256d v0   = _mm256_loadu_pd(values + j);
      acc0 = _mm256_fmadd_pd(v0, x0, acc0);
    }

    double tail = 0.0;
    const int64_t rem = end - j;
    assert(rem >= 0 && rem < 4);
    if (rem == 3) {
      tail = (values[j] * x[col_idx[j]] + values[j + 1] * x[col_idx[j + 1]])
           + values[j + 2] * x[col_idx[j + 2]];
    } else if (rem == 2) {
      tail = values[j] * x[col_idx[j]] + values[j + 1] * x[col_idx[j + 1]];
    } else if (rem == 1) {
      tail = values[j] * x[col_idx[j]];
    }

    y[i] = detail::hsum256_pd(_mm256_add_pd(acc0, acc1)) + tail;
  }
#else
  spmv_csr_scalar(csr, x, y);
#endif
}

} // namespace spmv_csr

#endif // SPMV_CSR_HPP
