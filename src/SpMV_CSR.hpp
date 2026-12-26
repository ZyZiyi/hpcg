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

} // namespace spmv_csr

#endif // SPMV_CSR_HPP
