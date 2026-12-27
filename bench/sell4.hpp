#ifndef BENCH_SELL4_HPP
#define BENCH_SELL4_HPP

/*!
 @file sell4.hpp

 Optional Advanced-track SELL-4 (Sliced ELLPACK with slice height C = 4,
 matching 256-bit AVX2 = 4 x FP64) container and SpMV kernels.

 Layout inside slice s covering rows [r0, min(r0 + 4, nrows)):
 - width = max row length among the rows in the slice
 - slice stores 4 * width entries starting at slice_ptr[s]
 - entry (k, lane) for 0 <= k < width, 0 <= lane < 4 is at base + 4 * k + lane
 - padded slots store col_idx = 0, values = 0.0 (safe whenever ncols > 0;
   empty slices with width == 0 never dereference x)
 - zero horizontal reduction: each 256-bit accumulator holds 4 rows directly.
*/

#include "../src/SpMV_CSR.hpp"

#include <algorithm>
#include <cstdint>
#include <limits>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bench {

struct SELL4Matrix {
  int64_t nrows = 0;
  int64_t ncols = 0;
  int64_t nnz = 0;
  int64_t padded_nnz = 0;
  int64_t num_slices = 0;
  int64_t * slice_ptr = nullptr; //!< length num_slices + 1, 64B-aligned
  int32_t * col_idx = nullptr;   //!< length padded_nnz, 64B-aligned
  double  * values = nullptr;    //!< length padded_nnz, 64B-aligned
  size_t allocated_bytes = 0;
  double padding_ratio = 1.0;
};

inline void destroy_sell4(SELL4Matrix * mat) {
  if (!mat) {
    return;
  }
  spmv_csr::aligned_free_64(mat->slice_ptr);
  spmv_csr::aligned_free_64(mat->col_idx);
  spmv_csr::aligned_free_64(mat->values);
  delete mat;
}

/*!
  Build a SELL-4 matrix from CSR, returning nullptr without allocating data
  buffers if the theoretical padding ratio exceeds `max_padding_ratio`.
*/
inline SELL4Matrix * build_sell4_from_csr(
    const spmv_csr::CSRMatrix & csr,
    double max_padding_ratio = 5.0,
    double * out_padding_ratio = nullptr) {
  if (csr.nrows < 0 || csr.ncols < 0 || csr.nnz < 0) {
    if (out_padding_ratio) *out_padding_ratio = 0.0;
    return nullptr;
  }
  const int64_t nrows = csr.nrows;
  const int64_t num_slices = (nrows + 3) / 4;

  // Phase 1: compute theoretical slice offsets and check padding guard
  int64_t * slice_ptr = spmv_csr::aligned_new_array<int64_t>(static_cast<size_t>(num_slices) + 1);
  slice_ptr[0] = 0;
  bool overflow = false;
  for (int64_t s = 0; s < num_slices; ++s) {
    const int64_t r0 = s * 4;
    const int64_t r1 = std::min(r0 + 4, nrows);
    int64_t max_w = 0;
    for (int64_t r = r0; r < r1; ++r) {
      const int64_t len = csr.row_ptr[r + 1] - csr.row_ptr[r];
      if (len > max_w) {
        max_w = len;
      }
    }
    if (max_w > (std::numeric_limits<int64_t>::max)() / 4 ||
        4 * max_w > (std::numeric_limits<int64_t>::max)() - slice_ptr[s]) {
      overflow = true;
      break;
    }
    slice_ptr[s + 1] = slice_ptr[s] + 4 * max_w;
  }

  if (overflow) {
    spmv_csr::aligned_free_64(slice_ptr);
    if (out_padding_ratio) {
      *out_padding_ratio = std::numeric_limits<double>::infinity();
    }
    return nullptr;
  }

  const int64_t padded_nnz = slice_ptr[num_slices];
  const double ratio = (csr.nnz > 0)
      ? (static_cast<double>(padded_nnz) / static_cast<double>(csr.nnz))
      : 1.0;
  if (out_padding_ratio) {
    *out_padding_ratio = ratio;
  }
  if (csr.nnz > 0 && ratio > max_padding_ratio) {
    spmv_csr::aligned_free_64(slice_ptr);
    return nullptr;
  }

  SELL4Matrix * mat = new SELL4Matrix();
  mat->nrows = nrows;
  mat->ncols = csr.ncols;
  mat->nnz = csr.nnz;
  mat->padded_nnz = padded_nnz;
  mat->num_slices = num_slices;
  mat->slice_ptr = slice_ptr;
  mat->padding_ratio = ratio;

  try {
    const size_t pn = static_cast<size_t>(padded_nnz);
    mat->col_idx = spmv_csr::aligned_new_array<int32_t>(pn);
    mat->values = spmv_csr::aligned_new_array<double>(pn);
    mat->allocated_bytes = sizeof(SELL4Matrix)
        + (static_cast<size_t>(num_slices) + 1) * sizeof(int64_t)
        + pn * (sizeof(int32_t) + sizeof(double));
  } catch (...) {
    destroy_sell4(mat);
    throw;
  }

  // Phase 2: parallel First-Touch fill
#ifdef _OPENMP
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t s = 0; s < num_slices; ++s) {
    const int64_t r0 = s * 4;
    const int64_t base = mat->slice_ptr[s];
    const int64_t width = (mat->slice_ptr[s + 1] - base) >> 2;
    if (width == 0) {
      continue;
    }

    int64_t row_start[4];
    int64_t row_len[4];
    for (int lane = 0; lane < 4; ++lane) {
      const int64_t r = r0 + lane;
      if (r < nrows) {
        row_start[lane] = csr.row_ptr[r];
        row_len[lane] = csr.row_ptr[r + 1] - csr.row_ptr[r];
      } else {
        row_start[lane] = 0;
        row_len[lane] = 0;
      }
    }

    for (int64_t k = 0; k < width; ++k) {
      const int64_t dst = base + k * 4;
      for (int lane = 0; lane < 4; ++lane) {
        if (k < row_len[lane]) {
          const int64_t idx = row_start[lane] + k;
          mat->col_idx[dst + lane] = csr.col_idx[idx];
          mat->values[dst + lane] = csr.values[idx];
        } else {
          mat->col_idx[dst + lane] = 0;
          mat->values[dst + lane] = 0.0;
        }
      }
    }
  }

  return mat;
}

namespace sell4_detail {

inline void spmv_sell4_slice(
    int64_t base,
    int64_t end_off,
    const int32_t * SPMV_RESTRICT col_idx,
    const double * SPMV_RESTRICT values,
    const double * SPMV_RESTRICT x,
    double * SPMV_RESTRICT y,
    int64_t r0,
    int64_t nrows) {
  const int64_t width = (end_off - base) >> 2;
#if SPMV_HAVE_AVX2_FMA
  __m256d acc0 = _mm256_setzero_pd();
  __m256d acc1 = _mm256_setzero_pd();
  int64_t k = 0;

  for (; width - k >= 2; k += 2) {
    const int64_t off0 = base + (k << 2);
    const __m128i idx0 = _mm_load_si128(reinterpret_cast<const __m128i *>(col_idx + off0));
    const __m256d x0   = _mm256_i32gather_pd(x, idx0, 8);
    const __m256d v0   = _mm256_load_pd(values + off0);
    acc0 = _mm256_fmadd_pd(v0, x0, acc0);

    const int64_t off1 = off0 + 4;
    const __m128i idx1 = _mm_load_si128(reinterpret_cast<const __m128i *>(col_idx + off1));
    const __m256d x1   = _mm256_i32gather_pd(x, idx1, 8);
    const __m256d v1   = _mm256_load_pd(values + off1);
    acc1 = _mm256_fmadd_pd(v1, x1, acc1);
  }

  for (; k < width; ++k) {
    const int64_t off = base + (k << 2);
    const __m128i idx = _mm_load_si128(reinterpret_cast<const __m128i *>(col_idx + off));
    const __m256d xv  = _mm256_i32gather_pd(x, idx, 8);
    const __m256d vv  = _mm256_load_pd(values + off);
    acc0 = _mm256_fmadd_pd(vv, xv, acc0);
  }

  const __m256d sum = _mm256_add_pd(acc0, acc1);
  if (r0 + 4 <= nrows) {
    _mm256_storeu_pd(y + r0, sum);
  } else {
    alignas(32) double tmp[4];
    _mm256_store_pd(tmp, sum);
    const int64_t rem = nrows - r0;
    for (int64_t lane = 0; lane < rem; ++lane) {
      y[r0 + lane] = tmp[lane];
    }
  }
#else
  double acc[4] = {0.0, 0.0, 0.0, 0.0};
  for (int64_t k = 0; k < width; ++k) {
    const int64_t off = base + (k << 2);
    for (int lane = 0; lane < 4; ++lane) {
      acc[lane] += values[off + lane] * x[col_idx[off + lane]];
    }
  }
  const int64_t rem = std::min<int64_t>(4, nrows - r0);
  for (int64_t lane = 0; lane < rem; ++lane) {
    y[r0 + lane] = acc[lane];
  }
#endif
}

} // namespace sell4_detail

inline void spmv_sell4_avx2_omp_static(
    const SELL4Matrix & mat,
    const double * SPMV_RESTRICT x,
    double * SPMV_RESTRICT y) {
  const int64_t num_slices = mat.num_slices;
  if (num_slices <= 0) {
    return;
  }
  const int64_t nrows = mat.nrows;
  const int64_t * SPMV_RESTRICT slice_ptr = mat.slice_ptr;
  const int32_t * SPMV_RESTRICT col_idx = mat.col_idx;
  const double  * SPMV_RESTRICT values = mat.values;

#ifdef _OPENMP
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t s = 0; s < num_slices; ++s) {
    sell4_detail::spmv_sell4_slice(
        slice_ptr[s], slice_ptr[s + 1], col_idx, values, x, y, s * 4, nrows);
  }
}

inline void spmv_sell4_avx2_omp_dynamic(
    const SELL4Matrix & mat,
    const double * SPMV_RESTRICT x,
    double * SPMV_RESTRICT y) {
  const int64_t num_slices = mat.num_slices;
  if (num_slices <= 0) {
    return;
  }
  const int64_t nrows = mat.nrows;
  const int64_t * SPMV_RESTRICT slice_ptr = mat.slice_ptr;
  const int32_t * SPMV_RESTRICT col_idx = mat.col_idx;
  const double  * SPMV_RESTRICT values = mat.values;

#ifdef _OPENMP
  const int64_t nthreads = std::max<int64_t>(1, static_cast<int64_t>(omp_get_max_threads()));
  const int64_t chunk = std::clamp<int64_t>(num_slices / (nthreads * 16), 1, 256);
  #pragma omp parallel for schedule(dynamic, chunk)
#endif
  for (int64_t s = 0; s < num_slices; ++s) {
    sell4_detail::spmv_sell4_slice(
        slice_ptr[s], slice_ptr[s + 1], col_idx, values, x, y, s * 4, nrows);
  }
}

} // namespace bench

#endif // BENCH_SELL4_HPP
