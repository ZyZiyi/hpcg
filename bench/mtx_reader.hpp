#ifndef BENCH_MTX_READER_HPP
#define BENCH_MTX_READER_HPP

/*!
 @file mtx_reader.hpp

 Fast Matrix Market (.mtx) coordinate reader producing a 64-byte aligned
 spmv_csr::CSRMatrix initialized with OpenMP First-Touch placement.

 Supports:
 - coordinate format
 - fields: real, integer, pattern (value = 1.0)
 - symmetry: general, symmetric, skew-symmetric
 - unsorted rows and duplicate (r, c) entries (sorted by col_idx, summed)
*/

#include "../src/SpMV_CSR.hpp"
#include "bench_common.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

#ifdef _OPENMP
#include <omp.h>
#endif

namespace bench {

struct MatrixStats {
  int64_t nrows = 0;
  int64_t ncols = 0;
  int64_t nnz = 0;
  double k_avg = 0.0;
  int64_t k_min = 0;
  int64_t k_max = 0;
  double k_std = 0.0;
  double k_cv = 0.0;        //!< dimensionless std / mean
  double k_p50 = 0.0;
  double k_p99 = 0.0;
  double max_to_avg = 0.0;
  double bytes_csr64 = 0.0;
  double ai_csr64 = 0.0;
};

inline MatrixStats compute_matrix_stats(const spmv_csr::CSRMatrix & csr) {
  MatrixStats st;
  st.nrows = csr.nrows;
  st.ncols = csr.ncols;
  st.nnz = csr.nnz;
  st.bytes_csr64 = bytes_csr64(csr.nrows, csr.ncols, csr.nnz);
  st.ai_csr64 = calc_ai(csr.nnz, st.bytes_csr64);

  if (csr.nrows <= 0) {
    return st;
  }

  std::vector<int64_t> deg(static_cast<size_t>(csr.nrows));
  double sum = 0.0;
  int64_t mn = csr.row_ptr[1] - csr.row_ptr[0];
  int64_t mx = mn;
  for (int64_t i = 0; i < csr.nrows; ++i) {
    const int64_t d = csr.row_ptr[i + 1] - csr.row_ptr[i];
    deg[static_cast<size_t>(i)] = d;
    sum += static_cast<double>(d);
    if (d < mn) mn = d;
    if (d > mx) mx = d;
  }
  st.k_min = mn;
  st.k_max = mx;
  st.k_avg = sum / static_cast<double>(csr.nrows);
  if (st.k_avg > 0.0) {
    st.max_to_avg = static_cast<double>(st.k_max) / st.k_avg;
  }

  if (csr.nrows > 1) {
    double ss = 0.0;
    for (int64_t d : deg) {
      const double diff = static_cast<double>(d) - st.k_avg;
      ss += diff * diff;
    }
    st.k_std = std::sqrt(ss / static_cast<double>(csr.nrows - 1));
  }
  if (st.k_avg > 0.0) {
    st.k_cv = st.k_std / st.k_avg;
  }

  std::sort(deg.begin(), deg.end());
  auto quant_int = [&](double q) -> double {
    if (deg.size() == 1) {
      return static_cast<double>(deg[0]);
    }
    const double pos = q * static_cast<double>(deg.size() - 1);
    const size_t lo = static_cast<size_t>(std::floor(pos));
    const size_t hi = std::min(lo + 1, deg.size() - 1);
    const double frac = pos - static_cast<double>(lo);
    return static_cast<double>(deg[lo]) * (1.0 - frac) + static_cast<double>(deg[hi]) * frac;
  };
  st.k_p50 = quant_int(0.50);
  st.k_p99 = quant_int(0.99);
  return st;
}

namespace mtx_detail {

inline std::string to_lower_ascii(std::string s) {
  for (char & ch : s) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return s;
}

inline bool read_full_line(FILE * fp, std::string & out) {
  out.clear();
  char buf[4096];
  while (std::fgets(buf, static_cast<int>(sizeof(buf)), fp) != nullptr) {
    out.append(buf);
    if (!out.empty() && out.back() == '\n') {
      return true;
    }
  }
  return !out.empty();
}

inline bool is_blank_line(const char * s) {
  while (*s != '\0') {
    if (!std::isspace(static_cast<unsigned char>(*s))) {
      return false;
    }
    ++s;
  }
  return true;
}

struct CooTriplet {
  int32_t r;
  int32_t c;
  double v;
};

struct ColVal {
  int32_t c;
  double v;
};

} // namespace mtx_detail

/*!
  Read a Matrix Market coordinate file into a 64B-aligned CSRMatrix with
  OpenMP First-Touch initialization. Returns nullptr and fills `err` on failure.
*/
inline spmv_csr::CSRMatrix * read_mtx_to_csr(const std::string & filepath, std::string & err) {
  err.clear();
  FILE * fp = std::fopen(filepath.c_str(), "rb");
  if (!fp) {
    err = "Failed to open Matrix Market file: " + filepath;
    return nullptr;
  }
  std::vector<char> io_buf(1 << 20);
  std::setvbuf(fp, io_buf.data(), _IOFBF, io_buf.size());

  auto fail = [&](const std::string & msg) -> spmv_csr::CSRMatrix * {
    std::fclose(fp);
    err = msg;
    return nullptr;
  };

  std::string line;
  if (!mtx_detail::read_full_line(fp, line)) {
    return fail("Empty Matrix Market file: " + filepath);
  }

  // Parse banner: %%MatrixMarket matrix coordinate <field> <symmetry>
  std::istringstream banner_ss(line);
  std::string b_tag, b_obj, b_fmt, b_field, b_sym;
  if (!(banner_ss >> b_tag >> b_obj >> b_fmt >> b_field >> b_sym)) {
    return fail("Invalid Matrix Market banner: " + line);
  }
  if (mtx_detail::to_lower_ascii(b_tag) != "%%matrixmarket") {
    return fail("Missing %%MatrixMarket banner in: " + filepath);
  }
  if (mtx_detail::to_lower_ascii(b_obj) != "matrix") {
    return fail("Unsupported Matrix Market object: " + b_obj);
  }
  if (mtx_detail::to_lower_ascii(b_fmt) != "coordinate") {
    return fail("Unsupported Matrix Market format (only coordinate supported): " + b_fmt);
  }

  const std::string field = mtx_detail::to_lower_ascii(b_field);
  enum class FieldKind { Real, Integer, Pattern };
  FieldKind fkind = FieldKind::Real;
  if (field == "real") {
    fkind = FieldKind::Real;
  } else if (field == "integer") {
    fkind = FieldKind::Integer;
  } else if (field == "pattern") {
    fkind = FieldKind::Pattern;
  } else {
    return fail("Unsupported Matrix Market field (expected real/integer/pattern): " + b_field);
  }

  const std::string sym = mtx_detail::to_lower_ascii(b_sym);
  enum class SymKind { General, Symmetric, SkewSymmetric };
  SymKind skind = SymKind::General;
  if (sym == "general") {
    skind = SymKind::General;
  } else if (sym == "symmetric") {
    skind = SymKind::Symmetric;
  } else if (sym == "skew-symmetric") {
    skind = SymKind::SkewSymmetric;
  } else {
    return fail("Unsupported Matrix Market symmetry (expected general/symmetric/skew-symmetric): " + b_sym);
  }

  // Skip comment (%) and blank lines to reach dimension line
  int64_t nrows = 0;
  int64_t ncols = 0;
  int64_t declared_nnz = 0;
  bool got_dims = false;
  while (mtx_detail::read_full_line(fp, line)) {
    const char * p = line.c_str();
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p == '\0' || *p == '%') {
      continue;
    }
    std::istringstream dims_ss(p);
    if (!(dims_ss >> nrows >> ncols >> declared_nnz)) {
      return fail("Failed to parse Matrix Market dimensions line: " + line);
    }
    got_dims = true;
    break;
  }
  if (!got_dims) {
    return fail("Missing dimensions line in Matrix Market file: " + filepath);
  }
  if (nrows < 0 || ncols < 0 || declared_nnz < 0) {
    return fail("Negative dimensions or nnz in Matrix Market file.");
  }
  const int64_t max_i32 = static_cast<int64_t>((std::numeric_limits<int32_t>::max)());
  if (nrows > max_i32 || ncols > max_i32) {
    return fail("Matrix dimensions exceed int32_t index limit.");
  }
  if ((skind == SymKind::Symmetric || skind == SymKind::SkewSymmetric) && nrows != ncols) {
    return fail("Symmetric/skew-symmetric Matrix Market matrix must be square.");
  }

  const int64_t max_i64 = (std::numeric_limits<int64_t>::max)();
  if (skind != SymKind::General && declared_nnz > max_i64 / 2) {
    return fail("Symmetric Matrix Market declared nnz would overflow int64_t.");
  }
  const size_t reserve_est = (skind == SymKind::General)
      ? static_cast<size_t>(declared_nnz)
      : static_cast<size_t>(std::min<int64_t>(declared_nnz * 2, declared_nnz + std::max<int64_t>(0, declared_nnz - nrows)));

  std::vector<mtx_detail::CooTriplet> coo;
  coo.reserve(reserve_est);
  std::vector<int64_t> raw_deg(static_cast<size_t>(nrows), 0);

  int64_t read_entries = 0;
  while (mtx_detail::read_full_line(fp, line)) {
    const char * p = line.c_str();
    while (*p != '\0' && std::isspace(static_cast<unsigned char>(*p))) ++p;
    if (*p == '\0' || *p == '%') {
      continue;
    }

    char * endp = nullptr;
    errno = 0;
    const long long r1 = std::strtoll(p, &endp, 10);
    if (errno != 0 || endp == p) {
      return fail("Invalid row index in Matrix Market file.");
    }
    p = endp;

    errno = 0;
    const long long c1 = std::strtoll(p, &endp, 10);
    if (errno != 0 || endp == p) {
      return fail("Invalid column index in Matrix Market file.");
    }
    p = endp;

    if (r1 < 1 || r1 > nrows || c1 < 1 || c1 > ncols) {
      return fail("Out-of-bounds Matrix Market entry (" +
                  std::to_string(r1) + ", " + std::to_string(c1) + ").");
    }

    double val = 1.0;
    if (fkind == FieldKind::Real) {
      errno = 0;
      val = std::strtod(p, &endp);
      if (endp == p) {
        return fail("Missing real value in Matrix Market file.");
      }
      if (!std::isfinite(val)) {
        return fail("Non-finite (NaN/Inf) real value in Matrix Market file.");
      }
    } else if (fkind == FieldKind::Integer) {
      errno = 0;
      const long long iv = std::strtoll(p, &endp, 10);
      if (errno != 0 || endp == p) {
        return fail("Invalid integer value in Matrix Market file.");
      }
      val = static_cast<double>(iv);
    }

    if (!mtx_detail::is_blank_line(endp)) {
      return fail("Unexpected trailing data in Matrix Market entry.");
    }
    if (skind == SymKind::SkewSymmetric && r1 == c1 && val != 0.0) {
      return fail("Skew-symmetric matrix has a nonzero diagonal.");
    }
    const int32_t r = static_cast<int32_t>(r1 - 1);
    const int32_t c = static_cast<int32_t>(c1 - 1);
    coo.push_back({r, c, val});
    ++raw_deg[static_cast<size_t>(r)];

    if (r != c) {
      if (skind == SymKind::Symmetric) {
        coo.push_back({c, r, val});
        ++raw_deg[static_cast<size_t>(c)];
      } else if (skind == SymKind::SkewSymmetric) {
        coo.push_back({c, r, -val});
        ++raw_deg[static_cast<size_t>(c)];
      }
    }
    ++read_entries;
  }
  if (std::ferror(fp)) return fail("I/O error reading Matrix Market data.");
  std::fclose(fp);

  if (read_entries != declared_nnz) {
    err = "Error: declared nnz=" + std::to_string(declared_nnz) +
          " but read " + std::to_string(read_entries) + " entries.";
    return nullptr;
  }

  // Build temporary CSR buckets from COO
  std::vector<int64_t> tmp_ptr(static_cast<size_t>(nrows) + 1, 0);
  for (int64_t i = 0; i < nrows; ++i) {
    tmp_ptr[static_cast<size_t>(i) + 1] = tmp_ptr[static_cast<size_t>(i)] + raw_deg[static_cast<size_t>(i)];
  }
  const int64_t total_raw = tmp_ptr[static_cast<size_t>(nrows)];
  std::vector<int64_t> cursor(tmp_ptr.begin(), tmp_ptr.begin() + nrows);
  std::vector<mtx_detail::ColVal> tmp_entries(static_cast<size_t>(total_raw));

  for (const auto & e : coo) {
    const int64_t dst = cursor[static_cast<size_t>(e.r)]++;
    tmp_entries[static_cast<size_t>(dst)] = {e.c, e.v};
  }
  // Free COO vector immediately to lower peak memory usage
  {
    std::vector<mtx_detail::CooTriplet>().swap(coo);
    std::vector<int64_t>().swap(cursor);
    std::vector<int64_t>().swap(raw_deg);
  }

  // Sort each row by ascending col_idx and sum any duplicate (r, c) entries
  std::vector<int64_t> final_deg(static_cast<size_t>(nrows), 0);
  int overflow = 0;
#ifdef _OPENMP
  #pragma omp parallel for schedule(static) reduction(|:overflow)
#endif
  for (int64_t i = 0; i < nrows; ++i) {
    const int64_t start = tmp_ptr[static_cast<size_t>(i)];
    const int64_t end = tmp_ptr[static_cast<size_t>(i) + 1];
    if (end - start <= 1) {
      final_deg[static_cast<size_t>(i)] = end - start;
      continue;
    }
    auto * row_begin = tmp_entries.data() + start;
    auto * row_end = tmp_entries.data() + end;
    std::sort(row_begin, row_end, [](const mtx_detail::ColVal & a, const mtx_detail::ColVal & b) {
      return a.c < b.c;
    });
    int64_t out = 0;
    for (int64_t k = 0; k < end - start; ++k) {
      if (out > 0 && row_begin[out - 1].c == row_begin[k].c) {
        row_begin[out - 1].v += row_begin[k].v;
        if (!std::isfinite(row_begin[out - 1].v)) overflow = 1;
      } else {
        row_begin[out++] = row_begin[k];
      }
    }
    final_deg[static_cast<size_t>(i)] = out;
  }

  if (overflow) {
    err = "Non-finite sum of duplicate Matrix Market entries.";
    return nullptr;
  }
  int64_t final_nnz = 0;
  for (int64_t i = 0; i < nrows; ++i) {
    final_nnz += final_deg[static_cast<size_t>(i)];
  }

  spmv_csr::CSRMatrix * csr = spmv_csr::allocate_csr(nrows, ncols, final_nnz, false);
  if (!csr) {
    err = "Failed to allocate CSRMatrix for: " + filepath;
    return nullptr;
  }

  csr->row_ptr[0] = 0;
  for (int64_t i = 0; i < nrows; ++i) {
    csr->row_ptr[i + 1] = csr->row_ptr[i] + final_deg[static_cast<size_t>(i)];
  }

  // Parallel First-Touch fill of 64B-aligned CSR arrays
#ifdef _OPENMP
  #pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < nrows; ++i) {
    const int64_t src_start = tmp_ptr[static_cast<size_t>(i)];
    const int64_t dst_start = csr->row_ptr[i];
    const int64_t len = final_deg[static_cast<size_t>(i)];
    for (int64_t k = 0; k < len; ++k) {
      const auto & cv = tmp_entries[static_cast<size_t>(src_start + k)];
      csr->col_idx[dst_start + k] = cv.c;
      csr->values[dst_start + k] = cv.v;
    }
  }

  err.clear();
  return csr;
}

} // namespace bench

#endif // BENCH_MTX_READER_HPP
