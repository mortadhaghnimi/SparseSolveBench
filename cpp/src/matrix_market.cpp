#include "sparse/matrix_market.hpp"

#include "sparse/exception.hpp"

#include <cctype>
#include <fstream>
#include <limits>
#include <sstream>
#include <string>
#include <vector>

namespace sparse {
namespace {

std::string to_lower(std::string text) {
  for (char& ch : text) {
    ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
  }
  return text;
}

bool is_comment_or_empty(const std::string& line) {
  std::size_t i = 0;
  while (i < line.size() && std::isspace(static_cast<unsigned char>(line[i]))) {
    ++i;
  }
  return i == line.size() || line[i] == '%';
}

std::string trim(const std::string& line) {
  std::size_t begin = 0;
  while (begin < line.size() && std::isspace(static_cast<unsigned char>(line[begin]))) {
    ++begin;
  }
  std::size_t end = line.size();
  while (end > begin && std::isspace(static_cast<unsigned char>(line[end - 1]))) {
    --end;
  }
  return line.substr(begin, end - begin);
}

}  // namespace

CsrMatrix<double> load_matrix_market(const std::string& path) {
  std::ifstream input(path);
  if (!input) {
    throw SparseError("Failed to open Matrix Market file: " + path);
  }

  std::string header;
  if (!std::getline(input, header)) {
    throw SparseError("Matrix Market file is empty: " + path);
  }
  header = trim(header);
  if (header.rfind("%%MatrixMarket", 0) != 0 && header.rfind("%%matrixmarket", 0) != 0) {
    // Accept case-insensitive banner.
    if (to_lower(header).rfind("%%matrixmarket", 0) != 0) {
      throw SparseError("Missing %%MatrixMarket banner in " + path);
    }
  }

  std::istringstream header_stream(header);
  std::string banner, object, format, field, symmetry;
  header_stream >> banner >> object >> format >> field >> symmetry;
  object = to_lower(object);
  format = to_lower(format);
  field = to_lower(field);
  symmetry = to_lower(symmetry);

  if (object != "matrix") {
    throw SparseError("Only Matrix Market matrix objects are supported");
  }
  if (format != "coordinate") {
    throw SparseError("Only Matrix Market coordinate format is supported for sparse matrices");
  }
  if (field != "real" && field != "integer" && field != "pattern") {
    throw SparseError("Only real, integer and pattern Matrix Market fields are supported");
  }
  if (symmetry != "general" && symmetry != "symmetric" && symmetry != "skew-symmetric" &&
      symmetry != "hermitian") {
    throw SparseError("Unsupported Matrix Market symmetry: " + symmetry);
  }
  const bool expand_symmetry = symmetry != "general";
  const bool skew = symmetry == "skew-symmetric";

  std::string line;
  Index nrows = 0;
  Index ncols = 0;
  Index stored_nnz = 0;
  bool have_size = false;
  while (std::getline(input, line)) {
    if (is_comment_or_empty(line)) {
      continue;
    }
    std::istringstream size_stream(line);
    long long m = 0;
    long long n = 0;
    long long nz = 0;
    if (!(size_stream >> m >> n >> nz)) {
      throw SparseError("Invalid Matrix Market size line in " + path);
    }
    if (m < 0 || n < 0 || nz < 0) {
      throw SparseError("Matrix Market dimensions and nnz must be nonnegative");
    }
    if (m > std::numeric_limits<Index>::max() || n > std::numeric_limits<Index>::max() ||
        nz > std::numeric_limits<Index>::max()) {
      throw SparseError("Matrix Market dimensions exceed 32-bit index range");
    }
    nrows = static_cast<Index>(m);
    ncols = static_cast<Index>(n);
    stored_nnz = static_cast<Index>(nz);
    have_size = true;
    break;
  }
  if (!have_size) {
    throw SparseError("Matrix Market size line is missing in " + path);
  }
  if (expand_symmetry && nrows != ncols) {
    throw SparseError("Symmetric Matrix Market matrices must be square");
  }

  std::vector<Index> rows;
  std::vector<Index> cols;
  std::vector<double> values;
  rows.reserve(static_cast<std::size_t>(stored_nnz) * (expand_symmetry ? 2 : 1));
  cols.reserve(rows.capacity());
  values.reserve(rows.capacity());

  Index read_nnz = 0;
  while (read_nnz < stored_nnz && std::getline(input, line)) {
    if (is_comment_or_empty(line)) {
      continue;
    }
    std::istringstream entry(line);
    long long i = 0;
    long long j = 0;
    double value = 1.0;
    if (!(entry >> i >> j)) {
      throw SparseError("Invalid Matrix Market entry in " + path);
    }
    if (field != "pattern") {
      if (!(entry >> value)) {
        throw SparseError("Missing Matrix Market numeric value in " + path);
      }
    }
    if (i < 1 || j < 1 || i > nrows || j > ncols) {
      throw SparseError("Matrix Market index out of range in " + path);
    }
    const Index row = static_cast<Index>(i - 1);
    const Index col = static_cast<Index>(j - 1);
    rows.push_back(row);
    cols.push_back(col);
    values.push_back(value);
    if (expand_symmetry && row != col) {
      rows.push_back(col);
      cols.push_back(row);
      values.push_back(skew ? -value : value);
    }
    if (skew && row == col && value != 0.0) {
      throw SparseError("Skew-symmetric Matrix Market diagonal entries must be zero");
    }
    ++read_nnz;
  }
  if (read_nnz != stored_nnz) {
    throw SparseError("Matrix Market file ended before all nonzero entries were read");
  }

  return csr_from_coo(nrows, ncols, rows, cols, values, true);
}

}  // namespace sparse
