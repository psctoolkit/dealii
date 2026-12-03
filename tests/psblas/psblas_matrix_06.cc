// -----------------------------------------------------------------------------
//
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception OR LGPL-2.1-or-later
// Copyright (C) 2026 by the deal.II authors
//
// This file is part of the deal.II library.
//
// Detailed license information governing the source code and contributions
// can be found in LICENSE.md and CONTRIBUTING.md at the top level directory.
//
// -----------------------------------------------------------------------------

#include <deal.II/lac/dynamic_sparsity_pattern.h>
#include <deal.II/lac/psblas_block_sparse_matrix.h>
#include <deal.II/lac/psblas_sparse_matrix.h>
#include <deal.II/lac/psblas_vector.h>

#include "../tests.h"

// Check l1_norm(), linfty_norm(), and frobenius_norm() of PSBLAS matrices
// against the values computed from their entries: for a nonsymmetric square
// matrix with one descriptor, and for rectangular blocks with separate row and
// column descriptors, whose rows are inserted by processes that do not own
// them and where some processes own no rows or columns. Also check
// Vector::linfty_norm(), which the l1 norm relies on.

namespace
{
  double
  square_entry(const unsigned int i, const unsigned int j)
  {
    if (i == j)
      return 1. + i;
    if (j == i + 1)
      return -(2. + 0.5 * i);
    if (j + 1 == i)
      return 0.25 * i;
    return 0.;
  }

  double
  block_entry(const unsigned int r,
              const unsigned int c,
              const unsigned int i,
              const unsigned int j,
              const unsigned int n_columns)
  {
    if (j != (i + 2 * r + c) % n_columns &&
        j != (2 * i + r + c + 1) % n_columns)
      return 0.;
    return 0.5 * (1 + r + c) + 0.125 * i - 0.25 * j;
  }

  template <typename Entry>
  void
  check_norms(const PSCToolkitWrappers::SparseMatrix &matrix,
              const unsigned int                      m,
              const unsigned int                      n,
              const Entry                            &entry,
              const std::string                      &name)
  {
    std::vector<double> column_sums(n, 0.);
    double              linfty = 0., frobenius = 0.;
    for (unsigned int i = 0; i < m; ++i)
      {
        double row_sum = 0.;
        for (unsigned int j = 0; j < n; ++j)
          {
            const double value = entry(i, j);
            row_sum += std::abs(value);
            column_sums[j] += std::abs(value);
            frobenius += value * value;
          }
        linfty = std::max(linfty, row_sum);
      }
    const double l1 = *std::max_element(column_sums.begin(), column_sums.end());
    frobenius       = std::sqrt(frobenius);

    const double computed_l1        = matrix.l1_norm();
    const double computed_linfty    = matrix.linfty_norm();
    const double computed_frobenius = matrix.frobenius_norm();
    AssertThrow(std::abs(computed_l1 - l1) < 1e-12, ExcInternalError());
    AssertThrow(std::abs(computed_linfty - linfty) < 1e-12, ExcInternalError());
    AssertThrow(std::abs(computed_frobenius - frobenius) < 1e-12,
                ExcInternalError());

    if (Utilities::MPI::this_mpi_process(matrix.get_mpi_communicator()) == 0)
      deallog << name << ": l1 " << computed_l1 << ", linfty "
              << computed_linfty << ", frobenius " << computed_frobenius
              << std::endl;
  }
} // namespace

int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  mpi_initlog();

  const MPI_Comm     comm = MPI_COMM_WORLD;
  const unsigned int rank = Utilities::MPI::this_mpi_process(comm);
  const unsigned int np   = Utilities::MPI::n_mpi_processes(comm);

  // Square matrix whose column sums combine rows of two processes.
  const unsigned int n = 4 * np;
  IndexSet           owned(n);
  owned.add_range(4 * rank, 4 * rank + 4);
  DynamicSparsityPattern dsp(n, n);
  for (unsigned int i = 0; i < n; ++i)
    for (unsigned int j = 0; j < n; ++j)
      if (square_entry(i, j) != 0.)
        dsp.add(i, j);
  PSCToolkitWrappers::SparseMatrix matrix;
  matrix.reinit(owned, dsp, comm);
  for (const auto i : owned)
    for (unsigned int j = 0; j < n; ++j)
      if (square_entry(i, j) != 0.)
        matrix.add(i, j, square_entry(i, j));
  matrix.compress();
  check_norms(matrix, n, n, square_entry, "square");

  // Rectangular blocks. Process p owns the indices i with i % np == p, and
  // inserts the rows i with (i + 1) % np == p.
  std::vector<IndexSet> rows{IndexSet(2 * np + 1), IndexSet(np - 1)};
  std::vector<IndexSet> columns{IndexSet(np + 2),
                                IndexSet(2 * np),
                                IndexSet(1)};
  for (auto *partitions : {&rows, &columns})
    for (auto &partition : *partitions)
      for (unsigned int i = 0; i < partition.size(); ++i)
        if (i % np == rank)
          partition.add_index(i);
  PSCToolkitWrappers::BlockSparseMatrix block_matrix;
  block_matrix.reinit(rows, columns, comm);
  unsigned int row_offset = 0;
  for (unsigned int r = 0; r < rows.size(); ++r)
    {
      unsigned int column_offset = 0;
      for (unsigned int c = 0; c < columns.size(); ++c)
        {
          for (unsigned int i = 0; i < rows[r].size(); ++i)
            if ((i + 1) % np == rank)
              for (unsigned int j = 0; j < columns[c].size(); ++j)
                {
                  const double value =
                    block_entry(r, c, i, j, columns[c].size());
                  if (value != 0.)
                    block_matrix.add(row_offset + i, column_offset + j, value);
                }
          column_offset += columns[c].size();
        }
      row_offset += rows[r].size();
    }
  block_matrix.compress();
  for (unsigned int r = 0; r < rows.size(); ++r)
    for (unsigned int c = 0; c < columns.size(); ++c)
      check_norms(
        block_matrix.block(r, c),
        rows[r].size(),
        columns[c].size(),
        [&](const unsigned int i, const unsigned int j) {
          return block_entry(r, c, i, j, columns[c].size());
        },
        "block(" + std::to_string(r) + "," + std::to_string(c) + ")");


  PSCToolkitWrappers::Vector v(owned, comm);
  for (const auto i : owned)
    v(i) = (i % 2 == 0 ? 1. : -1.) * (1. + i);
  v.compress(VectorOperation::insert);
  const double vector_linfty = v.linfty_norm();
  const double vector_l1     = v.l1_norm();
  AssertThrow(vector_linfty == n, ExcInternalError());
  AssertThrow(vector_l1 == n * (n + 1.) / 2., ExcInternalError());
  if (rank == 0)
    deallog << "vector: linfty " << vector_linfty << ", l1 " << vector_l1
            << std::endl;
}
