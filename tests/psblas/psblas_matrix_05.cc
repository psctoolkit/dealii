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

// Check the locally owned rows of a PSCToolkitWrappers::SparseMatrix with a
// single descriptor, built with reinit(IndexSet) or reinit(SparsityPattern),
// for a contiguous and a noncontiguous row partition:
// locally_owned_range_indices() and locally_owned_domain_indices() return the
// rows given to the matrix, in_local_range() is true exactly for these rows,
// and trace() adds the diagonal entry of each row once.

#include "deal.II/base/exceptions.h"
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>

#include <deal.II/lac/psblas_sparse_matrix.h>
#include <deal.II/lac/psblas_sparsity_pattern.h>

#include "../tests.h"


void
check(const PSCToolkitWrappers::SparseMatrix &matrix,
      const IndexSet                         &owned,
      const std::string                      &name)
{
  const MPI_Comm                communicator = matrix.get_mpi_communicator();
  const types::global_dof_index n            = owned.size();

  const auto report = [&](const bool ok) {
    return Utilities::MPI::logical_and(ok, communicator) ? "OK" : "FAILED";
  };

  const bool size_ok           = matrix.m() == n && matrix.n() == n;
  const bool range_ok          = matrix.locally_owned_range_indices() == owned;
  const bool domain_ok         = matrix.locally_owned_domain_indices() == owned;
  bool       in_local_range_ok = true;

  for (types::global_dof_index i = 0; i < n; ++i)
    if (matrix.in_local_range(i) != owned.is_element(i))
      in_local_range_ok = false;

  // recall diagonal entry of row i is 1 + i.
  const double trace = matrix.trace();

  deallog << name << ": size " << report(size_ok) << ", range "
          << report(range_ok) << ", domain " << report(domain_ok)
          << ", in_local_range " << report(in_local_range_ok) << ", trace "
          << report(trace == n * (n + 1.) / 2.) << std::endl;
}



void
test(const bool contiguous)
{
  const MPI_Comm     communicator = MPI_COMM_WORLD;
  const unsigned int rank = Utilities::MPI::this_mpi_process(communicator);
  const unsigned int n_processes =
    Utilities::MPI::n_mpi_processes(communicator);
  Assert(n_processes == 2,
         ExcMessage("This tet is supposed to run with 2 MPI processes"));
  const unsigned int rows_per_process = 4;

  // Either a block of consecutive rows, or every 2nd row.
  IndexSet owned(rows_per_process * n_processes);
  for (unsigned int i = 0; i < rows_per_process; ++i)
    owned.add_index(contiguous ? rank * rows_per_process + i :
                                 rank + i * n_processes);
  owned.compress();
  const std::string rows = contiguous ? "Contiguous" : "Noncontiguous";

  {
    PSCToolkitWrappers::SparseMatrix matrix;
    matrix.reinit(owned, communicator);
    for (const types::global_dof_index i : owned)
      matrix.set(i, i, 1. + i); // diagonal entry is i + 1
    matrix.compress();
    check(matrix, owned, rows + " rows, IndexSet");
  }

  {
    PSCToolkitWrappers::SparsityPattern sparsity_pattern(owned, communicator);
    for (const types::global_dof_index i : owned)
      sparsity_pattern.add(i, i);
    sparsity_pattern.compress();

    PSCToolkitWrappers::SparseMatrix matrix;
    matrix.reinit(sparsity_pattern, communicator);
    for (const types::global_dof_index i : owned)
      matrix.set(i, i, 1. + i);
    matrix.compress();
    check(matrix, owned, rows + " rows, SparsityPattern");
  }
}



int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  mpi_initlog();

  test(true);
  test(false);
}
