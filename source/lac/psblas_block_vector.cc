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


#include <deal.II/lac/psblas_block_vector.h>

#ifdef DEAL_II_WITH_PSBLAS

DEAL_II_NAMESPACE_OPEN

namespace PSCToolkitWrappers
{
  BlockVector::BlockVector(const unsigned int n_blocks)
  {
    reinit(n_blocks);
  }



  BlockVector::BlockVector(const std::vector<IndexSet> &parallel_partitioning,
                           const MPI_Comm               communicator)
  {
    reinit(parallel_partitioning, communicator);
  }



  BlockVector::BlockVector(const std::vector<IndexSet> &parallel_partitioning,
                           const std::vector<IndexSet> &ghost_indices,
                           const MPI_Comm               communicator)
  {
    reinit(parallel_partitioning, ghost_indices, communicator);
  }



  BlockVector::BlockVector(const BlockVector &v)
  {
    this->block_indices = v.block_indices;

    this->components.resize(this->n_blocks());
    for (unsigned int i = 0; i < this->n_blocks(); ++i)
      this->components[i] = v.components[i];

    this->collect_sizes();
  }



  BlockVector::BlockVector(BlockVector &&v) noexcept
  {
    // initialize a minimal, valid object and swap
    reinit(0);
    swap(v);
  }



  BlockVector &
  BlockVector::operator=(const value_type value)
  {
    BaseClass::operator=(value);
    return *this;
  }



  BlockVector &
  BlockVector::operator=(const BlockVector &v)
  {
    if (this == &v)
      return *this;

    // we only allow assignment to vectors with the same number of blocks
    // or to an empty BlockVector
    Assert(this->n_blocks() == 0 || this->n_blocks() == v.n_blocks(),
           ExcDimensionMismatch(this->n_blocks(), v.n_blocks()));

    if (this->n_blocks() != v.n_blocks())
      this->block_indices = v.block_indices;

    this->components.resize(this->n_blocks());
    for (unsigned int i = 0; i < this->n_blocks(); ++i)
      this->components[i] = v.components[i]; // copy assignment

    this->collect_sizes();
    return *this;
  }



  BlockVector &
  BlockVector::operator=(BlockVector &&v) noexcept
  {
    swap(v);
    return *this;
  }



  void
  BlockVector::reinit(const unsigned int n_blocks)
  {
    this->block_indices.reinit(n_blocks, 0);

    this->components.resize(n_blocks);
    for (auto &c : this->components)
      c.clear();
  }



  void
  BlockVector::reinit(const std::vector<IndexSet> &parallel_partitioning,
                      const MPI_Comm               communicator,
                      const bool                   omit_zeroing_entries)
  {
    // update the number of blocks
    this->block_indices.reinit(parallel_partitioning.size(), 0);

    // initialize each block
    this->components.resize(this->n_blocks());
    for (unsigned int i = 0; i < this->n_blocks(); ++i)
      this->components[i].reinit(parallel_partitioning[i],
                                 communicator,
                                 omit_zeroing_entries);

    // update block indices content
    this->collect_sizes();
  }



  void
  BlockVector::reinit(const std::vector<IndexSet> &parallel_partitioning,
                      const std::vector<IndexSet> &ghost_indices,
                      const MPI_Comm               communicator)
  {
    AssertDimension(parallel_partitioning.size(), ghost_indices.size());

    // update the number of blocks
    this->block_indices.reinit(parallel_partitioning.size(), 0);

    // initialize each block
    this->components.resize(this->n_blocks());
    for (unsigned int i = 0; i < this->n_blocks(); ++i)
      this->components[i].reinit(parallel_partitioning[i],
                                 ghost_indices[i],
                                 communicator);

    // update block indices content
    this->collect_sizes();
  }



  void
  BlockVector::reinit(const BlockVector &v, const bool omit_zeroing_entries)
  {
    if (this->n_blocks() != v.n_blocks())
      this->block_indices = v.get_block_indices();

    this->components.resize(this->n_blocks());
    for (unsigned int i = 0; i < this->n_blocks(); ++i)
      this->components[i].reinit(v.components[i], omit_zeroing_entries);

    this->collect_sizes();
  }



  void
  BlockVector::clear()
  {
    reinit(0);
  }



  bool
  BlockVector::in_local_range(const size_type index) const
  {
    const std::pair<size_type, size_type> local_index =
      this->block_indices.global_to_local(index);
    return this->block(local_index.first).in_local_range(local_index.second);
  }



  void
  BlockVector::swap(BlockVector &v) noexcept
  {
    this->components.swap(v.components);
    this->block_indices.swap(v.block_indices);
  }


  void
  BlockVector::print(std::ostream      &out,
                     const unsigned int precision,
                     const bool         scientific,
                     const bool         across) const
  {
    for (unsigned int i = 0; i < this->n_blocks(); ++i)
      {
        if (across)
          out << 'C' << i << ':';
        else
          out << "Component " << i << std::endl;
        this->components[i].print(out, precision, scientific, across);
      }
  }

} // namespace PSCToolkitWrappers

DEAL_II_NAMESPACE_CLOSE

#endif // DEAL_II_WITH_PSBLAS
