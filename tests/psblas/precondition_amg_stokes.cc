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

// Solve the Stokes equations in the lid-driven cavity with Taylor-Hood
// elements and PSBLAS block matrices and vectors, on a sequence of uniformly
// refined meshes. The saddle point system is solved by FGMRES with an upper
// block triangular preconditioner. Both of its diagonal blocks, the velocity
// Laplacian A and the pressure mass matrix Q, are inverted by an inner CG
// solve preconditioned with AMG4PSBLAS.

#include <deal.II/base/function.h>
#include <deal.II/base/index_set.h>
#include <deal.II/base/mpi.h>
#include <deal.II/base/quadrature_lib.h>

#include <deal.II/distributed/tria.h>

#include <deal.II/dofs/dof_handler.h>
#include <deal.II/dofs/dof_renumbering.h>
#include <deal.II/dofs/dof_tools.h>

#include <deal.II/fe/fe_q.h>
#include <deal.II/fe/fe_system.h>
#include <deal.II/fe/fe_values.h>

#include <deal.II/grid/grid_generator.h>

#include <deal.II/lac/affine_constraints.h>
#include <deal.II/lac/block_sparsity_pattern.h>
#include <deal.II/lac/full_matrix.h>
#include <deal.II/lac/psblas_block_sparse_matrix.h>
#include <deal.II/lac/psblas_block_vector.h>
#include <deal.II/lac/psblas_precondition.h>
#include <deal.II/lac/psblas_sparse_matrix.h>
#include <deal.II/lac/psblas_vector.h>
#include <deal.II/lac/solver_cg.h>
#include <deal.II/lac/solver_control.h>
#include <deal.II/lac/solver_gmres.h>
#include <deal.II/lac/sparsity_tools.h>
#include <deal.II/lac/vector.h>

#include <deal.II/numerics/vector_tools.h>

#include <vector>

#include "../tests.h"

using namespace dealii;

using VectorType      = PSCToolkitWrappers::Vector;
using BlockVectorType = PSCToolkitWrappers::BlockVector;
using MatrixType      = PSCToolkitWrappers::SparseMatrix;
using BlockMatrixType = PSCToolkitWrappers::BlockSparseMatrix;



// u = (1,0) on the lid y = 1, including its two corners, and u = 0 on the
// other three walls.
class BoundaryConditions : public Function<2>
{
public:
  BoundaryConditions()
    : Function<2>(3)
  {}

  double
  value(const Point<2> &p, const unsigned int component = 0) const override
  {
    return (component == 0 && std::abs(p[1] - 1.) < 1e-12) ? 1. : 0.;
  }
};



// AMG4PSBLAS settings of one diagonal block: one V-cycle of smoothed
// aggregation with forward-backward Gauss-Seidel smoothing, and block Jacobi on
// the distributed coarsest matrix.
PSCToolkitWrappers::PreconditionAMG::AdditionalData
amg_data(const unsigned int n_smoother_sweeps)
{
  PSCToolkitWrappers::PreconditionAMG::AdditionalData data;
  data.cycle_type              = "VCYCLE";
  data.n_cycles                = 1;
  data.aggregation_threshold   = 1e-2;
  data.aggregation_type        = "SOC1";
  data.parallel_aggr_algorithm = "DECOUPLED";
  data.aggr_prol               = "SMOOTHED";
  data.aggr_filter             = "FILTER";
  data.smoother_type           = "FBGS";
  data.smoother_sweeps         = n_smoother_sweeps;
  data.coarse_type             = "BJAC";
  data.coarse_mat_type         = "DIST";
  return data;
}



// Inverse of a symmetric positive definite diagonal block: CG preconditioned
// with AMG4PSBLAS, up to a relative tolerance of 1e-2.
class InverseMatrix
{
public:
  InverseMatrix(const MatrixType &matrix,
                const PSCToolkitWrappers::PreconditionAMG::AdditionalData &data)
    : matrix(matrix)
  {
    preconditioner.initialize(matrix, data);
  }

  void
  vmult(VectorType &dst, const VectorType &src) const
  {
    dst               = 0.;
    const double norm = src.l2_norm();
    if (norm == 0.)
      return;

    SolverControl        control(200, 1e-6 * norm, false, false);
    SolverCG<VectorType> solver(control);
    solver.solve(matrix, dst, src, preconditioner);
  }

private:
  const MatrixType                   &matrix;
  PSCToolkitWrappers::PreconditionAMG preconditioner;
};



// Upper block triangular preconditioner [A B^T; 0 -Q]^{-1} for the system
// [A B^T; B 0]. Q approximates the Schur complement B A^{-1} B^T.
class BlockPreconditioner
{
public:
  BlockPreconditioner(const BlockMatrixType &matrix,
                      const InverseMatrix   &velocity,
                      const InverseMatrix   &pressure,
                      const BlockVectorType &layout)
    : matrix(matrix)
    , velocity(velocity)
    , pressure(pressure)
  {
    work.reinit(layout);
  }

  void
  vmult(BlockVectorType &dst, const BlockVectorType &src) const
  {
    pressure.vmult(dst.block(1), src.block(1));
    dst.block(1) *= -1.;
    matrix.block(0, 1).vmult(work.block(0), dst.block(1));
    work.block(0).sadd(-1., 1., src.block(0));
    velocity.vmult(dst.block(0), work.block(0));
  }

private:
  const BlockMatrixType  &matrix;
  const InverseMatrix    &velocity;
  const InverseMatrix    &pressure;
  mutable BlockVectorType work;
};



class StokesProblem
{
public:
  StokesProblem();

  void
  run();

private:
  void
  setup_system();
  void
  assemble_system();
  void
  solve();

  const MPI_Comm                          mpi_communicator;
  parallel::distributed::Triangulation<2> triangulation;
  const FESystem<2>                       fe;
  DoFHandler<2>                           dof_handler;

  std::vector<IndexSet>     owned_partitioning;
  std::vector<IndexSet>     relevant_partitioning;
  types::global_dof_index   n_velocity_dofs = 0;
  AffineConstraints<double> constraints;

  BlockMatrixType system_matrix;
  MatrixType      pressure_mass_matrix;
  BlockVectorType solution;
  BlockVectorType system_rhs;
};



StokesProblem::StokesProblem()
  : mpi_communicator(MPI_COMM_WORLD)
  , triangulation(mpi_communicator)
  , fe(FE_Q<2>(2), 2, FE_Q<2>(1), 1)
  , dof_handler(triangulation)
{}



void
StokesProblem::setup_system()
{
  dof_handler.distribute_dofs(fe);
  const std::vector<unsigned int> block_component{0, 0, 1};
  DoFRenumbering::component_wise(dof_handler, block_component);

  const std::vector<types::global_dof_index> dofs_per_block =
    DoFTools::count_dofs_per_fe_block(dof_handler, block_component);
  n_velocity_dofs = dofs_per_block[0];

  const IndexSet owned = dof_handler.locally_owned_dofs();
  const IndexSet relevant =
    DoFTools::extract_locally_relevant_dofs(dof_handler);
  owned_partitioning    = {owned.get_view(0, n_velocity_dofs),
                           owned.get_view(n_velocity_dofs, dof_handler.n_dofs())};
  relevant_partitioning = {relevant.get_view(0, n_velocity_dofs),
                           relevant.get_view(n_velocity_dofs,
                                             dof_handler.n_dofs())};

  // Velocity is prescribed on the whole boundary, so the pressure is only
  // determined up to a constant. The right hand side is consistent, and FGMRES
  // converges without fixing the constant.
  constraints.clear();
  constraints.reinit(owned, relevant);
  DoFTools::make_hanging_node_constraints(dof_handler, constraints);
  VectorTools::interpolate_boundary_values(dof_handler,
                                           types::boundary_id(0),
                                           BoundaryConditions(),
                                           constraints,
                                           fe.component_mask(
                                             FEValuesExtractors::Vector(0)));
  constraints.close();

  // pressure-pressure block of the sparsity pattern is also used for Q.
  BlockDynamicSparsityPattern dsp(2, 2);
  for (unsigned int i = 0; i < 2; ++i)
    for (unsigned int j = 0; j < 2; ++j)
      dsp.block(i, j).reinit(dofs_per_block[i],
                             dofs_per_block[j],
                             relevant_partitioning[i]);
  dsp.collect_sizes();
  DoFTools::make_sparsity_pattern(dof_handler, dsp, constraints, false);
  SparsityTools::distribute_sparsity_pattern(dsp,
                                             owned,
                                             mpi_communicator,
                                             relevant);

  system_matrix.reinit(owned_partitioning, dsp, mpi_communicator);
  pressure_mass_matrix.reinit(owned_partitioning[1],
                              owned_partitioning[1],
                              dsp.block(1, 1),
                              mpi_communicator);

  solution.reinit(owned_partitioning, mpi_communicator);
  system_rhs.reinit(owned_partitioning, mpi_communicator);
}



void
StokesProblem::assemble_system()
{
  const QGauss<2>                  quadrature(3);
  FEValues<2>                      fe_values(fe,
                        quadrature,
                        update_values | update_gradients | update_JxW_values);
  const FEValuesExtractors::Vector velocities(0);
  const FEValuesExtractors::Scalar pressure(2);

  const unsigned int        dofs_per_cell = fe.n_dofs_per_cell();
  std::vector<unsigned int> pressure_dofs;
  for (unsigned int i = 0; i < dofs_per_cell; ++i)
    if (fe.system_to_component_index(i).first == 2)
      pressure_dofs.push_back(i);

  FullMatrix<double> cell_matrix(dofs_per_cell, dofs_per_cell);
  FullMatrix<double> cell_mass_matrix(pressure_dofs.size(),
                                      pressure_dofs.size());
  Vector<double>     cell_rhs(dofs_per_cell);
  std::vector<types::global_dof_index> local_dof_indices(dofs_per_cell);
  std::vector<types::global_dof_index> pressure_dof_indices(
    pressure_dofs.size());

  std::vector<Tensor<2, 2>> grad_phi_u(dofs_per_cell);
  std::vector<double>       div_phi_u(dofs_per_cell);
  std::vector<double>       phi_p(dofs_per_cell);

  // The pressure space has no constraints. This object only distributes the
  // cell mass matrices.
  AffineConstraints<double> pressure_constraints;
  pressure_constraints.close();

  for (const auto &cell : dof_handler.active_cell_iterators())
    if (cell->is_locally_owned())
      {
        fe_values.reinit(cell);
        cell_matrix      = 0.;
        cell_mass_matrix = 0.;
        cell_rhs         = 0.;

        for (unsigned int q = 0; q < quadrature.size(); ++q)
          {
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
              {
                grad_phi_u[i] = fe_values[velocities].gradient(i, q);
                div_phi_u[i]  = fe_values[velocities].divergence(i, q);
                phi_p[i]      = fe_values[pressure].value(i, q);
              }
            for (unsigned int i = 0; i < dofs_per_cell; ++i)
              for (unsigned int j = 0; j < dofs_per_cell; ++j)
                cell_matrix(i, j) +=
                  (scalar_product(grad_phi_u[i], grad_phi_u[j]) -
                   div_phi_u[i] * phi_p[j] - phi_p[i] * div_phi_u[j]) *
                  fe_values.JxW(q);
            for (unsigned int i = 0; i < pressure_dofs.size(); ++i)
              for (unsigned int j = 0; j < pressure_dofs.size(); ++j)
                cell_mass_matrix(i, j) += phi_p[pressure_dofs[i]] *
                                          phi_p[pressure_dofs[j]] *
                                          fe_values.JxW(q);
          }

        cell->get_dof_indices(local_dof_indices);
        constraints.distribute_local_to_global(
          cell_matrix, cell_rhs, local_dof_indices, system_matrix, system_rhs);
        for (unsigned int i = 0; i < pressure_dofs.size(); ++i)
          pressure_dof_indices[i] =
            local_dof_indices[pressure_dofs[i]] - n_velocity_dofs;
        pressure_constraints.distribute_local_to_global(cell_mass_matrix,
                                                        pressure_dof_indices,
                                                        pressure_mass_matrix);
      }

  system_matrix.compress(VectorOperation::add);
  pressure_mass_matrix.compress(VectorOperation::add);
  system_rhs.compress(VectorOperation::add);
}



void
StokesProblem::solve()
{
  // Three smoother sweeps for the velocity Laplacian, one for the pressure mass
  // matrix.
  const InverseMatrix inverse_velocity(system_matrix.block(0, 0), amg_data(3));
  const InverseMatrix inverse_pressure(pressure_mass_matrix, amg_data(1));
  const BlockPreconditioner preconditioner(system_matrix,
                                           inverse_velocity,
                                           inverse_pressure,
                                           system_rhs);

  ReductionControl              control(500, 1e-12, 1e-9);
  SolverFGMRES<BlockVectorType> solver(
    control, SolverFGMRES<BlockVectorType>::AdditionalData(50));
  solution = 0.;
  check_solver_within_range(
    solver.solve(system_matrix, solution, system_rhs, preconditioner),
    control.last_step(),
    1,
    30);

  // Recompute the residual of the solution from the matrix.
  BlockVectorType residual;
  residual.reinit(system_rhs);
  system_matrix.vmult(residual, solution);
  residual.sadd(-1., 1., system_rhs);
  AssertThrow(residual.l2_norm() <= 1e-8 * system_rhs.l2_norm(),
              ExcMessage(
                "The residual of the computed solution is too large."));
}



void
StokesProblem::run()
{
  GridGenerator::hyper_cube(triangulation, -1., 1.);
  triangulation.refine_global(3);

  for (unsigned int cycle = 0; cycle < 3; ++cycle)
    {
      if (cycle > 0)
        triangulation.refine_global(1);

      setup_system();
      deallog << "Cycle " << cycle << ": " << dof_handler.n_dofs() << " DoFs"
              << std::endl;
      assemble_system();
      solve();
    }
}



int
main(int argc, char **argv)
{
  Utilities::MPI::MPI_InitFinalize mpi_initialization(argc, argv, 1);
  mpi_initlog();

  StokesProblem problem;
  problem.run();
}
