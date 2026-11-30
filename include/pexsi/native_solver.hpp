/*
   Copyright (c) 2012-2026 The Regents of the University of California,
   through Lawrence Berkeley National Laboratory.

   This file is part of PEXSI. All rights reserved.
   See LICENSE for details.
*/
/// @file native_solver.hpp
/// @brief Self-contained distributed 2D supernodal LDL^T / LU factorization
///        backend for PEXSI (eliminates SuperLU_DIST and ParMETIS dependencies).
#ifndef _PEXSI_NATIVE_SOLVER_HPP_
#define _PEXSI_NATIVE_SOLVER_HPP_

#include "pexsi/environment.hpp"
#include "pexsi/sparse_matrix.hpp"
#include "pexsi/pselinv.hpp"
#include "pexsi/native_ordering.hpp"

#include <memory>
#include <string>
#include <vector>

namespace PEXSI {

struct NativeSolverOptions {
  std::string ColPerm = "MMD_AT_PLUS_A";
  std::string RowPerm = "NOROWPERM";
  Int Symmetric = 1;
  Int Transpose = 0;
  Int Relax = 8;
  Int MaxSuper = 96;
};

/// @class NativeSolver
/// @brief Performs ordering, symbolic factorization, and 2D block-cyclic
///        supernodal LDL^T / LU numerical factorization directly in PMatrix
///        / PMatrixUnsym storage layout.
template <typename T>
class NativeSolver {
public:
  NativeSolver();
  ~NativeSolver();

  NativeSolver(const NativeSolver&) = delete;
  NativeSolver& operator=(const NativeSolver&) = delete;

  void Setup(const GridType* grid, const NativeSolverOptions& opt);

  /// @brief Computes ordering, supernodes, and symbolic structure from patternA
  ///        (and values if Symmetric == 0 && RowPerm == "LargeDiag"), and fills
  ///        SuperNodeType.
  void SymbolicFactorize(
      const DistSparseMatrix<T>& matA,
      SuperNodeType& super);

  /// @brief Populates PMatrix (or PMatrixUnsym) block skeleton and block index
  ///        metadata from the computed symbolic factorization.
  void PopulatePMatrixStructure(PMatrix<T>& PMloc);

  /// @brief Scatters distributed matrix matA into PMloc and performs 2D
  ///        distributed supernodal LDL^T (Symmetric==1) or LU (Symmetric==0)
  ///        factorization directly in PMloc's L and U blocks.
  void NumericalFactorize(
      const DistSparseMatrix<T>& matA,
      PMatrix<T>& PMloc);

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

} // namespace PEXSI

#endif // _PEXSI_NATIVE_SOLVER_HPP_
