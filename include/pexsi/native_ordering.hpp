/*
   Copyright (c) 2012-2026 The Regents of the University of California,
   through Lawrence Berkeley National Laboratory.

   This file is part of PEXSI. All rights reserved.
   See LICENSE for details.
*/
/// @file native_ordering.hpp
/// @brief Self-contained graph matching, fill-reducing ordering (AMD / Nested
///        Dissection), and supernodal symbolic factorization for PEXSI.
#ifndef _PEXSI_NATIVE_ORDERING_HPP_
#define _PEXSI_NATIVE_ORDERING_HPP_

#include "pexsi/environment.hpp"
#include "pexsi/NumVec.hpp"
#include "pexsi/pselinv.hpp"
#include <vector>
#include <string>

namespace PEXSI {

/// @brief Compact global CSR/CSC adjacency structure (0-based, sorted).
struct SparsePattern {
  Int n = 0;
  std::vector<Int> ptr;  // size n + 1
  std::vector<Int> idx;  // size nnz
};

/// @brief Symbolic supernodal factorization result for a matrix of size n.
struct NativeSymbolicResult {
  Int n = 0;
  Int numSuper = 0;

  // Permutations following PEXSI/SuperLU convention:
  //   perm[old_col] = new_col, permInv[new_col] = old_col
  //   perm_r[old_row] = row_after_Pr, permInv_r[row_after_Pr] = old_row
  // So entry (orow, ocol) maps to (perm[perm_r[orow]], perm[ocol]).
  std::vector<Int> perm;
  std::vector<Int> permInv;
  std::vector<Int> perm_r;
  std::vector<Int> permInv_r;

  std::vector<Int> superPtr;   // size numSuper + 1
  std::vector<Int> superIdx;   // size n
  std::vector<Int> etree;      // column etree (size n), root = n
  std::vector<Int> etreeSup;   // supernode etree (size numSuper), root = numSuper

  // Off-diagonal block structure of symmetrized supernodal factor L (and U):
  // For each supernode k, offDiagBlocks[k] holds sorted list of (blockIdx > k, sorted global 0-based rows in blockIdx).
  struct BlockPattern {
    Int blockIdx = -1;
    std::vector<Int> rows;
  };
  std::vector<std::vector<BlockPattern>> colBlocks;
};

/// @brief Computes maximum-product bipartite row permutation (MC64-like) for
///        unsymmetric matrices. Finds perm_r[old_row] = new_row so that diagonal
///        entries of P_r * A are nonzero and maximized in product magnitude.
void ComputeLargeDiagMatching(
    Int n,
    const std::vector<Int>& colptr,
    const std::vector<Int>& rowind,
    const std::vector<double>& absVals,
    std::vector<Int>& perm_r);

/// @brief Approximate Minimum Degree (AMD) ordering on an undirected simple graph
///        (no self-loops, symmetric adjacency). Returns perm[old] = new.
void ComputeAMDOrdering(
    const SparsePattern& symGraph,
    std::vector<Int>& perm);

/// @brief Multilevel Nested Dissection ordering with AMD on leaf subgraphs.
///        Returns perm[old] = new.
void ComputeNestedDissectionOrdering(
    const SparsePattern& symGraph,
    std::vector<Int>& perm,
    Int leafThreshold = 128);

/// @brief Performs full ordering + etree + postorder + relaxed supernode
///        amalgamation + supernodal symbolic fill computation.
///
/// @param[in]  pat       0-based CSC pattern of P_r * A (or A if perm_r is identity)
/// @param[in]  perm_r    Row permutation perm_r[old_row] = row_after_Pr (size n)
/// @param[in]  colPerm   "NATURAL", "AMD", "MMD_AT_PLUS_A", "METIS_AT_PLUS_A", "PARMETIS"
/// @param[in]  relax     Amalgamation relaxation threshold (default 8)
/// @param[in]  maxSuper  Maximum supernode width (default 96)
/// @param[out] sym       Symbolic result
void RunNativeSymbolicFactorization(
    const SparsePattern& patA,
    const std::vector<Int>& perm_r,
    const std::string& colPerm,
    Int relax,
    Int maxSuper,
    NativeSymbolicResult& sym);

} // namespace PEXSI

#endif // _PEXSI_NATIVE_ORDERING_HPP_
