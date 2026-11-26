/*
   Copyright (c) 2012-2026 The Regents of the University of California,
   through Lawrence Berkeley National Laboratory.

   This file is part of PEXSI. All rights reserved.
   See LICENSE for details.
*/
/// @file native_solver.cpp
/// @brief Self-contained 2D distributed supernodal LDL^T and LU factorization
///        directly in PMatrix / PMatrixUnsym storage.

#include "pexsi/native_solver.hpp"
#include "pexsi/blas.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <utility>

namespace PEXSI {

namespace {

template <typename T>
inline MPI_Datatype MpiScalarType();

template <>
inline MPI_Datatype MpiScalarType<Real>() { return MPI_DOUBLE; }

template <>
inline MPI_Datatype MpiScalarType<Complex>() { return MPI_DOUBLE_COMPLEX; }

inline Real ScalarAbs(Real x) { return std::abs(x); }
inline Real ScalarAbs(const Complex& x) { return std::abs(x); }

inline Real ScalarReal(Real x) { return x; }
inline Real ScalarReal(const Complex& x) { return x.real(); }

template <typename T>
inline T TinyPivotSubstitute(T d, Real tinyVal) {
  Real re = ScalarReal(d);
  return (re >= 0.0) ? T(tinyVal) : T(-tinyVal);
}

// Factor s x s symmetric matrix A in-place as L * D * L^T (unpivoted, no conjugation),
// storing strictly-lower L, diagonal D, and strictly-upper U = D * L^T.
template <typename T>
void FactorDiagBlockSymmetricLDLT(Int s, T* A, Int lda, Real tinyPivotTol) {
  for (Int j = 0; j < s; ++j) {
    T d = A[j + j * lda];
    if (ScalarAbs(d) < tinyPivotTol) {
      d = TinyPivotSubstitute(d, tinyPivotTol);
      A[j + j * lda] = d;
    }
    T invD = ONE<T>() / d;
    for (Int i = j + 1; i < s; ++i) {
      A[i + j * lda] *= invD;
    }
    // Symmetric trailing update: A(i, c) -= A(i, j) * d * A(c, j) for i >= c > j
    for (Int c = j + 1; c < s; ++c) {
      T lcj_d = A[c + j * lda] * d;
      for (Int i = c; i < s; ++i) {
        A[i + c * lda] -= A[i + j * lda] * lcj_d;
      }
    }
  }
  // Fill strictly upper triangle with U = D * L^T so Lcol[0] stores L \ (D * L^T)
  for (Int r = 0; r < s; ++r) {
    T dr = A[r + r * lda];
    for (Int c = r + 1; c < s; ++c) {
      A[r + c * lda] = dr * A[c + r * lda];
    }
  }
}

// Factor s x s general matrix A in-place as L * U (unpivoted),
// storing strictly-lower unit L and upper-triangular U (including diagonal).
template <typename T>
void FactorDiagBlockUnsymLU(Int s, T* A, Int lda, Real tinyPivotTol) {
  for (Int j = 0; j < s; ++j) {
    T ujj = A[j + j * lda];
    if (ScalarAbs(ujj) < tinyPivotTol) {
      ujj = TinyPivotSubstitute(ujj, tinyPivotTol);
      A[j + j * lda] = ujj;
    }
    T invU = ONE<T>() / ujj;
    for (Int i = j + 1; i < s; ++i) {
      A[i + j * lda] *= invU;
    }
    if (j + 1 < s) {
      // Rank-1 update: A(j+1:s-1, j+1:s-1) -= L(j+1:s-1, j) * U(j, j+1:s-1)
      for (Int c = j + 1; c < s; ++c) {
        T ujc = A[j + c * lda];
        for (Int i = j + 1; i < s; ++i) {
          A[i + c * lda] -= A[i + j * lda] * ujc;
        }
      }
    }
  }
}

struct ScatterEntry {
  uint8_t isU = 0;
  Int panelIdx = 0;
  Int blockIdxInPanel = 0;
  Int elemOffset = 0;
};

struct RowBlockRef {
  Int blockIdx = -1;
  Int localLIdx = -1;  // index in PMloc.L(LBj(ksup))
  Int numRow = 0;
  Int offset = 0;      // offset in packed L row-panel buffer
};

struct ColBlockRef {
  Int blockIdx = -1;
  Int localUIdx = -1;  // index in PMloc.U(LBi(ksup)) (for Symmetric==0)
  Int numCol = 0;
  Int offset = 0;      // offset in packed U col-panel buffer
};

struct UpdateTask {
  uint8_t isU = 0;
  Int panelIdx = 0;
  Int blockIdxInPanel = 0;
  Int targetNumRow = 0;
  Int targetNumCol = 0;

  Int lOffset = 0;
  Int lNumRow = 0;
  Int uOffset = 0;
  Int uNumCol = 0;

  bool directGemm = false;
  std::vector<Int> rowMap;
  std::vector<Int> colMap;
};

struct CrossDiagSendItem {
  Int destRank = -1;
  std::vector<std::pair<Int, Int>> blocks;  // (localLIdx, numRow)
  Int totalElems = 0;
};

struct CrossDiagRecvItem {
  Int srcRank = -1;
  std::vector<std::pair<Int, Int>> blocks;  // (uOffset in UPanel, numRow)
  Int totalElems = 0;
};

struct SuperFactorPlan {
  bool hasLocalL = false;
  std::vector<RowBlockRef> rowPanel;
  Int lPanelTotalElems = 0;

  bool hasLocalU = false;
  std::vector<ColBlockRef> colPanel;
  Int uPanelTotalElems = 0;

  std::vector<CrossDiagSendItem> cdSends;
  std::vector<CrossDiagRecvItem> cdRecvs;

  std::vector<UpdateTask> updates;
};

// Locate blockIdx inside sorted vector of LBlock or UBlock
template <typename BlockVec>
Int FindBlockIndex(const BlockVec& vec, Int blockIdx) {
  auto it = std::lower_bound(
      vec.begin(), vec.end(), blockIdx,
      [](const typename BlockVec::value_type& blk, Int idx) {
        return blk.blockIdx < idx;
      });
  if (it == vec.end() || it->blockIdx != blockIdx) return -1;
  return static_cast<Int>(std::distance(vec.begin(), it));
}

} // namespace

template <typename T>
struct NativeSolver<T>::Impl {
  const GridType* grid = nullptr;
  NativeSolverOptions opt;
  NativeSymbolicResult sym;
  bool isSymbolicDone = false;

  // Cached MPI scatter schedule from DistSparseMatrix<T> -> PMloc
  bool scatterBuilt = false;
  Int expectedNnzLocal = -1;
  std::vector<int> sendCounts;
  std::vector<int> sendDispls;
  std::vector<int> recvCounts;
  std::vector<int> recvDispls;
  std::vector<Int> sendSrcIndices;
  std::vector<ScatterEntry> recvTargets;

  // Cached per-supernode 2D factorization plan
  bool factorPlanBuilt = false;
  std::vector<SuperFactorPlan> plans;

  void BroadcastSymbolic();
  void BuildScatterPlan(const DistSparseMatrix<T>& matA, PMatrix<T>& PMloc);
  void BuildFactorPlan(PMatrix<T>& PMloc);
  void FactorizeSymmetricLDLT(PMatrix<T>& PMloc, Real tinyTol);
  void FactorizeUnsymmetricLU(PMatrix<T>& PMloc, Real tinyTol);
};

template <typename T>
NativeSolver<T>::NativeSolver() : impl_(new Impl) {}

template <typename T>
NativeSolver<T>::~NativeSolver() = default;

template <typename T>
void NativeSolver<T>::Setup(const GridType* grid, const NativeSolverOptions& opt) {
  impl_->grid = grid;
  impl_->opt = opt;
  impl_->isSymbolicDone = false;
  impl_->scatterBuilt = false;
  impl_->factorPlanBuilt = false;
}

template <typename T>
void NativeSolver<T>::Impl::BroadcastSymbolic() {
  Int root = 0;
  Int n = sym.n;
  Int numSuper = sym.numSuper;
  MPI_Bcast(&n, 1, MPI_INT, root, grid->comm);
  MPI_Bcast(&numSuper, 1, MPI_INT, root, grid->comm);

  if (grid->mpirank != root) {
    sym.n = n;
    sym.numSuper = numSuper;
    sym.perm.resize(n);
    sym.perm_r.resize(n);
    sym.superPtr.resize(numSuper + 1);
    sym.etree.resize(n);
    sym.etreeSup.resize(numSuper);
    sym.colBlocks.assign(numSuper, {});
  }

  if (n > 0) {
    MPI_Bcast(sym.perm.data(), n, MPI_INT, root, grid->comm);
    MPI_Bcast(sym.perm_r.data(), n, MPI_INT, root, grid->comm);
    MPI_Bcast(sym.superPtr.data(), numSuper + 1, MPI_INT, root, grid->comm);
    MPI_Bcast(sym.etree.data(), n, MPI_INT, root, grid->comm);
    MPI_Bcast(sym.etreeSup.data(), numSuper, MPI_INT, root, grid->comm);
  }

  if (grid->mpirank != root) {
    sym.permInv.resize(n);
    sym.permInv_r.resize(n);
    for (Int i = 0; i < n; ++i) {
      sym.permInv[sym.perm[i]] = i;
      sym.permInv_r[sym.perm_r[i]] = i;
    }
    sym.superIdx.resize(n);
    for (Int k = 0; k < numSuper; ++k) {
      for (Int c = sym.superPtr[k]; c < sym.superPtr[k + 1]; ++c) {
        sym.superIdx[c] = k;
      }
    }
  }

  // Flatten and broadcast colBlocks
  std::vector<Int> blkCnt(numSuper, 0);
  std::vector<Int> blkIdxFlat;
  std::vector<Int> blkRowCntFlat;
  std::vector<Int> rowsFlat;

  if (grid->mpirank == root) {
    for (Int k = 0; k < numSuper; ++k) {
      blkCnt[k] = static_cast<Int>(sym.colBlocks[k].size());
      for (const auto& bp : sym.colBlocks[k]) {
        blkIdxFlat.push_back(bp.blockIdx);
        blkRowCntFlat.push_back(static_cast<Int>(bp.rows.size()));
        rowsFlat.insert(rowsFlat.end(), bp.rows.begin(), bp.rows.end());
      }
    }
  }

  if (numSuper > 0) {
    MPI_Bcast(blkCnt.data(), numSuper, MPI_INT, root, grid->comm);
  }
  Int totalBlks = static_cast<Int>(blkIdxFlat.size());
  Int totalRows = static_cast<Int>(rowsFlat.size());
  MPI_Bcast(&totalBlks, 1, MPI_INT, root, grid->comm);
  MPI_Bcast(&totalRows, 1, MPI_INT, root, grid->comm);

  if (grid->mpirank != root) {
    blkIdxFlat.resize(totalBlks);
    blkRowCntFlat.resize(totalBlks);
    rowsFlat.resize(totalRows);
  }

  if (totalBlks > 0) {
    MPI_Bcast(blkIdxFlat.data(), totalBlks, MPI_INT, root, grid->comm);
    MPI_Bcast(blkRowCntFlat.data(), totalBlks, MPI_INT, root, grid->comm);
  }
  if (totalRows > 0) {
    MPI_Bcast(rowsFlat.data(), totalRows, MPI_INT, root, grid->comm);
  }

  if (grid->mpirank != root) {
    size_t bpos = 0;
    size_t rpos = 0;
    for (Int k = 0; k < numSuper; ++k) {
      sym.colBlocks[k].resize(blkCnt[k]);
      for (Int b = 0; b < blkCnt[k]; ++b) {
        Int bi = blkIdxFlat[bpos];
        Int rc = blkRowCntFlat[bpos];
        ++bpos;
        sym.colBlocks[k][b].blockIdx = bi;
        sym.colBlocks[k][b].rows.assign(rowsFlat.begin() + rpos, rowsFlat.begin() + rpos + rc);
        rpos += rc;
      }
    }
  }
}

template <typename T>
void NativeSolver<T>::SymbolicFactorize(
    const DistSparseMatrix<T>& matA,
    SuperNodeType& super) {
  if (impl_->grid == nullptr) {
    ErrorHandling("NativeSolver::Setup must be called before SymbolicFactorize.");
  }

  const GridType* grid = impl_->grid;
  const Int mpirank = grid->mpirank;
  const Int mpisize = grid->mpisize;
  const Int n = matA.size;

  // Gather local CSC column counts and entries to rank 0
  Int numColLocal = matA.colptrLocal.m() - 1;
  if (numColLocal < 0) numColLocal = 0;

  std::vector<Int> localColCounts(numColLocal);
  for (Int j = 0; j < numColLocal; ++j) {
    localColCounts[j] = matA.colptrLocal[j + 1] - matA.colptrLocal[j];
  }

  std::vector<int> colCountsPerRank(mpisize, 0), colDispls(mpisize, 0);
  int myNumCol = static_cast<int>(numColLocal);
  MPI_Gather(&myNumCol, 1, MPI_INT, colCountsPerRank.data(), 1, MPI_INT, 0, grid->comm);

  if (mpirank == 0) {
    for (Int p = 1; p < mpisize; ++p) {
      colDispls[p] = colDispls[p - 1] + colCountsPerRank[p - 1];
    }
  }

  std::vector<Int> globalColCounts(mpirank == 0 ? n : 0);
  MPI_Gatherv(localColCounts.data(), myNumCol, MPI_INT,
              globalColCounts.data(), colCountsPerRank.data(), colDispls.data(), MPI_INT,
              0, grid->comm);

  std::vector<Int> localRows0(matA.nnzLocal);
  for (Int i = 0; i < matA.nnzLocal; ++i) {
    localRows0[i] = matA.rowindLocal[i] - 1;  // convert 1-based -> 0-based
  }

  bool needAbsVals = (impl_->opt.Symmetric == 0 && impl_->opt.RowPerm == "LargeDiag");
  std::vector<double> localAbsVals;
  if (needAbsVals) {
    localAbsVals.resize(matA.nnzLocal);
    for (Int i = 0; i < matA.nnzLocal; ++i) {
      localAbsVals[i] = ScalarAbs(matA.nzvalLocal[i]);
    }
  }

  std::vector<int> nnzPerRank(mpisize, 0), nnzDispls(mpisize, 0);
  int myNnz = static_cast<int>(matA.nnzLocal);
  MPI_Gather(&myNnz, 1, MPI_INT, nnzPerRank.data(), 1, MPI_INT, 0, grid->comm);

  Int totalNnz = 0;
  if (mpirank == 0) {
    for (Int p = 0; p < mpisize; ++p) {
      nnzDispls[p] = totalNnz;
      totalNnz += nnzPerRank[p];
    }
  }

  std::vector<Int> globalRows(mpirank == 0 ? totalNnz : 0);
  MPI_Gatherv(localRows0.data(), myNnz, MPI_INT,
              globalRows.data(), nnzPerRank.data(), nnzDispls.data(), MPI_INT,
              0, grid->comm);

  std::vector<double> globalAbsVals;
  if (needAbsVals) {
    if (mpirank == 0) globalAbsVals.resize(totalNnz);
    MPI_Gatherv(localAbsVals.data(), myNnz, MPI_DOUBLE,
                globalAbsVals.data(), nnzPerRank.data(), nnzDispls.data(), MPI_DOUBLE,
                0, grid->comm);
  }

  if (mpirank == 0) {
    SparsePattern patA;
    patA.n = n;
    patA.ptr.assign(n + 1, 0);
    for (Int j = 0; j < n; ++j) {
      patA.ptr[j + 1] = patA.ptr[j] + globalColCounts[j];
    }

    if (impl_->opt.Symmetric == 0 && impl_->opt.Transpose == 1) {
      // Transpose (r, c) -> (c, r) so A^T is factored
      SparsePattern patT;
      patT.n = n;
      patT.ptr.assign(n + 1, 0);
      std::vector<Int> rowCounts(n, 0);
      for (Int p = 0; p < totalNnz; ++p) rowCounts[globalRows[p]]++;
      for (Int i = 0; i < n; ++i) patT.ptr[i + 1] = patT.ptr[i] + rowCounts[i];
      patT.idx.resize(totalNnz);
      std::vector<double> valsT(needAbsVals ? totalNnz : 0);
      std::vector<Int> cur = patT.ptr;
      for (Int j = 0; j < n; ++j) {
        for (Int p = patA.ptr[j]; p < patA.ptr[j + 1]; ++p) {
          Int r = globalRows[p];
          Int dst = cur[r]++;
          patT.idx[dst] = j;
          if (needAbsVals) valsT[dst] = globalAbsVals[p];
        }
      }
      patA = std::move(patT);
      if (needAbsVals) globalAbsVals = std::move(valsT);
    } else {
      patA.idx = std::move(globalRows);
    }

    std::vector<Int> perm_r(n);
    if (needAbsVals) {
      ComputeLargeDiagMatching(n, patA.ptr, patA.idx, globalAbsVals, perm_r);
    } else {
      std::iota(perm_r.begin(), perm_r.end(), 0);
    }

    RunNativeSymbolicFactorization(
        patA, perm_r, impl_->opt.ColPerm,
        impl_->opt.Relax, impl_->opt.MaxSuper, impl_->sym);
  }

  impl_->BroadcastSymbolic();
  impl_->isSymbolicDone = true;
  impl_->scatterBuilt = false;
  impl_->factorPlanBuilt = false;

  // Populate PEXSI::SuperNodeType
  const auto& sym = impl_->sym;
  super.perm.Resize(n);
  super.permInv.Resize(n);
  super.perm_r.Resize(n);
  super.permInv_r.Resize(n);
  super.superPtr.Resize(sym.numSuper + 1);
  super.superIdx.Resize(n);
  super.etree.Resize(n);

  if (n > 0) {
    std::copy(sym.perm.begin(), sym.perm.end(), super.perm.Data());
    std::copy(sym.permInv.begin(), sym.permInv.end(), super.permInv.Data());
    std::copy(sym.perm_r.begin(), sym.perm_r.end(), super.perm_r.Data());
    std::copy(sym.permInv_r.begin(), sym.permInv_r.end(), super.permInv_r.Data());
    std::copy(sym.superPtr.begin(), sym.superPtr.end(), super.superPtr.Data());
    std::copy(sym.superIdx.begin(), sym.superIdx.end(), super.superIdx.Data());
    std::copy(sym.etree.begin(), sym.etree.end(), super.etree.Data());
  } else {
    super.superPtr[0] = 0;
  }
}

template <typename T>
void NativeSolver<T>::PopulatePMatrixStructure(PMatrix<T>& PMloc) {
  if (!impl_->isSymbolicDone) {
    ErrorHandling("SymbolicFactorize must be called before PopulatePMatrixStructure.");
  }
  const GridType* grid = PMloc.Grid();
  const auto& sym = impl_->sym;
  const Int numSuper = sym.numSuper;

  PMloc.ColBlockIdx().clear();
  PMloc.RowBlockIdx().clear();
  PMloc.ColBlockIdx().resize(PMloc.NumLocalBlockCol());
  PMloc.RowBlockIdx().resize(PMloc.NumLocalBlockRow());

  const Int myRow = MYROW(grid);
  const Int myCol = MYCOL(grid);

  // Populate L blocks owned by this processor (PROW(bi) == myRow, PCOL(bnum) == myCol)
  for (Int jb = 0; jb < PMloc.NumLocalBlockCol(); ++jb) {
    Int bnum = GBj(jb, grid);
    if (bnum >= numSuper) continue;

    Int superSize = sym.superPtr[bnum + 1] - sym.superPtr[bnum];
    const auto& offBlks = sym.colBlocks[bnum];
    std::vector<LBlock<T>>& Lcol = PMloc.L(jb);

    bool ownsDiag = (PROW(bnum, grid) == myRow);
    Int offCount = 0;
    for (const auto& bp : offBlks) {
      if (PROW(bp.blockIdx, grid) == myRow) ++offCount;
    }
    Lcol.resize((ownsDiag ? 1 : 0) + offCount);

    Int writeIdx = 0;
    if (ownsDiag) {
      LBlock<T>& LB = Lcol[writeIdx++];
      LB.blockIdx = bnum;
      LB.numRow = superSize;
      LB.numCol = superSize;
      LB.rows.Resize(superSize);
      for (Int r = 0; r < superSize; ++r) {
        LB.rows[r] = sym.superPtr[bnum] + r;
      }
      LB.nzval.Resize(superSize, superSize);
      SetValue(LB.nzval, ZERO<T>());

      PMloc.ColBlockIdx(jb).push_back(bnum);
      PMloc.RowBlockIdx(LBi(bnum, grid)).push_back(bnum);
    }

    // Off-diagonal blocks belonging to myRow
    for (const auto& bp : offBlks) {
      if (PROW(bp.blockIdx, grid) != myRow) continue;
      LBlock<T>& LB = Lcol[writeIdx++];
      LB.blockIdx = bp.blockIdx;
      LB.numRow = static_cast<Int>(bp.rows.size());
      LB.numCol = superSize;
      LB.rows.Resize(LB.numRow);
      std::copy(bp.rows.begin(), bp.rows.end(), LB.rows.Data());
      LB.nzval.Resize(LB.numRow, LB.numCol);
      SetValue(LB.nzval, ZERO<T>());

      PMloc.ColBlockIdx(jb).push_back(LB.blockIdx);
      PMloc.RowBlockIdx(LBi(LB.blockIdx, grid)).push_back(bnum);
    }
  }

  // Populate U blocks owned by this processor (PROW(bnum) == myRow, PCOL(bj) == myCol)
  bool allocateU = (PMloc.Options() == nullptr) || (PMloc.Options()->symmetricStorage != 1);
  if (allocateU) {
    for (Int ib = 0; ib < PMloc.NumLocalBlockRow(); ++ib) {
      Int bnum = GBi(ib, grid);
      if (bnum >= numSuper) continue;

      Int superSize = sym.superPtr[bnum + 1] - sym.superPtr[bnum];
      const auto& offBlks = sym.colBlocks[bnum];
      std::vector<UBlock<T>>& Urow = PMloc.U(ib);

      Int uCount = 0;
      for (const auto& bp : offBlks) {
        if (PCOL(bp.blockIdx, grid) == myCol) ++uCount;
      }
      Urow.resize(uCount);

      Int writeIdx = 0;
      for (const auto& bp : offBlks) {
        if (PCOL(bp.blockIdx, grid) != myCol) continue;
        UBlock<T>& UB = Urow[writeIdx++];
        UB.blockIdx = bp.blockIdx;
        UB.numRow = superSize;
        UB.numCol = static_cast<Int>(bp.rows.size());
        UB.cols.Resize(UB.numCol);
        std::copy(bp.rows.begin(), bp.rows.end(), UB.cols.Data());
        UB.nzval.Resize(UB.numRow, UB.numCol);
        SetValue(UB.nzval, ZERO<T>());

        PMloc.RowBlockIdx(ib).push_back(UB.blockIdx);
        PMloc.ColBlockIdx(LBj(UB.blockIdx, grid)).push_back(bnum);
      }
    }
  }

  for (Int ib = 0; ib < PMloc.NumLocalBlockRow(); ++ib) {
    auto& ridx = PMloc.RowBlockIdx(ib);
    std::sort(ridx.begin(), ridx.end());
  }
  for (Int jb = 0; jb < PMloc.NumLocalBlockCol(); ++jb) {
    auto& cidx = PMloc.ColBlockIdx(jb);
    std::sort(cidx.begin(), cidx.end());
  }
}

template <typename T>
void NativeSolver<T>::Impl::BuildScatterPlan(
    const DistSparseMatrix<T>& matA,
    PMatrix<T>& PMloc) {
  const Int mpirank = grid->mpirank;
  const Int mpisize = grid->mpisize;
  const Int nprow = grid->numProcRow;
  const Int npcol = grid->numProcCol;

  const Int n = matA.size;
  const Int numColFirst = n / mpisize;
  const Int firstCol = mpirank * numColFirst;
  const Int numColLocal = matA.colptrLocal.m() - 1;

  bool doTranspose = (opt.Symmetric == 0 && opt.Transpose == 1);

  sendCounts.assign(mpisize, 0);
  std::vector<Int> tempRow, tempCol, tempSrc, tempDest;
  tempRow.reserve(matA.nnzLocal);
  tempCol.reserve(matA.nnzLocal);
  tempSrc.reserve(matA.nnzLocal);
  tempDest.reserve(matA.nnzLocal);

  for (Int j = 0; j < numColLocal; ++j) {
    Int ocol = firstCol + j;
    for (Int p = matA.colptrLocal[j] - 1; p < matA.colptrLocal[j + 1] - 1; ++p) {
      Int orow = matA.rowindLocal[p] - 1;
      Int rOrig = doTranspose ? ocol : orow;
      Int cOrig = doTranspose ? orow : ocol;
      Int row = sym.perm[sym.perm_r[rOrig]];
      Int col = sym.perm[cOrig];
      Int bi = sym.superIdx[row];
      Int bj = sym.superIdx[col];

      // For symmetric LDL^T, only lower block triangle (bi >= bj) is needed
      if (opt.Symmetric == 1 && bi < bj) continue;

      Int dest = PNUM(bi % nprow, bj % npcol, grid);
      sendCounts[dest]++;
      tempRow.push_back(row);
      tempCol.push_back(col);
      tempSrc.push_back(p);
      tempDest.push_back(dest);
    }
  }

  sendDispls.assign(mpisize, 0);
  for (Int p = 1; p < mpisize; ++p) {
    sendDispls[p] = sendDispls[p - 1] + sendCounts[p - 1];
  }
  Int totalSend = sendDispls.back() + sendCounts.back();

  std::vector<Int> sendRows(totalSend), sendCols(totalSend);
  sendSrcIndices.resize(totalSend);
  std::vector<Int> writePos = sendDispls;
  for (size_t k = 0; k < tempDest.size(); ++k) {
    Int pos = writePos[tempDest[k]]++;
    sendRows[pos] = tempRow[k];
    sendCols[pos] = tempCol[k];
    sendSrcIndices[pos] = tempSrc[k];
  }

  recvCounts.assign(mpisize, 0);
  MPI_Alltoall(sendCounts.data(), 1, MPI_INT, recvCounts.data(), 1, MPI_INT, grid->comm);

  recvDispls.assign(mpisize, 0);
  for (Int p = 1; p < mpisize; ++p) {
    recvDispls[p] = recvDispls[p - 1] + recvCounts[p - 1];
  }
  Int totalRecv = recvDispls.back() + recvCounts.back();

  std::vector<Int> recvRows(totalRecv), recvCols(totalRecv);
  MPI_Alltoallv(sendRows.data(), sendCounts.data(), sendDispls.data(), MPI_INT,
                recvRows.data(), recvCounts.data(), recvDispls.data(), MPI_INT, grid->comm);
  MPI_Alltoallv(sendCols.data(), sendCounts.data(), sendDispls.data(), MPI_INT,
                recvCols.data(), recvCounts.data(), recvDispls.data(), MPI_INT, grid->comm);

  recvTargets.resize(totalRecv);
  for (Int k = 0; k < totalRecv; ++k) {
    Int row = recvRows[k];
    Int col = recvCols[k];
    Int bi = sym.superIdx[row];
    Int bj = sym.superIdx[col];

    ScatterEntry se;
    if (bi >= bj) {
      se.isU = 0;
      Int jb = LBj(bj, grid);
      const auto& Lcol = PMloc.L(jb);
      Int blkIdxInPanel = (bi == bj) ? 0 : FindBlockIndex(Lcol, bi);
      if (blkIdxInPanel < 0) {
        ErrorHandling("ScatterPlan: LBlock not found for nonzero entry.");
      }
      const auto& LB = Lcol[blkIdxInPanel];
      Int rOff = (bi == bj)
                 ? (row - sym.superPtr[bi])
                 : static_cast<Int>(std::lower_bound(LB.rows.Data(), LB.rows.Data() + LB.numRow, row) - LB.rows.Data());
      Int cOff = col - sym.superPtr[bj];
      se.panelIdx = jb;
      se.blockIdxInPanel = blkIdxInPanel;
      se.elemOffset = rOff + cOff * LB.numRow;
    } else {
      se.isU = 1;
      Int ib = LBi(bi, grid);
      const auto& Urow = PMloc.U(ib);
      Int blkIdxInPanel = FindBlockIndex(Urow, bj);
      if (blkIdxInPanel < 0) {
        ErrorHandling("ScatterPlan: UBlock not found for nonzero entry.");
      }
      const auto& UB = Urow[blkIdxInPanel];
      Int rOff = row - sym.superPtr[bi];
      Int cOff = static_cast<Int>(std::lower_bound(UB.cols.Data(), UB.cols.Data() + UB.numCol, col) - UB.cols.Data());
      se.panelIdx = ib;
      se.blockIdxInPanel = blkIdxInPanel;
      se.elemOffset = rOff + cOff * UB.numRow;
    }
    recvTargets[k] = se;
  }

  expectedNnzLocal = matA.nnzLocal;
  scatterBuilt = true;
}

template <typename T>
void NativeSolver<T>::Impl::BuildFactorPlan(PMatrix<T>& PMloc) {
  const Int numSuper = sym.numSuper;
  const Int nprow = grid->numProcRow;
  const Int npcol = grid->numProcCol;
  const Int myRow = MYROW(grid);
  const Int myCol = MYCOL(grid);

  plans.clear();
  plans.resize(numSuper);

  for (Int k = 0; k < numSuper; ++k) {
    SuperFactorPlan& fp = plans[k];
    const Int pRowK = PROW(k, grid);
    const Int pColK = PCOL(k, grid);
    const Int sK = sym.superPtr[k + 1] - sym.superPtr[k];
    const auto& offBlks = sym.colBlocks[k];

    // Row panel: all blocks (i, k) with PROW(i) == myRow
    Int lOffset = 0;
    for (const auto& bp : offBlks) {
      if (PROW(bp.blockIdx, grid) == myRow) {
        RowBlockRef ref;
        ref.blockIdx = bp.blockIdx;
        ref.numRow = static_cast<Int>(bp.rows.size());
        ref.offset = lOffset;
        if (myCol == pColK) {
          ref.localLIdx = FindBlockIndex(PMloc.L(LBj(k, grid)), bp.blockIdx);
        }
        lOffset += ref.numRow * sK;
        fp.rowPanel.push_back(ref);
      }
    }
    fp.lPanelTotalElems = lOffset;
    fp.hasLocalL = !fp.rowPanel.empty();

    // Col panel: all blocks (k, j) with PCOL(j) == myCol
    Int uOffset = 0;
    for (const auto& bp : offBlks) {
      if (PCOL(bp.blockIdx, grid) == myCol) {
        ColBlockRef ref;
        ref.blockIdx = bp.blockIdx;
        ref.numCol = static_cast<Int>(bp.rows.size());
        ref.offset = uOffset;
        if (myRow == pRowK && opt.Symmetric == 0) {
          ref.localUIdx = FindBlockIndex(PMloc.U(LBi(k, grid)), bp.blockIdx);
        }
        uOffset += sK * ref.numCol;
        fp.colPanel.push_back(ref);
      }
    }
    fp.uPanelTotalElems = uOffset;
    fp.hasLocalU = !fp.colPanel.empty();

    // Cross-diagonal communication plan for Symmetric == 1:
    // (myRow, pColK) sends U(k, j)^T-like blocks to (pRowK, PCOL(j))
    if (opt.Symmetric == 1) {
      if (myCol == pColK) {
        std::vector<CrossDiagSendItem> tmpSend(npcol);
        for (Int tc = 0; tc < npcol; ++tc) {
          tmpSend[tc].destRank = PNUM(pRowK, tc, grid);
        }
        for (const auto& rref : fp.rowPanel) {
          Int tc = PCOL(rref.blockIdx, grid);
          tmpSend[tc].blocks.push_back({rref.localLIdx, rref.numRow});
          tmpSend[tc].totalElems += sK * rref.numRow;
        }
        for (Int tc = 0; tc < npcol; ++tc) {
          if (tmpSend[tc].totalElems > 0) {
            fp.cdSends.push_back(std::move(tmpSend[tc]));
          }
        }
      }
      if (myRow == pRowK) {
        std::vector<CrossDiagRecvItem> tmpRecv(nprow);
        for (Int sr = 0; sr < nprow; ++sr) {
          tmpRecv[sr].srcRank = PNUM(sr, pColK, grid);
        }
        for (const auto& cref : fp.colPanel) {
          Int sr = PROW(cref.blockIdx, grid);
          tmpRecv[sr].blocks.push_back({cref.offset, cref.numCol});
          tmpRecv[sr].totalElems += sK * cref.numCol;
        }
        for (Int sr = 0; sr < nprow; ++sr) {
          if (tmpRecv[sr].totalElems > 0) {
            fp.cdRecvs.push_back(std::move(tmpRecv[sr]));
          }
        }
      }
    }

    // Precompute local Schur complement update tasks on (myRow, myCol)
    // Map blockIdx -> offset in sym.colBlocks[k] for fast access to rows/cols vectors
    std::vector<const std::vector<Int>*> rowPtrs(fp.rowPanel.size());
    for (size_t ri = 0; ri < fp.rowPanel.size(); ++ri) {
      Int bi = fp.rowPanel[ri].blockIdx;
      auto it = std::lower_bound(
          offBlks.begin(), offBlks.end(), bi,
          [](const NativeSymbolicResult::BlockPattern& bp, Int idx) { return bp.blockIdx < idx; });
      rowPtrs[ri] = &it->rows;
    }
    std::vector<const std::vector<Int>*> colPtrs(fp.colPanel.size());
    for (size_t cj = 0; cj < fp.colPanel.size(); ++cj) {
      Int bj = fp.colPanel[cj].blockIdx;
      auto it = std::lower_bound(
          offBlks.begin(), offBlks.end(), bj,
          [](const NativeSymbolicResult::BlockPattern& bp, Int idx) { return bp.blockIdx < idx; });
      colPtrs[cj] = &it->rows;
    }

    for (size_t ri = 0; ri < fp.rowPanel.size(); ++ri) {
      const auto& rref = fp.rowPanel[ri];
      const Int bi = rref.blockIdx;
      const auto& rowsI = *rowPtrs[ri];

      for (size_t cj = 0; cj < fp.colPanel.size(); ++cj) {
        const auto& cref = fp.colPanel[cj];
        const Int bj = cref.blockIdx;
        if (opt.Symmetric == 1 && bi < bj) continue;

        const auto& colsJ = *colPtrs[cj];

        UpdateTask ut;
        ut.lOffset = rref.offset;
        ut.lNumRow = rref.numRow;
        ut.uOffset = cref.offset;
        ut.uNumCol = cref.numCol;

        if (bi >= bj) {
          ut.isU = 0;
          Int jb = LBj(bj, grid);
          const auto& Lcol = PMloc.L(jb);
          Int bpos = (bi == bj) ? 0 : FindBlockIndex(Lcol, bi);
          if (bpos < 0) {
            ErrorHandling("BuildFactorPlan: target LBlock missing.");
          }
          const auto& targetLB = Lcol[bpos];
          ut.panelIdx = jb;
          ut.blockIdxInPanel = bpos;
          ut.targetNumRow = targetLB.numRow;
          ut.targetNumCol = targetLB.numCol;

          if (rref.numRow == targetLB.numRow && cref.numCol == targetLB.numCol) {
            ut.directGemm = true;
          } else {
            ut.directGemm = false;
            ut.rowMap.resize(rref.numRow);
            if (bi == bj) {
              Int fc = sym.superPtr[bi];
              for (Int r = 0; r < rref.numRow; ++r) ut.rowMap[r] = rowsI[r] - fc;
            } else {
              Int pos = 0;
              for (Int r = 0; r < rref.numRow; ++r) {
                while (targetLB.rows[pos] != rowsI[r]) ++pos;
                ut.rowMap[r] = pos;
              }
            }
            ut.colMap.resize(cref.numCol);
            Int fcJ = sym.superPtr[bj];
            for (Int c = 0; c < cref.numCol; ++c) ut.colMap[c] = colsJ[c] - fcJ;
          }
        } else {
          ut.isU = 1;
          Int ib = LBi(bi, grid);
          const auto& Urow = PMloc.U(ib);
          Int bpos = FindBlockIndex(Urow, bj);
          if (bpos < 0) {
            ErrorHandling("BuildFactorPlan: target UBlock missing.");
          }
          const auto& targetUB = Urow[bpos];
          ut.panelIdx = ib;
          ut.blockIdxInPanel = bpos;
          ut.targetNumRow = targetUB.numRow;
          ut.targetNumCol = targetUB.numCol;

          if (rref.numRow == targetUB.numRow && cref.numCol == targetUB.numCol) {
            ut.directGemm = true;
          } else {
            ut.directGemm = false;
            ut.rowMap.resize(rref.numRow);
            Int fcI = sym.superPtr[bi];
            for (Int r = 0; r < rref.numRow; ++r) ut.rowMap[r] = rowsI[r] - fcI;

            ut.colMap.resize(cref.numCol);
            Int pos = 0;
            for (Int c = 0; c < cref.numCol; ++c) {
              while (targetUB.cols[pos] != colsJ[c]) ++pos;
              ut.colMap[c] = pos;
            }
          }
        }

        fp.updates.push_back(std::move(ut));
      }
    }
  }

  factorPlanBuilt = true;
}

template <typename T>
void NativeSolver<T>::Impl::FactorizeSymmetricLDLT(PMatrix<T>& PMloc, Real tinyTol) {
  const Int numSuper = sym.numSuper;
  const Int myRow = MYROW(grid);
  const Int myCol = MYCOL(grid);
  const MPI_Datatype mpiT = MpiScalarType<T>();

  std::vector<T> diagBuf;
  std::vector<T> lPanelBuf;
  std::vector<T> uPanelBuf;
  std::vector<T> gemmBuf;
  std::vector<std::vector<T>> sendBufs;
  std::vector<std::vector<T>> recvBufs;

  for (Int k = 0; k < numSuper; ++k) {
    const SuperFactorPlan& fp = plans[k];
    const Int pRowK = PROW(k, grid);
    const Int pColK = PCOL(k, grid);
    const Int sK = sym.superPtr[k + 1] - sym.superPtr[k];

    // 1. Factor diagonal block (pRowK, pColK) and broadcast along pColK's colComm
    if (myCol == pColK) {
      diagBuf.resize(sK * sK);
      if (myRow == pRowK) {
        LBlock<T>& diagLB = PMloc.L(LBj(k, grid))[0];
        FactorDiagBlockSymmetricLDLT(sK, diagLB.nzval.Data(), sK, tinyTol);
        std::copy(diagLB.nzval.Data(), diagLB.nzval.Data() + sK * sK, diagBuf.data());
      }
      if (grid->numProcRow > 1) {
        MPI_Bcast(diagBuf.data(), sK * sK, mpiT, pRowK, grid->colComm);
      }

      // 2. Column panel solve: L(i, k) <- A(i, k) * U(k, k)^{-1}
      if (fp.hasLocalL) {
        auto& Lcol = PMloc.L(LBj(k, grid));
        lPanelBuf.resize(fp.lPanelTotalElems);
        for (const auto& rref : fp.rowPanel) {
          LBlock<T>& LB = Lcol[rref.localLIdx];
          blas::Trsm('R', 'U', 'N', 'N', LB.numRow, sK, ONE<T>(),
                     diagBuf.data(), sK, LB.nzval.Data(), LB.numRow);
          std::copy(LB.nzval.Data(), LB.nzval.Data() + LB.numRow * sK,
                    lPanelBuf.data() + rref.offset);
        }
      }
    }

    // 3. Broadcast L(:, k) across rowComm if myRow has blocks in L(:, k)
    if (fp.hasLocalL && grid->numProcCol > 1) {
      if (myCol != pColK) {
        lPanelBuf.resize(fp.lPanelTotalElems);
      }
      MPI_Bcast(lPanelBuf.data(), fp.lPanelTotalElems, mpiT, pColK, grid->rowComm);
    }

    // 4. Cross-diagonal exchange to gather U(k, j) = D_kk * L(j, k)^T onto row pRowK
    if (myRow == pRowK && fp.hasLocalU) {
      uPanelBuf.resize(fp.uPanelTotalElems);
    }

    std::vector<MPI_Request> reqs;
    if (myCol == pColK && !fp.cdSends.empty()) {
      auto& Lcol = PMloc.L(LBj(k, grid));
      sendBufs.resize(fp.cdSends.size());
      for (size_t idx = 0; idx < fp.cdSends.size(); ++idx) {
        const auto& item = fp.cdSends[idx];
        auto& sb = sendBufs[idx];
        sb.resize(item.totalElems);
        Int pos = 0;
        for (const auto& blk : item.blocks) {
          const LBlock<T>& LB = Lcol[blk.first];
          const T* src = LB.nzval.Data();
          const Int nr = blk.second;
          // Transpose and left-scale by diag(diagBuf): U(r, c) = D(r) * L(c, r)
          for (Int c = 0; c < nr; ++c) {
            for (Int r = 0; r < sK; ++r) {
              sb[pos + r + c * sK] = diagBuf[r + r * sK] * src[c + r * nr];
            }
          }
          pos += sK * nr;
        }
        if (item.destRank == grid->mpirank) {
          // Local copy directly into uPanelBuf at matching cdRecv item
          for (const auto& ritem : fp.cdRecvs) {
            if (ritem.srcRank == grid->mpirank) {
              Int rpos = 0;
              for (const auto& rblk : ritem.blocks) {
                Int sz = sK * rblk.second;
                std::copy(sb.data() + rpos, sb.data() + rpos + sz, uPanelBuf.data() + rblk.first);
                rpos += sz;
              }
              break;
            }
          }
        } else {
          MPI_Request req;
          MPI_Isend(sb.data(), item.totalElems, mpiT, item.destRank, 7000 + (k % 1024),
                    grid->comm, &req);
          reqs.push_back(req);
        }
      }
    }

    if (myRow == pRowK && !fp.cdRecvs.empty()) {
      recvBufs.resize(fp.cdRecvs.size());
      std::vector<size_t> recvPostedIdx;
      for (size_t idx = 0; idx < fp.cdRecvs.size(); ++idx) {
        const auto& item = fp.cdRecvs[idx];
        if (item.srcRank != grid->mpirank) {
          recvBufs[idx].resize(item.totalElems);
          MPI_Request req;
          MPI_Irecv(recvBufs[idx].data(), item.totalElems, mpiT, item.srcRank, 7000 + (k % 1024),
                    grid->comm, &req);
          reqs.push_back(req);
          recvPostedIdx.push_back(idx);
        }
      }
      if (!reqs.empty()) {
        MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
        reqs.clear();
      }
      for (size_t idx : recvPostedIdx) {
        const auto& item = fp.cdRecvs[idx];
        const auto& rb = recvBufs[idx];
        Int rpos = 0;
        for (const auto& blk : item.blocks) {
          Int sz = sK * blk.second;
          std::copy(rb.data() + rpos, rb.data() + rpos + sz, uPanelBuf.data() + blk.first);
          rpos += sz;
        }
      }
    } else if (!reqs.empty()) {
      MPI_Waitall(static_cast<int>(reqs.size()), reqs.data(), MPI_STATUSES_IGNORE);
      reqs.clear();
    }

    // 5. Broadcast U(k, :) down colComm if myCol has blocks in U(k, :)
    if (fp.hasLocalU && grid->numProcRow > 1) {
      if (myRow != pRowK) {
        uPanelBuf.resize(fp.uPanelTotalElems);
      }
      MPI_Bcast(uPanelBuf.data(), fp.uPanelTotalElems, mpiT, pRowK, grid->colComm);
    }

    // 6. Schur complement updates: A(i, j) -= L(i, k) * U(k, j)
    for (const auto& ut : fp.updates) {
      const T* lPtr = lPanelBuf.data() + ut.lOffset;
      const T* uPtr = uPanelBuf.data() + ut.uOffset;
      T* tgtPtr = PMloc.L(ut.panelIdx)[ut.blockIdxInPanel].nzval.Data();

      if (ut.directGemm) {
        blas::Gemm('N', 'N', ut.lNumRow, ut.uNumCol, sK, -ONE<T>(),
                   lPtr, ut.lNumRow, uPtr, sK, ONE<T>(), tgtPtr, ut.targetNumRow);
      } else {
        gemmBuf.resize(ut.lNumRow * ut.uNumCol);
        blas::Gemm('N', 'N', ut.lNumRow, ut.uNumCol, sK, ONE<T>(),
                   lPtr, ut.lNumRow, uPtr, sK, ZERO<T>(), gemmBuf.data(), ut.lNumRow);
        for (Int c = 0; c < ut.uNumCol; ++c) {
          Int tcOff = ut.colMap[c] * ut.targetNumRow;
          Int scOff = c * ut.lNumRow;
          for (Int r = 0; r < ut.lNumRow; ++r) {
            tgtPtr[ut.rowMap[r] + tcOff] -= gemmBuf[r + scOff];
          }
        }
      }
    }
  }
}

template <typename T>
void NativeSolver<T>::Impl::FactorizeUnsymmetricLU(PMatrix<T>& PMloc, Real tinyTol) {
  const Int numSuper = sym.numSuper;
  const Int myRow = MYROW(grid);
  const Int myCol = MYCOL(grid);
  const MPI_Datatype mpiT = MpiScalarType<T>();

  std::vector<T> diagBuf;
  std::vector<T> lPanelBuf;
  std::vector<T> uPanelBuf;
  std::vector<T> gemmBuf;

  for (Int k = 0; k < numSuper; ++k) {
    const SuperFactorPlan& fp = plans[k];
    const Int pRowK = PROW(k, grid);
    const Int pColK = PCOL(k, grid);
    const Int sK = sym.superPtr[k + 1] - sym.superPtr[k];

    diagBuf.resize(sK * sK);
    if (myRow == pRowK && myCol == pColK) {
      LBlock<T>& diagLB = PMloc.L(LBj(k, grid))[0];
      FactorDiagBlockUnsymLU(sK, diagLB.nzval.Data(), sK, tinyTol);
      std::copy(diagLB.nzval.Data(), diagLB.nzval.Data() + sK * sK, diagBuf.data());
    }

    // Broadcast diagBuf down pColK's colComm and across pRowK's rowComm
    if (myCol == pColK && grid->numProcRow > 1) {
      MPI_Bcast(diagBuf.data(), sK * sK, mpiT, pRowK, grid->colComm);
    }
    if (myRow == pRowK && grid->numProcCol > 1) {
      MPI_Bcast(diagBuf.data(), sK * sK, mpiT, pColK, grid->rowComm);
    }

    // Column panel solve: L(i, k) <- A(i, k) * U(k, k)^{-1}
    if (myCol == pColK && fp.hasLocalL) {
      auto& Lcol = PMloc.L(LBj(k, grid));
      lPanelBuf.resize(fp.lPanelTotalElems);
      for (const auto& rref : fp.rowPanel) {
        LBlock<T>& LB = Lcol[rref.localLIdx];
        blas::Trsm('R', 'U', 'N', 'N', LB.numRow, sK, ONE<T>(),
                   diagBuf.data(), sK, LB.nzval.Data(), LB.numRow);
        std::copy(LB.nzval.Data(), LB.nzval.Data() + LB.numRow * sK,
                  lPanelBuf.data() + rref.offset);
      }
    }

    // Row panel solve: U(k, j) <- L(k, k)^{-1} * A(k, j)
    if (myRow == pRowK && fp.hasLocalU) {
      auto& Urow = PMloc.U(LBi(k, grid));
      uPanelBuf.resize(fp.uPanelTotalElems);
      for (const auto& cref : fp.colPanel) {
        UBlock<T>& UB = Urow[cref.localUIdx];
        blas::Trsm('L', 'L', 'N', 'U', sK, UB.numCol, ONE<T>(),
                   diagBuf.data(), sK, UB.nzval.Data(), sK);
        std::copy(UB.nzval.Data(), UB.nzval.Data() + sK * UB.numCol,
                  uPanelBuf.data() + cref.offset);
      }
    }

    // Broadcast L(:, k) across rowComm and U(k, :) down colComm
    if (fp.hasLocalL && grid->numProcCol > 1) {
      if (myCol != pColK) lPanelBuf.resize(fp.lPanelTotalElems);
      MPI_Bcast(lPanelBuf.data(), fp.lPanelTotalElems, mpiT, pColK, grid->rowComm);
    }
    if (fp.hasLocalU && grid->numProcRow > 1) {
      if (myRow != pRowK) uPanelBuf.resize(fp.uPanelTotalElems);
      MPI_Bcast(uPanelBuf.data(), fp.uPanelTotalElems, mpiT, pRowK, grid->colComm);
    }

    // Schur complement updates
    for (const auto& ut : fp.updates) {
      const T* lPtr = lPanelBuf.data() + ut.lOffset;
      const T* uPtr = uPanelBuf.data() + ut.uOffset;
      T* tgtPtr = (ut.isU == 0)
                  ? PMloc.L(ut.panelIdx)[ut.blockIdxInPanel].nzval.Data()
                  : PMloc.U(ut.panelIdx)[ut.blockIdxInPanel].nzval.Data();

      if (ut.directGemm) {
        blas::Gemm('N', 'N', ut.lNumRow, ut.uNumCol, sK, -ONE<T>(),
                   lPtr, ut.lNumRow, uPtr, sK, ONE<T>(), tgtPtr, ut.targetNumRow);
      } else {
        gemmBuf.resize(ut.lNumRow * ut.uNumCol);
        blas::Gemm('N', 'N', ut.lNumRow, ut.uNumCol, sK, ONE<T>(),
                   lPtr, ut.lNumRow, uPtr, sK, ZERO<T>(), gemmBuf.data(), ut.lNumRow);
        for (Int c = 0; c < ut.uNumCol; ++c) {
          Int tcOff = ut.colMap[c] * ut.targetNumRow;
          Int scOff = c * ut.lNumRow;
          for (Int r = 0; r < ut.lNumRow; ++r) {
            tgtPtr[ut.rowMap[r] + tcOff] -= gemmBuf[r + scOff];
          }
        }
      }
    }
  }
}

template <typename T>
void NativeSolver<T>::NumericalFactorize(
    const DistSparseMatrix<T>& matA,
    PMatrix<T>& PMloc) {
  if (!impl_->isSymbolicDone) {
    ErrorHandling("SymbolicFactorize must be called before NumericalFactorize.");
  }

  if (!impl_->scatterBuilt || impl_->expectedNnzLocal != matA.nnzLocal) {
    impl_->BuildScatterPlan(matA, PMloc);
  }
  if (!impl_->factorPlanBuilt) {
    impl_->BuildFactorPlan(PMloc);
  }

  // Zero out all L and U numerical values in PMloc
  for (Int jb = 0; jb < PMloc.NumLocalBlockCol(); ++jb) {
    for (auto& LB : PMloc.L(jb)) {
      SetValue(LB.nzval, ZERO<T>());
    }
  }
  for (Int ib = 0; ib < PMloc.NumLocalBlockRow(); ++ib) {
    for (auto& UB : PMloc.U(ib)) {
      SetValue(UB.nzval, ZERO<T>());
    }
  }

  // Fast scatter of matA.nzvalLocal -> PMloc blocks
  const Int totalSend = static_cast<Int>(impl_->sendSrcIndices.size());
  std::vector<T> sendVals(totalSend);
  for (Int k = 0; k < totalSend; ++k) {
    sendVals[k] = matA.nzvalLocal[impl_->sendSrcIndices[k]];
  }
  const Int totalRecv = static_cast<Int>(impl_->recvTargets.size());
  std::vector<T> recvVals(totalRecv);
  MPI_Alltoallv(
      sendVals.data(), impl_->sendCounts.data(), impl_->sendDispls.data(), MpiScalarType<T>(),
      recvVals.data(), impl_->recvCounts.data(), impl_->recvDispls.data(), MpiScalarType<T>(),
      impl_->grid->comm);

  Real localMax = 0.0;
  for (Int k = 0; k < totalRecv; ++k) {
    const ScatterEntry& se = impl_->recvTargets[k];
    T v = recvVals[k];
    Real av = ScalarAbs(v);
    if (av > localMax) localMax = av;
    if (se.isU == 0) {
      PMloc.L(se.panelIdx)[se.blockIdxInPanel].nzval.Data()[se.elemOffset] = v;
    } else {
      PMloc.U(se.panelIdx)[se.blockIdxInPanel].nzval.Data()[se.elemOffset] = v;
    }
  }

  Real globalMax = 0.0;
  MPI_Allreduce(&localMax, &globalMax, 1, MPI_DOUBLE, MPI_MAX, impl_->grid->comm);
  Real tinyTol = std::numeric_limits<Real>::epsilon() * std::max(globalMax, 1.0);

  if (impl_->opt.Symmetric == 1) {
    impl_->FactorizeSymmetricLDLT(PMloc, tinyTol);
  } else {
    impl_->FactorizeUnsymmetricLU(PMloc, tinyTol);
  }
}

// Explicit template instantiations
template class NativeSolver<Real>;
template class NativeSolver<Complex>;

} // namespace PEXSI
