/*
   Copyright (c) 2012-2026 The Regents of the University of California,
   through Lawrence Berkeley National Laboratory.

   This file is part of PEXSI. All rights reserved.
   See LICENSE for details.
*/
/// @file native_ordering.cpp
/// @brief Self-contained MC64-style bipartite matching, AMD ordering, multilevel
///        Nested Dissection, elimination tree, supernode amalgamation, and
///        supernodal symbolic factorization.

#include "pexsi/native_ordering.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <queue>
#include <stack>
#include <utility>

namespace PEXSI {

// ============================================================================
// 1. Maximum-Weight Bipartite Matching (MC64-style LargeDiag row permutation)
// ============================================================================

void ComputeLargeDiagMatching(
    Int n,
    const std::vector<Int>& colptr,
    const std::vector<Int>& rowind,
    const std::vector<double>& absVals,
    std::vector<Int>& perm_r) {
  perm_r.resize(n);
  if (n <= 0) return;

  // Build column-wise nonnegative reduced-cost weights:
  // w(i, j) = log(max_k |A_{k,j}|) - log(|A_{i,j}|) >= 0.
  std::vector<double> colMax(n, 0.0);
  for (Int j = 0; j < n; ++j) {
    double mval = 0.0;
    for (Int p = colptr[j]; p < colptr[j + 1]; ++p) {
      if (absVals[p] > mval) mval = absVals[p];
    }
    colMax[j] = mval;
  }

  std::vector<double> edgeW(rowind.size(), 1e30);
  for (Int j = 0; j < n; ++j) {
    if (colMax[j] <= 0.0) continue;
    double logMax = std::log(colMax[j]);
    for (Int p = colptr[j]; p < colptr[j + 1]; ++p) {
      if (absVals[p] > 0.0) {
        double w = logMax - std::log(absVals[p]);
        edgeW[p] = (w < 0.0) ? 0.0 : w;
      }
    }
  }

  // Dual variables u[row], v[col] and matchings:
  // rowMatch[i] = matched col (or -1), colMatch[j] = matched row (or -1).
  std::vector<double> u(n, 0.0);
  std::vector<double> v(n, std::numeric_limits<double>::infinity());
  std::vector<Int> rowMatch(n, -1);
  std::vector<Int> colMatch(n, -1);

  // Initialize duals: v[j] = min_i w(i, j), u[i] = min_j (w(i,j) - v[j])
  for (Int j = 0; j < n; ++j) {
    double vmin = std::numeric_limits<double>::infinity();
    for (Int p = colptr[j]; p < colptr[j + 1]; ++p) {
      if (edgeW[p] < vmin) vmin = edgeW[p];
    }
    v[j] = std::isfinite(vmin) ? vmin : 0.0;
  }

  // Greedy initial matching on zero-reduced-cost edges
  for (Int j = 0; j < n; ++j) {
    for (Int p = colptr[j]; p < colptr[j + 1]; ++p) {
      Int i = rowind[p];
      if (rowMatch[i] == -1 && std::abs(edgeW[p] - u[i] - v[j]) <= 1e-12) {
        rowMatch[i] = j;
        colMatch[j] = i;
        break;
      }
    }
  }

  // Shortest augmenting path (Dijkstra with binary heap) for remaining columns
  std::vector<double> dist(n);
  std::vector<Int> prevCol(n);
  std::vector<Int> prevRow(n);
  std::vector<Int> visited(n, 0);
  std::vector<Int> touchedCols;
  std::vector<Int> touchedRows;
  Int stamp = 1;

  using HeapItem = std::pair<double, Int>;  // (dist, row)

  for (Int rootCol = 0; rootCol < n; ++rootCol) {
    if (colMatch[rootCol] != -1) continue;
    if (colptr[rootCol] == colptr[rootCol + 1]) continue;

    ++stamp;
    touchedCols.clear();
    touchedRows.clear();

    std::priority_queue<HeapItem, std::vector<HeapItem>, std::greater<HeapItem>> pq;
    double bestAug = std::numeric_limits<double>::infinity();
    Int augRow = -1;

    // Seed from rootCol
    for (Int p = colptr[rootCol]; p < colptr[rootCol + 1]; ++p) {
      Int i = rowind[p];
      double d = edgeW[p] - u[i] - v[rootCol];
      if (d < 0.0) d = 0.0;
      if (visited[i] != stamp || d < dist[i]) {
        if (visited[i] != stamp) {
          visited[i] = stamp;
          touchedRows.push_back(i);
        }
        dist[i] = d;
        prevCol[i] = rootCol;
        pq.push({d, i});
      }
    }

    while (!pq.empty()) {
      HeapItem top = pq.top();
      pq.pop();
      double d = top.first;
      Int i = top.second;
      if (d > dist[i] + 1e-14) continue;
      if (d >= bestAug) break;

      if (rowMatch[i] == -1) {
        bestAug = d;
        augRow = i;
        break;
      }

      Int jc = rowMatch[i];
      touchedCols.push_back(jc);
      for (Int p = colptr[jc]; p < colptr[jc + 1]; ++p) {
        Int i2 = rowind[p];
        double rc = edgeW[p] - u[i2] - v[jc];
        if (rc < 0.0) rc = 0.0;
        double nd = d + rc;
        if (nd < bestAug && (visited[i2] != stamp || nd < dist[i2])) {
          if (visited[i2] != stamp) {
            visited[i2] = stamp;
            touchedRows.push_back(i2);
          }
          dist[i2] = nd;
          prevCol[i2] = jc;
          prevRow[jc] = i;
          pq.push({nd, i2});
        }
      }
    }

    if (augRow != -1) {
      // Update dual variables to keep reduced costs nonnegative
      for (Int i : touchedRows) {
        if (dist[i] < bestAug) {
          u[i] += dist[i] - bestAug;
        }
      }
      v[rootCol] += bestAug;
      for (Int jc : touchedCols) {
        Int mr = colMatch[jc];
        if (mr != -1 && visited[mr] == stamp && dist[mr] < bestAug) {
          v[jc] -= dist[mr] - bestAug;
        }
      }

      // Augment along the path
      Int curRow = augRow;
      while (true) {
        Int jc = prevCol[curRow];
        Int oldRow = colMatch[jc];
        rowMatch[curRow] = jc;
        colMatch[jc] = curRow;
        if (jc == rootCol) break;
        curRow = prevRow[jc];
        (void)oldRow;
      }
    }
  }

  // Fill any unmatched rows/cols (structurally singular case) arbitrarily
  std::vector<Int> freeCols;
  for (Int j = 0; j < n; ++j) {
    if (colMatch[j] == -1) freeCols.push_back(j);
  }
  size_t fcIdx = 0;
  for (Int i = 0; i < n; ++i) {
    if (rowMatch[i] != -1) {
      perm_r[i] = rowMatch[i];
    } else {
      perm_r[i] = freeCols[fcIdx++];
    }
  }
}

// ============================================================================
// 2. Approximate Minimum Degree (AMD) on Undirected Simple Graph
// ============================================================================

void ComputeAMDOrdering(
    const SparsePattern& symGraph,
    std::vector<Int>& perm) {
  const Int n = symGraph.n;
  perm.resize(n);
  if (n <= 0) return;
  if (n == 1) {
    perm[0] = 0;
    return;
  }

  // Quotient graph representation:
  // Nodes 0..n-1 start as active principal variables (nv[i] = 1).
  // When principal variable p is eliminated, p becomes an element (isElem[p] = true, nv[p] = 0).
  std::vector<Int> nv(n, 1);
  std::vector<Int> deg(n, 0);
  std::vector<bool> isElem(n, false);
  std::vector<bool> isDeadElem(n, false);
  std::vector<Int> mergedInto(n, -1);  // >= 0 means merged into another supervariable
  std::vector<std::vector<Int>> superMembers(n);
  for (Int i = 0; i < n; ++i) superMembers[i].push_back(i);

  std::vector<std::vector<Int>> varNbrs(n);
  std::vector<std::vector<Int>> varElems(n);
  std::vector<std::vector<Int>> elemVars(n);
  std::vector<Int> elemWeight(n, 0);

  for (Int i = 0; i < n; ++i) {
    Int d = symGraph.ptr[i + 1] - symGraph.ptr[i];
    varNbrs[i].reserve(d);
    for (Int p = symGraph.ptr[i]; p < symGraph.ptr[i + 1]; ++p) {
      Int j = symGraph.idx[p];
      if (j != i) varNbrs[i].push_back(j);
    }
    deg[i] = static_cast<Int>(varNbrs[i].size());
  }

  // Degree bucket structure for O(1) min-degree selection
  std::vector<Int> head(n, -1);
  std::vector<Int> nextNode(n, -1);
  std::vector<Int> prevNode(n, -1);
  std::vector<bool> inBucket(n, false);

  auto bucketInsert = [&](Int u, Int d) {
    if (d < 0) d = 0;
    if (d >= n) d = n - 1;
    deg[u] = d;
    Int h = head[d];
    nextNode[u] = h;
    prevNode[u] = -1;
    if (h != -1) prevNode[h] = u;
    head[d] = u;
    inBucket[u] = true;
  };

  auto bucketRemove = [&](Int u) {
    if (!inBucket[u]) return;
    Int d = deg[u];
    Int pn = prevNode[u];
    Int nn = nextNode[u];
    if (pn != -1) {
      nextNode[pn] = nn;
    } else {
      head[d] = nn;
    }
    if (nn != -1) prevNode[nn] = pn;
    inBucket[u] = false;
  };

  for (Int i = 0; i < n; ++i) {
    bucketInsert(i, deg[i]);
  }

  std::vector<Int> mark(n, 0);
  std::vector<Int> elemDiffW(n, 0);
  std::vector<Int> elemMark(n, 0);
  Int tag = 1;
  Int elemTag = 1;

  std::vector<Int> Lset;
  std::vector<Int> order;
  order.reserve(n);

  Int minDeg = 0;
  Int nRem = n;

  while (static_cast<Int>(order.size()) < n) {
    // Find minimum non-empty degree bucket
    while (minDeg < n && head[minDeg] == -1) ++minDeg;
    if (minDeg >= n) break;

    Int p = head[minDeg];
    bucketRemove(p);
    if (nv[p] == 0 || isElem[p] || mergedInto[p] != -1) continue;

    // Record eliminated supervariable members in order
    for (Int m : superMembers[p]) {
      order.push_back(m);
    }
    Int np = nv[p];
    nRem -= np;
    nv[p] = 0;
    isElem[p] = true;

    // Gather Lset = neighbors of p in quotient graph (active principal variables)
    Lset.clear();
    ++tag;
    mark[p] = tag;

    for (Int u : varNbrs[p]) {
      if (nv[u] > 0 && !isElem[u] && mergedInto[u] == -1 && mark[u] != tag) {
        mark[u] = tag;
        Lset.push_back(u);
      }
    }

    for (Int f : varElems[p]) {
      if (isDeadElem[f]) continue;
      for (Int u : elemVars[f]) {
        if (nv[u] > 0 && !isElem[u] && mergedInto[u] == -1 && mark[u] != tag) {
          mark[u] = tag;
          Lset.push_back(u);
        }
      }
      isDeadElem[f] = true;
    }

    varNbrs[p].clear();
    varElems[p].clear();

    if (Lset.empty()) {
      isDeadElem[p] = true;
      continue;
    }

    // Form new element p
    Int lpWeight = 0;
    for (Int u : Lset) lpWeight += nv[u];
    elemVars[p] = Lset;
    elemWeight[p] = lpWeight;

    // Remove Lset vars from buckets and compute external element weights (aggressive absorption)
    ++elemTag;
    std::vector<Int> touchedElems;
    for (Int u : Lset) {
      bucketRemove(u);
      for (Int f : varElems[u]) {
        if (isDeadElem[f]) continue;
        if (elemMark[f] != elemTag) {
          elemMark[f] = elemTag;
          elemDiffW[f] = 0;
          touchedElems.push_back(f);
        }
      }
    }

    // Compute |elemVars[f] \ Lset| for each touched element f
    for (Int f : touchedElems) {
      Int w = 0;
      auto& ev = elemVars[f];
      size_t writePos = 0;
      for (size_t idx = 0; idx < ev.size(); ++idx) {
        Int v = ev[idx];
        if (nv[v] > 0 && !isElem[v] && mergedInto[v] == -1) {
          ev[writePos++] = v;
          if (mark[v] != tag) w += nv[v];
        }
      }
      ev.resize(writePos);
      if (w == 0) {
        isDeadElem[f] = true;  // Aggressive absorption into p
      } else {
        elemDiffW[f] = w;
      }
    }

    // Update adjacency, approximate external degree, and hash for supervariable detection
    std::vector<std::pair<uint64_t, Int>> hashes;
    hashes.reserve(Lset.size());

    for (Int u : Lset) {
      // Filter varNbrs[u] against Lset and dead vars; drop edges now covered by element p
      auto& vn = varNbrs[u];
      Int d1 = 0;
      size_t writePos = 0;
      for (size_t idx = 0; idx < vn.size(); ++idx) {
        Int v = vn[idx];
        if (nv[v] > 0 && !isElem[v] && mergedInto[v] == -1 && mark[v] != tag) {
          vn[writePos++] = v;
          d1 += nv[v];
        }
      }
      vn.resize(writePos);

      // Filter varElems[u], accumulate d2, and add new element p
      auto& ve = varElems[u];
      Int d2 = 0;
      size_t eWritePos = 0;
      for (size_t idx = 0; idx < ve.size(); ++idx) {
        Int f = ve[idx];
        if (!isDeadElem[f]) {
          ve[eWritePos++] = f;
          d2 += elemDiffW[f];
        }
      }
      ve.resize(eWritePos);
      ve.push_back(p);

      Int extDeg = std::min(nRem - nv[u], d1 + d2 + (lpWeight - nv[u]));
      if (deg[u] + (lpWeight - nv[u]) < extDeg) {
        extDeg = deg[u] + (lpWeight - nv[u]);
      }
      if (extDeg < 0) extDeg = 0;
      deg[u] = extDeg;

      // Compute structural hash of closed neighborhood (varNbrs[u] U varElems[u])
      // Note: two variables u, v in Lset have identical closed adjacency iff their
      // varNbrs + varElems sets are identical (modulo u/v both being in element p).
      uint64_t h = 0;
      for (Int v : vn) {
        h ^= static_cast<uint64_t>(v) * 0x9e3779b97f4a7c15ULL + 0x517cc1b727220a95ULL;
      }
      for (Int f : ve) {
        h ^= static_cast<uint64_t>(f + n) * 0xbf58476d1ce4e5b9ULL + 0x94d049bb133111ebULL;
      }
      hashes.push_back({h, u});
    }

    // Supervariable compression: detect identical variables in same hash bucket
    std::sort(hashes.begin(), hashes.end());
    for (size_t a = 0; a < hashes.size();) {
      size_t b = a + 1;
      while (b < hashes.size() && hashes[b].first == hashes[a].first) ++b;
      if (b - a > 1) {
        for (size_t i = a; i < b; ++i) {
          Int ui = hashes[i].second;
          if (mergedInto[ui] != -1) continue;
          // Sort ui's varNbrs and varElems for exact comparison
          std::sort(varNbrs[ui].begin(), varNbrs[ui].end());
          std::sort(varElems[ui].begin(), varElems[ui].end());
          for (size_t j = i + 1; j < b; ++j) {
            Int uj = hashes[j].second;
            if (mergedInto[uj] != -1) continue;
            std::sort(varNbrs[uj].begin(), varNbrs[uj].end());
            std::sort(varElems[uj].begin(), varElems[uj].end());
            if (varNbrs[ui] == varNbrs[uj] && varElems[ui] == varElems[uj]) {
              // Merge uj into ui
              nv[ui] += nv[uj];
              nv[uj] = 0;
              mergedInto[uj] = ui;
              superMembers[ui].insert(superMembers[ui].end(),
                                      superMembers[uj].begin(),
                                      superMembers[uj].end());
              superMembers[uj].clear();
              varNbrs[uj].clear();
              varElems[uj].clear();
              deg[ui] = std::max<Int>(0, deg[ui] - (lpWeight > 0 ? 0 : 0));
            }
          }
        }
      }
      a = b;
    }

    // Re-insert surviving principal variables in Lset into degree buckets
    for (Int u : Lset) {
      if (nv[u] > 0 && mergedInto[u] == -1) {
        Int d = std::min(deg[u], nRem - nv[u]);
        if (d < 0) d = 0;
        bucketInsert(u, d);
        if (d < minDeg) minDeg = d;
      }
    }
  }

  // Convert elimination order (new -> old) to perm[old] = new
  for (Int newIdx = 0; newIdx < n; ++newIdx) {
    perm[order[newIdx]] = newIdx;
  }
}

// ============================================================================
// 3. Multilevel Nested Dissection Ordering (Zero External Deps)
// ============================================================================

namespace {

SparsePattern ExtractSubgraph(
    const SparsePattern& g,
    const std::vector<Int>& globalNodes,
    std::vector<Int>& globalToLocal) {
  const Int subN = static_cast<Int>(globalNodes.size());
  for (Int i = 0; i < subN; ++i) {
    globalToLocal[globalNodes[i]] = i;
  }
  SparsePattern sub;
  sub.n = subN;
  sub.ptr.assign(subN + 1, 0);
  for (Int i = 0; i < subN; ++i) {
    Int u = globalNodes[i];
    Int cnt = 0;
    for (Int p = g.ptr[u]; p < g.ptr[u + 1]; ++p) {
      if (globalToLocal[g.idx[p]] >= 0) ++cnt;
    }
    sub.ptr[i + 1] = sub.ptr[i] + cnt;
  }
  sub.idx.resize(sub.ptr[subN]);
  for (Int i = 0; i < subN; ++i) {
    Int u = globalNodes[i];
    Int pos = sub.ptr[i];
    for (Int p = g.ptr[u]; p < g.ptr[u + 1]; ++p) {
      Int lv = globalToLocal[g.idx[p]];
      if (lv >= 0 && lv != i) sub.idx[pos++] = lv;
    }
    sub.ptr[i + 1] = pos;  // note: safe since self-loops omitted? Keep exact offsets:
  }
  // Compact ptr if self-loops existed (input symGraph already has no self-loops,
  // but just in case, re-compact cleanly).
  for (Int u : globalNodes) globalToLocal[u] = -1;
  return sub;
}

// Compute connected components of symGraph; returns list of local node lists.
void FindConnectedComponents(
    const SparsePattern& g,
    std::vector<std::vector<Int>>& comps) {
  const Int n = g.n;
  comps.clear();
  std::vector<bool> vis(n, false);
  std::vector<Int> q;
  for (Int i = 0; i < n; ++i) {
    if (vis[i]) continue;
    comps.emplace_back();
    auto& comp = comps.back();
    q.clear();
    q.push_back(i);
    vis[i] = true;
    for (size_t head = 0; head < q.size(); ++head) {
      Int u = q[head];
      comp.push_back(u);
      for (Int p = g.ptr[u]; p < g.ptr[u + 1]; ++p) {
        Int v = g.idx[p];
        if (!vis[v]) {
          vis[v] = true;
          q.push_back(v);
        }
      }
    }
  }
}

// Weighted graph for multilevel bisection
struct WeightedGraph {
  Int n = 0;
  std::vector<Int> ptr;
  std::vector<Int> idx;
  std::vector<Int> vwgt;
  std::vector<Int> ewgt;
};

// BFS pseudo-peripheral vertex & initial balanced bisection + FM edge-cut refinement
void BisectAndExtractSeparator(
    const WeightedGraph& wg,
    std::vector<Int>& part) {
  const Int n = wg.n;
  part.assign(n, 0);
  if (n <= 1) return;

  // Pseudo-peripheral start vertex (2-hop BFS from lowest-degree vertex)
  Int start = 0;
  for (Int i = 1; i < n; ++i) {
    if (wg.ptr[i + 1] - wg.ptr[i] < wg.ptr[start + 1] - wg.ptr[start]) start = i;
  }
  std::vector<Int> dist(n, -1);
  std::vector<Int> order;
  order.reserve(n);
  for (Int pass = 0; pass < 2; ++pass) {
    std::fill(dist.begin(), dist.end(), -1);
    order.clear();
    dist[start] = 0;
    order.push_back(start);
    for (size_t h = 0; h < order.size(); ++h) {
      Int u = order[h];
      for (Int p = wg.ptr[u]; p < wg.ptr[u + 1]; ++p) {
        Int v = wg.idx[p];
        if (dist[v] == -1) {
          dist[v] = dist[u] + 1;
          order.push_back(v);
        }
      }
    }
    if (!order.empty()) start = order.back();
  }

  Int totalW = 0;
  for (Int i = 0; i < n; ++i) totalW += wg.vwgt[i];
  Int halfW = totalW / 2;

  Int w0 = 0;
  for (Int u : order) {
    if (w0 + wg.vwgt[u] <= halfW || w0 == 0) {
      part[u] = 0;
      w0 += wg.vwgt[u];
    } else {
      part[u] = 1;
    }
  }
  for (Int i = 0; i < n; ++i) {
    if (dist[i] == -1) {
      if (w0 <= halfW) {
        part[i] = 0;
        w0 += wg.vwgt[i];
      } else {
        part[i] = 1;
      }
    }
  }

  // Greedy boundary FM-like refinement minimizing edge-cut while keeping balance
  Int w1 = totalW - w0;
  Int maxImb = std::max<Int>(totalW / 10, *std::max_element(wg.vwgt.begin(), wg.vwgt.end()) + 1);
  std::vector<Int> gain(n, 0);
  for (Int iter = 0; iter < 6; ++iter) {
    bool movedAny = false;
    for (Int u = 0; u < n; ++u) {
      Int g = 0;
      for (Int p = wg.ptr[u]; p < wg.ptr[u + 1]; ++p) {
        Int v = wg.idx[p];
        if (part[v] != part[u]) g += wg.ewgt[p];
        else g -= wg.ewgt[p];
      }
      gain[u] = g;
    }
    for (Int u = 0; u < n; ++u) {
      if (gain[u] <= 0) continue;
      Int nw0 = (part[u] == 0) ? (w0 - wg.vwgt[u]) : (w0 + wg.vwgt[u]);
      Int nw1 = totalW - nw0;
      if (nw0 <= 0 || nw1 <= 0) continue;
      if (std::abs(nw0 - nw1) <= std::max(maxImb, std::abs(w0 - w1))) {
        Int oldP = part[u];
        part[u] = 1 - oldP;
        w0 = nw0;
        w1 = nw1;
        movedAny = true;
        for (Int p = wg.ptr[u]; p < wg.ptr[u + 1]; ++p) {
          Int v = wg.idx[p];
          if (part[v] == part[u]) gain[v] -= 2 * wg.ewgt[p];
          else gain[v] += 2 * wg.ewgt[p];
        }
      }
    }
    if (!movedAny) break;
  }
}

void MultilevelEdgeBisect(
    const WeightedGraph& wg,
    std::vector<Int>& part) {
  if (wg.n <= 120) {
    BisectAndExtractSeparator(wg, part);
    return;
  }

  // Heavy-edge matching coarsening
  const Int n = wg.n;
  std::vector<Int> match(n, -1);
  std::vector<Int> coarseMap(n, -1);
  Int cn = 0;

  for (Int u = 0; u < n; ++u) {
    if (match[u] != -1) continue;
    Int bestV = -1;
    Int bestW = -1;
    for (Int p = wg.ptr[u]; p < wg.ptr[u + 1]; ++p) {
      Int v = wg.idx[p];
      if (match[v] == -1 && wg.ewgt[p] > bestW) {
        bestW = wg.ewgt[p];
        bestV = v;
      }
    }
    if (bestV != -1) {
      match[u] = bestV;
      match[bestV] = u;
      coarseMap[u] = cn;
      coarseMap[bestV] = cn;
      ++cn;
    } else {
      match[u] = u;
      coarseMap[u] = cn++;
    }
  }

  if (cn > (n * 85) / 100) {
    BisectAndExtractSeparator(wg, part);
    return;
  }

  WeightedGraph cg;
  cg.n = cn;
  cg.vwgt.assign(cn, 0);
  for (Int u = 0; u < n; ++u) cg.vwgt[coarseMap[u]] += wg.vwgt[u];

  std::vector<std::vector<std::pair<Int, Int>>> adj(cn);
  for (Int u = 0; u < n; ++u) {
    Int cu = coarseMap[u];
    for (Int p = wg.ptr[u]; p < wg.ptr[u + 1]; ++p) {
      Int cv = coarseMap[wg.idx[p]];
      if (cu != cv) adj[cu].push_back({cv, wg.ewgt[p]});
    }
  }
  cg.ptr.assign(cn + 1, 0);
  for (Int cu = 0; cu < cn; ++cu) {
    auto& vec = adj[cu];
    std::sort(vec.begin(), vec.end());
    size_t wpos = 0;
    for (size_t i = 0; i < vec.size(); ++i) {
      if (wpos > 0 && vec[wpos - 1].first == vec[i].first) {
        vec[wpos - 1].second += vec[i].second;
      } else {
        vec[wpos++] = vec[i];
      }
    }
    vec.resize(wpos);
    cg.ptr[cu + 1] = cg.ptr[cu] + static_cast<Int>(vec.size());
  }
  cg.idx.resize(cg.ptr[cn]);
  cg.ewgt.resize(cg.ptr[cn]);
  for (Int cu = 0; cu < cn; ++cu) {
    Int pos = cg.ptr[cu];
    for (const auto& kv : adj[cu]) {
      cg.idx[pos] = kv.first;
      cg.ewgt[pos] = kv.second;
      ++pos;
    }
  }

  std::vector<Int> cpart;
  MultilevelEdgeBisect(cg, cpart);

  // Project back and refine locally
  part.resize(n);
  Int totalW = 0;
  Int w0 = 0;
  for (Int u = 0; u < n; ++u) {
    part[u] = cpart[coarseMap[u]];
    totalW += wg.vwgt[u];
    if (part[u] == 0) w0 += wg.vwgt[u];
  }
  Int w1 = totalW - w0;
  Int maxImb = std::max<Int>(totalW / 10, 2);

  std::vector<Int> gain(n, 0);
  for (Int iter = 0; iter < 4; ++iter) {
    bool moved = false;
    for (Int u = 0; u < n; ++u) {
      Int g = 0;
      for (Int p = wg.ptr[u]; p < wg.ptr[u + 1]; ++p) {
        Int v = wg.idx[p];
        if (part[v] != part[u]) g += wg.ewgt[p];
        else g -= wg.ewgt[p];
      }
      gain[u] = g;
    }
    for (Int u = 0; u < n; ++u) {
      if (gain[u] <= 0) continue;
      Int nw0 = (part[u] == 0) ? (w0 - wg.vwgt[u]) : (w0 + wg.vwgt[u]);
      Int nw1 = totalW - nw0;
      if (nw0 <= 0 || nw1 <= 0) continue;
      if (std::abs(nw0 - nw1) <= std::max(maxImb, std::abs(w0 - w1))) {
        part[u] = 1 - part[u];
        w0 = nw0;
        w1 = nw1;
        moved = true;
        for (Int p = wg.ptr[u]; p < wg.ptr[u + 1]; ++p) {
          Int v = wg.idx[p];
          if (part[v] == part[u]) gain[v] -= 2 * wg.ewgt[p];
          else gain[v] += 2 * wg.ewgt[p];
        }
      }
    }
    if (!moved) break;
  }
}

void NestedDissectionRecursive(
    const SparsePattern& g,
    const std::vector<Int>& globalNodes,
    Int leafThreshold,
    std::vector<Int>& globalToLocal,
    std::vector<Int>& outOrder) {
  const Int subN = static_cast<Int>(globalNodes.size());
  if (subN == 0) return;

  SparsePattern sub = ExtractSubgraph(g, globalNodes, globalToLocal);

  if (subN <= leafThreshold) {
    std::vector<Int> subPerm;
    ComputeAMDOrdering(sub, subPerm);
    std::vector<Int> subInv(subN);
    for (Int i = 0; i < subN; ++i) subInv[subPerm[i]] = i;
    for (Int i = 0; i < subN; ++i) outOrder.push_back(globalNodes[subInv[i]]);
    return;
  }

  // Handle disconnected components if any
  std::vector<std::vector<Int>> comps;
  FindConnectedComponents(sub, comps);
  if (comps.size() > 1) {
    for (const auto& c : comps) {
      std::vector<Int> cGlobal(c.size());
      for (size_t i = 0; i < c.size(); ++i) cGlobal[i] = globalNodes[c[i]];
      NestedDissectionRecursive(g, cGlobal, leafThreshold, globalToLocal, outOrder);
    }
    return;
  }

  // Bisect connected subgraph
  WeightedGraph wg;
  wg.n = subN;
  wg.ptr = sub.ptr;
  wg.idx = sub.idx;
  wg.vwgt.assign(subN, 1);
  wg.ewgt.assign(sub.idx.size(), 1);

  std::vector<Int> part;
  MultilevelEdgeBisect(wg, part);

  // Convert edge-cut to minimal vertex separator by putting boundary of the larger side into separator
  // (or alternating/smaller-degree vertices along cut edges).
  // part[u] == 2 denotes separator.
  Int cnt0 = 0, cnt1 = 0;
  for (Int u = 0; u < subN; ++u) {
    if (part[u] == 0) ++cnt0;
    else ++cnt1;
  }
  for (Int u = 0; u < subN; ++u) {
    if (part[u] == 2) continue;
    for (Int p = sub.ptr[u]; p < sub.ptr[u + 1]; ++p) {
      Int v = sub.idx[p];
      if (part[v] != 2 && part[v] != part[u]) {
        // Put one endpoint into separator: prefer the larger side to balance halves
        if (cnt0 >= cnt1) {
          if (part[u] == 0) { part[u] = 2; --cnt0; break; }
          else { part[v] = 2; --cnt1; }
        } else {
          if (part[v] == 1) { part[v] = 2; --cnt1; }
          else { part[u] = 2; --cnt0; break; }
        }
      }
    }
  }

  std::vector<Int> leftNodes, rightNodes, sepNodes;
  for (Int u = 0; u < subN; ++u) {
    if (part[u] == 0) leftNodes.push_back(globalNodes[u]);
    else if (part[u] == 1) rightNodes.push_back(globalNodes[u]);
    else sepNodes.push_back(globalNodes[u]);
  }

  // Guard against degenerate separator (all in separator or one half empty)
  if (leftNodes.empty() || rightNodes.empty()) {
    std::vector<Int> subPerm;
    ComputeAMDOrdering(sub, subPerm);
    std::vector<Int> subInv(subN);
    for (Int i = 0; i < subN; ++i) subInv[subPerm[i]] = i;
    for (Int i = 0; i < subN; ++i) outOrder.push_back(globalNodes[subInv[i]]);
    return;
  }

  NestedDissectionRecursive(g, leftNodes, leafThreshold, globalToLocal, outOrder);
  NestedDissectionRecursive(g, rightNodes, leafThreshold, globalToLocal, outOrder);

  // Order separator via AMD (or direct) at the end
  if (sepNodes.size() > 1) {
    SparsePattern sepSub = ExtractSubgraph(g, sepNodes, globalToLocal);
    std::vector<Int> sepPerm;
    ComputeAMDOrdering(sepSub, sepPerm);
    std::vector<Int> sepInv(sepNodes.size());
    for (size_t i = 0; i < sepNodes.size(); ++i) sepInv[sepPerm[i]] = static_cast<Int>(i);
    for (size_t i = 0; i < sepNodes.size(); ++i) outOrder.push_back(sepNodes[sepInv[i]]);
  } else if (sepNodes.size() == 1) {
    outOrder.push_back(sepNodes[0]);
  }
}

} // namespace

void ComputeNestedDissectionOrdering(
    const SparsePattern& symGraph,
    std::vector<Int>& perm,
    Int leafThreshold) {
  const Int n = symGraph.n;
  perm.resize(n);
  if (n <= 0) return;

  std::vector<Int> allNodes(n);
  std::iota(allNodes.begin(), allNodes.end(), 0);
  std::vector<Int> globalToLocal(n, -1);
  std::vector<Int> order;
  order.reserve(n);

  NestedDissectionRecursive(symGraph, allNodes, leafThreshold, globalToLocal, order);
  for (Int newIdx = 0; newIdx < n; ++newIdx) {
    perm[order[newIdx]] = newIdx;
  }
}

// ============================================================================
// 4. Elimination Tree, Postordering, Supernodes & Symbolic Factorization
// ============================================================================

namespace {

// Symmetrize pattern P_r * A -> S = pattern(P_r A) U pattern((P_r A)^T), no self-loops
SparsePattern BuildSymmetrizedGraph(
    const SparsePattern& patA,
    const std::vector<Int>& perm_r,
    const std::vector<Int>* colPermOpt) {
  const Int n = patA.n;
  std::vector<std::vector<Int>> adj(n);
  for (Int j = 0; j < n; ++j) {
    Int pj = colPermOpt ? (*colPermOpt)[j] : j;
    for (Int p = patA.ptr[j]; p < patA.ptr[j + 1]; ++p) {
      Int r = perm_r[patA.idx[p]];
      Int pr = colPermOpt ? (*colPermOpt)[r] : r;
      if (pr != pj) {
        adj[pj].push_back(pr);
        adj[pr].push_back(pj);
      }
    }
  }
  SparsePattern sym;
  sym.n = n;
  sym.ptr.assign(n + 1, 0);
  for (Int i = 0; i < n; ++i) {
    std::sort(adj[i].begin(), adj[i].end());
    adj[i].erase(std::unique(adj[i].begin(), adj[i].end()), adj[i].end());
    sym.ptr[i + 1] = sym.ptr[i] + static_cast<Int>(adj[i].size());
  }
  sym.idx.resize(sym.ptr[n]);
  for (Int i = 0; i < n; ++i) {
    std::copy(adj[i].begin(), adj[i].end(), sym.idx.begin() + sym.ptr[i]);
  }
  return sym;
}

// Liu's elimination tree algorithm with path compression (root parent = n)
void ComputeSymEtree(const SparsePattern& symPerm, std::vector<Int>& etree) {
  const Int n = symPerm.n;
  etree.assign(n, n);
  std::vector<Int> ancestor(n, n);

  for (Int k = 0; k < n; ++k) {
    for (Int p = symPerm.ptr[k]; p < symPerm.ptr[k + 1]; ++p) {
      Int i = symPerm.idx[p];
      if (i >= k) continue;  // Only look at strict upper triangle (i < k)
      while (i < k) {
        Int next = ancestor[i];
        ancestor[i] = k;
        if (next == n) {
          etree[i] = k;
          break;
        }
        i = next;
      }
    }
  }
}

// Iterative postorder of elimination tree: post[old_perm_col] = new_post_col
void PostorderEtree(const std::vector<Int>& etree, std::vector<Int>& post) {
  const Int n = static_cast<Int>(etree.size());
  post.assign(n, 0);
  if (n == 0) return;

  // Build children linked list in reverse order so smaller-numbered children appear first
  std::vector<Int> head(n + 1, -1);
  std::vector<Int> next(n, -1);
  for (Int j = n - 1; j >= 0; --j) {
    Int p = etree[j];
    next[j] = head[p];
    head[p] = j;
  }

  std::vector<Int> stk;
  std::vector<Int> curChild(n + 1, -1);
  Int k = 0;

  for (Int root = head[n]; root != -1; root = next[root]) {
    stk.push_back(root);
    curChild[root] = head[root];
    while (!stk.empty()) {
      Int u = stk.back();
      Int c = curChild[u];
      if (c != -1) {
        curChild[u] = next[c];
        stk.push_back(c);
        curChild[c] = head[c];
      } else {
        stk.pop_back();
        post[u] = k++;
      }
    }
  }
}

// Compute exact column counts nnz(L(:, j)) (including diagonal) for postordered symPerm
void ComputeColCounts(
    const SparsePattern& symPerm,
    const std::vector<Int>& etree,
    std::vector<Int>& colCount,
    std::vector<Int>& childCount) {
  const Int n = symPerm.n;
  colCount.assign(n, 1);
  childCount.assign(n + 1, 0);
  for (Int j = 0; j < n; ++j) {
    childCount[etree[j]]++;
  }

  // Gilbert-Ng-Peyton / Davis column count via LCA (least common ancestor)
  std::vector<Int> first(n, -1);
  std::vector<Int> maxfirst(n, -1);
  std::vector<Int> prevleaf(n, -1);
  std::vector<Int> ancestor(n);
  std::iota(ancestor.begin(), ancestor.end(), 0);

  auto find = [&](Int i) {
    Int r = i;
    while (ancestor[r] != r) r = ancestor[r];
    while (ancestor[i] != r) {
      Int nxt = ancestor[i];
      ancestor[i] = r;
      i = nxt;
    }
    return r;
  };

  std::vector<Int> delta(n, 0);
  for (Int j = 0; j < n; ++j) {
    if (childCount[j] == 0) delta[j] = 1;
    // Set first[anc] = j for leftmost leaf descendants
    for (Int u = j; u != n && first[u] == -1; u = etree[u]) {
      first[u] = j;
    }
  }

  for (Int k = 0; k < n; ++k) {
    for (Int p = symPerm.ptr[k]; p < symPerm.ptr[k + 1]; ++p) {
      Int i = symPerm.idx[p];
      if (i <= k) continue;  // Lower triangle entries: row i > col k
      // Process edge (k, i) where k < i
      if (first[k] > maxfirst[i]) {
        maxfirst[i] = first[k];
        Int jprev = prevleaf[i];
        prevleaf[i] = k;
        if (jprev == -1) {
          delta[k] += 1;
        } else {
          Int q = find(jprev);
          delta[k] += 1;
          delta[q] -= 1;
        }
      }
    }
    if (etree[k] != n) {
      ancestor[k] = etree[k];
    }
  }

  for (Int j = 0; j < n; ++j) {
    colCount[j] = delta[j];
  }
  for (Int j = 0; j < n; ++j) {
    Int p = etree[j];
    if (p != n) {
      colCount[p] += colCount[j] - 1;
    }
  }
}

} // namespace

void RunNativeSymbolicFactorization(
    const SparsePattern& patA,
    const std::vector<Int>& perm_r,
    const std::string& colPerm,
    Int relax,
    Int maxSuper,
    NativeSymbolicResult& sym) {
  const Int n = patA.n;
  sym.n = n;
  sym.perm_r = perm_r;
  sym.permInv_r.resize(n);
  for (Int i = 0; i < n; ++i) sym.permInv_r[perm_r[i]] = i;

  if (n == 0) {
    sym.numSuper = 0;
    sym.superPtr.assign(1, 0);
    return;
  }

  // Step 1: Build symmetrized pattern of P_r * A in original column indices
  SparsePattern symGraph = BuildSymmetrizedGraph(patA, perm_r, nullptr);

  // Step 2: Fill-reducing ordering -> initial perm[old] = new
  std::vector<Int> perm0(n);
  if (colPerm == "NATURAL") {
    std::iota(perm0.begin(), perm0.end(), 0);
  } else if (colPerm == "PARMETIS" || colPerm == "METIS_AT_PLUS_A" || colPerm == "ND") {
    ComputeNestedDissectionOrdering(symGraph, perm0, 128);
  } else {
    // "MMD_AT_PLUS_A", "AMD", etc.
    ComputeAMDOrdering(symGraph, perm0);
  }

  // Step 3: Permute graph, compute etree, postorder etree, fold into final perm
  SparsePattern symPerm0 = BuildSymmetrizedGraph(patA, perm_r, &perm0);
  std::vector<Int> etree0;
  ComputeSymEtree(symPerm0, etree0);

  std::vector<Int> post;
  PostorderEtree(etree0, post);

  sym.perm.resize(n);
  sym.permInv.resize(n);
  for (Int i = 0; i < n; ++i) {
    sym.perm[i] = post[perm0[i]];
    sym.permInv[sym.perm[i]] = i;
  }

  // Build final permuted graph and postordered etree
  SparsePattern symPerm = BuildSymmetrizedGraph(patA, perm_r, &sym.perm);
  std::vector<Int> etreePost;
  ComputeSymEtree(symPerm, etreePost);

  // Step 4: Fundamental supernodes + relaxed amalgamation
  std::vector<Int> colCount, childCount;
  ComputeColCounts(symPerm, etreePost, colCount, childCount);

  // Fundamental supernode start markers
  std::vector<Int> supBeg;
  supBeg.push_back(0);
  for (Int j = 1; j < n; ++j) {
    bool mergeWithPrev = (etreePost[j - 1] == j) &&
                         (childCount[j] == 1) &&
                         (colCount[j - 1] == colCount[j] + 1);
    if (!mergeWithPrev) {
      supBeg.push_back(j);
    }
  }
  supBeg.push_back(n);

  // Relaxed supernode amalgamation:
  // Merge adjacent supernode s into s+1 if etree(last(s)) == first(s+1),
  // merged width <= maxSuper, and both are small or fill overhead <= relax.
  std::vector<Int> amalgPtr;
  amalgPtr.push_back(0);
  Int curStart = 0;
  Int numFund = static_cast<Int>(supBeg.size()) - 1;
  for (Int s = 0; s < numFund - 1; ++s) {
    Int sStart = supBeg[curStart];
    Int sEnd = supBeg[s + 1];        // exclusive
    Int nextEnd = supBeg[s + 2];     // exclusive
    Int curWidth = sEnd - sStart;
    Int nextWidth = nextEnd - sEnd;
    Int mergedWidth = nextEnd - sStart;

    bool isDirectChild = (etreePost[sEnd - 1] == sEnd);
    // Estimate fill added per column of curStart if merged into s+1
    Int addedZeros = (colCount[sEnd] + nextWidth) - colCount[sEnd - 1];
    if (addedZeros < 0) addedZeros = 0;

    bool shouldMerge = isDirectChild &&
                       (mergedWidth <= maxSuper) &&
                       (addedZeros <= relax || (curWidth <= relax && nextWidth <= relax));
    if (!shouldMerge) {
      amalgPtr.push_back(sEnd);
      curStart = s + 1;
    }
  }
  amalgPtr.push_back(n);

  sym.numSuper = static_cast<Int>(amalgPtr.size()) - 1;
  sym.superPtr = std::move(amalgPtr);
  sym.superIdx.resize(n);
  for (Int k = 0; k < sym.numSuper; ++k) {
    for (Int c = sym.superPtr[k]; c < sym.superPtr[k + 1]; ++c) {
      sym.superIdx[c] = k;
    }
  }

  // Step 5: Compute exact amalgamated supernode row structure bottom-up
  // RowRows(k) = { r > lastCol(k) : (r, c) in symPerm, c in k } U
  //              union_{child s of k} (RowRows(s) \ cols(k))
  // parent_sup(k) = superIdx[min(RowRows(k))] (or numSuper if empty)
  sym.colBlocks.clear();
  sym.colBlocks.resize(sym.numSuper);
  sym.etreeSup.assign(sym.numSuper, sym.numSuper);

  std::vector<std::vector<Int>> supChildren(sym.numSuper);
  std::vector<std::vector<Int>> supRows(sym.numSuper);
  std::vector<Int> rowMark(n, -1);

  for (Int k = 0; k < sym.numSuper; ++k) {
    Int colBeg = sym.superPtr[k];
    Int colEnd = sym.superPtr[k + 1];
    auto& rowsK = supRows[k];

    // Direct edges from symPerm in columns [colBeg, colEnd)
    for (Int c = colBeg; c < colEnd; ++c) {
      for (Int p = symPerm.ptr[c]; p < symPerm.ptr[c + 1]; ++p) {
        Int r = symPerm.idx[p];
        if (r >= colEnd && rowMark[r] != k) {
          rowMark[r] = k;
          rowsK.push_back(r);
        }
      }
    }

    // Union from child supernodes whose parent_sup == k
    for (Int child : supChildren[k]) {
      for (Int r : supRows[child]) {
        if (r >= colEnd && rowMark[r] != k) {
          rowMark[r] = k;
          rowsK.push_back(r);
        }
      }
    }

    std::sort(rowsK.begin(), rowsK.end());

    if (!rowsK.empty()) {
      Int parentSup = sym.superIdx[rowsK[0]];
      sym.etreeSup[k] = parentSup;
      supChildren[parentSup].push_back(k);

      // Partition sorted rowsK into contiguous BlockPattern entries (blockIdx > k)
      auto& blocksK = sym.colBlocks[k];
      size_t i = 0;
      while (i < rowsK.size()) {
        Int blk = sym.superIdx[rowsK[i]];
        size_t j = i + 1;
        while (j < rowsK.size() && sym.superIdx[rowsK[j]] == blk) ++j;
        blocksK.push_back({blk, std::vector<Int>(rowsK.begin() + i, rowsK.begin() + j)});
        i = j;
      }
    }
  }

  // Free supRows memory progressively? Already tiny, goes out of scope here.
  // Populate column-level etree (size n) matching SuperLU/PEXSI convention
  sym.etree.resize(n);
  for (Int k = 0; k < sym.numSuper; ++k) {
    Int colBeg = sym.superPtr[k];
    Int colEnd = sym.superPtr[k + 1];
    for (Int c = colBeg; c < colEnd - 1; ++c) {
      sym.etree[c] = c + 1;
    }
    Int pSup = sym.etreeSup[k];
    sym.etree[colEnd - 1] = (pSup < sym.numSuper) ? sym.superPtr[pSup] : n;
  }
}

} // namespace PEXSI
