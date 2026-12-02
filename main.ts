// Nonogram solver — exact line propagation (placement DP) + loopy belief
// propagation with decimation + backtracking search.
//
// Reads /input/<id>/puzzle.txt for every instance id found (i001..i010) and writes
// /output/<id>/solution.txt. MAKEFUN_INPUT_DIR / MAKEFUN_OUTPUT_DIR override the
// directories (the local-grading convention); defaults are /input and /output.
//
// Why this design: on the practice set, exact line solving alone leaves almost
// every cell unknown on the 40+ puzzles (e.g. i005: 1874 of 1892 cells), single-cell
// cascades fix only a handful of cells, and probing fixes ~1 cell in 145 — so any
// propagation-only search explodes. But the clues jointly determine the grid:
// loopy belief propagation over the row/column placement factors gives very
// confident marginals (on i001, all 366 cells with belief outside [0.01, 0.99]
// agree with the verified solution). So the solver decimates: run BP, fix the
// most confident cells, re-run BP, repeat — verifying exact line feasibility
// after every batch — and finishes the small hard core that remains with an
// exact backtracking search (line-branching with propagation). Wrong BP beliefs
// are caught by the feasibility checks and by the exact search, which backtracks.
//
// Determinism: every budget is a work count (BP iterations, decimation rounds,
// search nodes, batch sizes) — never wall-clock time. No randomness, no clock
// reads, no environment reads except the input/output directory overrides.
// Two executions therefore write byte-identical outputs.
//
// Node 22, no dependencies, no network.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const EMPTY = 1;
const FILLED = 2;
const COUNT_CAP = 100000;
const MAX_PLACEMENTS_TO_BRANCH = 512;
const BP_CLAMP = 1e-4;
const BP_ITERS_FIRST = 25;
const BP_ITERS_WARM = 10;
const DECIMATE_MAX_ROUNDS = 40;
const BATCH_CAP = 400;
const TAIL_UNKNOWNS = 150;
const TAIL_NODE_BUDGET = 2000;
const RETRY_BATCH_CAP = 80;

function blockFillable(known, start, len) {
  for (let i = start; i < start + len; i++) {
    if (known[i] === EMPTY) return false;
  }
  return true;
}

// Scratch buffers for the exact line DP, reused across calls (solveLine is
// always called sequentially, never nested). Avoids re-allocating the DP
// tables on every line solve, which dominates the search cost.
let SL = null;
function slScratch(n, m) {
  const need = (n + 1) * (m + 1);
  if (!SL || SL.pref.length < need) {
    SL = {
      pref: new Uint8Array(need),
      suff: new Uint8Array(need),
      cnt: new Float64Array(need),
    };
  }
  SL.pref.fill(0, 0, need);
  SL.suff.fill(0, 0, need);
  SL.cnt.fill(0, 0, need);
  return SL;
}

// Exact line solve. `clue` is the array of block lengths (empty array = blank line),
// `known` is UNKNOWN/EMPTY/FILLED per cell. Returns null on contradiction, else
// { forced, count }: forced[i] is the value forced in every consistent placement
// (UNKNOWN where the cell is free), count is the number of consistent placements
// capped at COUNT_CAP.
function solveLine(clue, known) {
  const n = known.length;
  const m = clue.length;
  const W = m + 1;
  const { pref, suff, cnt } = slScratch(n, m);
  pref[0] = 1;
  cnt[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= m; b++) {
      const p = pref[i * W + b];
      const c = cnt[i * W + b];
      if (!p && c === 0) continue;
      if (i >= n) continue;
      if (known[i] !== FILLED) {
        if (p) pref[(i + 1) * W + b] = 1;
        if (c !== 0) {
          const t = (i + 1) * W + b;
          cnt[t] = Math.min(COUNT_CAP, cnt[t] + c);
        }
      }
      if (b < m) {
        const L = clue[b];
        if (i + L <= n && blockFillable(known, i, L)) {
          const end = i + L;
          if (end === n || known[end] !== FILLED) {
            const ni = end === n ? n : end + 1;
            if (p) pref[ni * W + b + 1] = 1;
            if (c !== 0) {
              const t = ni * W + b + 1;
              cnt[t] = Math.min(COUNT_CAP, cnt[t] + c);
            }
          }
        }
      }
    }
  }
  if (!pref[n * W + m]) return null;

  suff[n * W + m] = 1;
  for (let i = n; i >= 0; i--) {
    for (let b = m; b >= 0; b--) {
      if (i === n && b === m) continue;
      let v = 0;
      if (i < n) {
        if (known[i] !== FILLED && suff[(i + 1) * W + b]) v = 1;
        if (!v && b < m) {
          const L = clue[b];
          if (i + L <= n && blockFillable(known, i, L)) {
            const end = i + L;
            if (end === n) {
              if (b + 1 === m) v = 1;
            } else if (known[end] !== FILLED && suff[(end + 1) * W + b + 1]) {
              v = 1;
            }
          }
        }
      }
      suff[i * W + b] = v;
    }
  }

  const forced = new Int8Array(n);
  for (let i = 0; i < n; i++) {
    if (known[i] !== UNKNOWN) {
      forced[i] = known[i];
      continue;
    }
    let canEmpty = false;
    if (known[i] !== FILLED) {
      for (let b = 0; b <= m; b++) {
        if (pref[i * W + b] && suff[(i + 1) * W + b]) {
          canEmpty = true;
          break;
        }
      }
      if (!canEmpty) {
        // A block may end exactly at i-1, making cell i its mandatory separator.
        // pref[i][b] never covers that case: a block ending at i-1 leaves the
        // boundary at i unclean, so check it directly.
        for (let j = 0; j < m; j++) {
          const L = clue[j];
          const s = i - L;
          if (s < 0) continue;
          if (!pref[s * W + j]) continue;
          if (!blockFillable(known, s, L)) continue;
          if (suff[(i + 1) * W + j + 1]) {
            canEmpty = true;
            break;
          }
        }
      }
    }
    let canFill = false;
    for (let j = 0; j < m && !canFill; j++) {
      const L = clue[j];
      const sMin = Math.max(0, i - L + 1);
      const sMax = Math.min(i, n - L);
      for (let s = sMin; s <= sMax; s++) {
        if (!pref[s * W + j]) continue;
        if (!blockFillable(known, s, L)) continue;
        const end = s + L;
        if (end === n) {
          if (j + 1 === m) {
            canFill = true;
            break;
          }
        } else if (known[end] !== FILLED && suff[(end + 1) * W + j + 1]) {
          canFill = true;
          break;
        }
      }
    }
    if (canFill && !canEmpty) forced[i] = FILLED;
    else if (canEmpty && !canFill) forced[i] = EMPTY;
    else if (!canEmpty && !canFill) return null;
    else forced[i] = UNKNOWN;
  }
  return { forced, count: cnt[n * W + m] };
}

// Enumerate every placement of one line consistent with `known`, as arrays of
// UNKNOWN/EMPTY/FILLED values (a placement fixes the whole line).
function enumeratePlacements(clue, known, out) {
  const n = known.length;
  const m = clue.length;
  const line = new Int8Array(n).fill(EMPTY);
  const minLen = new Array(m + 1).fill(0);
  for (let b = m - 1; b >= 0; b--) {
    minLen[b] = clue[b] + (b + 1 < m ? 1 : 0) + minLen[b + 1];
  }
  function rec(pos, b) {
    if (b === m) {
      for (let i = pos; i < n; i++) {
        if (known[i] === FILLED) return;
      }
      out.push(line.slice());
      return;
    }
    const L = clue[b];
    for (let s = pos; s <= n - minLen[b]; s++) {
      let ok = true;
      for (let i = pos; i < s; i++) {
        if (known[i] === FILLED) {
          ok = false;
          break;
        }
      }
      if (!ok) break;
      const mustStop = known[s] === FILLED;
      if (blockFillable(known, s, L) && (s + L === n || known[s + L] !== FILLED)) {
        for (let i = s; i < s + L; i++) line[i] = FILLED;
        rec(s + L + 1, b + 1);
        for (let i = s; i < s + L; i++) line[i] = EMPTY;
      }
      if (mustStop) break;
    }
  }
  rec(0, 0);
}

// Propagate to a fixed point, work-queue style: only lines whose cells changed
// are re-solved (a full sweep re-solves every line every round and dominates
// the search cost). Returns 0 = solved, 1 = stuck (unknowns remain),
// -1 = contradiction. If `counts` (Float64Array of length H+W) is given, it is
// filled with each line's placement count as of its last solve; a count may be
// stale-high for a line that fixed its own cells, which is safe for the
// best-line heuristic in search (it only ever over-estimates).
function propagate(grid, W, H, rowClues, colClues, counts) {
  const line = new Int8Array(Math.max(W, H));
  const inq = new Uint8Array(H + W);
  const stack = [];
  const push = (id) => {
    if (!inq[id]) {
      inq[id] = 1;
      stack.push(id);
    }
  };
  for (let r = 0; r < H; r++) push(r);
  for (let c = 0; c < W; c++) push(H + c);
  while (stack.length > 0) {
    const id = stack.pop();
    inq[id] = 0;
    if (id < H) {
      const r = id;
      for (let c = 0; c < W; c++) line[c] = grid[r * W + c];
      const res = solveLine(rowClues[r], line.subarray(0, W));
      if (res === null) return -1;
      if (counts) counts[r] = res.count;
      for (let c = 0; c < W; c++) {
        if (res.forced[c] !== UNKNOWN && grid[r * W + c] === UNKNOWN) {
          grid[r * W + c] = res.forced[c];
          push(H + c);
        }
      }
    } else {
      const c = id - H;
      for (let r = 0; r < H; r++) line[r] = grid[r * W + c];
      const res = solveLine(colClues[c], line.subarray(0, H));
      if (res === null) return -1;
      if (counts) counts[H + c] = res.count;
      for (let r = 0; r < H; r++) {
        if (res.forced[r] !== UNKNOWN && grid[r * W + c] === UNKNOWN) {
          grid[r * W + c] = res.forced[r];
          push(r);
        }
      }
    }
  }
  for (let i = 0; i < W * H; i++) {
    if (grid[i] === UNKNOWN) return 1;
  }
  return 0;
}

function cluesOfLine(cells) {
  const out = [];
  let run = 0;
  for (let i = 0; i < cells.length; i++) {
    if (cells[i] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function sameClue(a, b) {
  if (a.length !== b.length) return false;
  for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
  return true;
}

function verifyGrid(grid, W, H, rowClues, colClues) {
  const line = new Int8Array(Math.max(W, H));
  for (let r = 0; r < H; r++) {
    for (let c = 0; c < W; c++) line[c] = grid[r * W + c];
    if (!sameClue(cluesOfLine(line.subarray(0, W)), rowClues[r])) return false;
  }
  for (let c = 0; c < W; c++) {
    for (let r = 0; r < H; r++) line[r] = grid[r * W + c];
    if (!sameClue(cluesOfLine(line.subarray(0, H)), colClues[c])) return false;
  }
  return true;
}

// Depth-first search over line placements. `state` carries the node budget.
// On success the solution is left in `grid`. Returns true on success.
function search(grid, W, H, rowClues, colClues, state) {
  const counts = new Float64Array(H + W);
  const st = propagate(grid, W, H, rowClues, colClues, counts);
  if (st === -1) return false;
  if (st === 0) return verifyGrid(grid, W, H, rowClues, colClues);
  state.nodes++;
  if (state.nodes > state.nodeBudget) {
    state.exhausted = true;
    return false;
  }

  // Pick the line with the fewest consistent placements (> 1), using the
  // counts propagate just computed (fresh except possibly stale-high for a
  // line that fixed its own cells — safe for a heuristic choice).
  let bestIsRow = true;
  let bestIdx = 0;
  let bestCount = Infinity;
  for (let r = 0; r < H; r++) {
    let hasUnknown = false;
    for (let c = 0; c < W; c++) {
      if (grid[r * W + c] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (!hasUnknown) continue;
    if (counts[r] < bestCount) {
      bestCount = counts[r];
      bestIsRow = true;
      bestIdx = r;
    }
  }
  for (let c = 0; c < W; c++) {
    let hasUnknown = false;
    for (let r = 0; r < H; r++) {
      if (grid[r * W + c] === UNKNOWN) {
        hasUnknown = true;
        break;
      }
    }
    if (!hasUnknown) continue;
    if (counts[H + c] < bestCount) {
      bestCount = counts[H + c];
      bestIsRow = false;
      bestIdx = c;
    }
  }
  if (bestCount === Infinity) return false;

  const len = bestIsRow ? W : H;
  const clue = bestIsRow ? rowClues[bestIdx] : colClues[bestIdx];
  const knownLine = new Int8Array(len);
  if (bestIsRow) {
    for (let c = 0; c < W; c++) knownLine[c] = grid[bestIdx * W + c];
  } else {
    for (let r = 0; r < H; r++) knownLine[r] = grid[r * W + bestIdx];
  }

  if (bestCount <= MAX_PLACEMENTS_TO_BRANCH) {
    const placements = [];
    enumeratePlacements(clue, knownLine, placements);
    if (placements.length === 0) return false;
    for (const p of placements) {
      const g2 = grid.slice();
      if (bestIsRow) {
        for (let c = 0; c < W; c++) g2[bestIdx * W + c] = p[c];
      } else {
        for (let r = 0; r < H; r++) g2[r * W + bestIdx] = p[r];
      }
      if (search(g2, W, H, rowClues, colClues, state)) {
        grid.set(g2);
        return true;
      }
      if (state.exhausted) return false;
    }
    return false;
  }

  // Too many placements: branch on one unknown cell of the line instead.
  let cell = -1;
  for (let i = 0; i < len; i++) {
    if (knownLine[i] === UNKNOWN) {
      cell = i;
      break;
    }
  }
  if (cell < 0) return false;
  for (const value of [FILLED, EMPTY]) {
    const g2 = grid.slice();
    if (bestIsRow) g2[bestIdx * W + cell] = value;
    else g2[cell * W + bestIdx] = value;
    if (search(g2, W, H, rowClues, colClues, state)) {
      grid.set(g2);
      return true;
    }
    if (state.exhausted) return false;
  }
  return false;
}

// ---- Belief propagation over the row/column placement factors ----

// Scratch buffers for the weighted line DP, sized for the puzzle's largest line.
// Reused across calls: lineMessages is called sequentially, never nested.
function makeLineScratch(maxN, maxM) {
  return {
    pre1: new Float64Array(maxN + 1),
    pref: new Float64Array((maxN + 1) * (maxM + 1)),
    suff: new Float64Array((maxN + 1) * (maxM + 1)),
    blockProd: new Float64Array(maxM * (maxN + 1)),
    msg0: new Float64Array(maxN),
    msg1: new Float64Array(maxN),
  };
}

// Factor-to-cell messages for one line. `p1` is the incoming message per cell
// (probability filled, from the cell's other factor); fixed cells are passed as
// exactly 0 or 1 and are clamped inside to keep products finite. Writes the
// unnormalised (empty, filled) message per cell into S.msg0 / S.msg1.
function lineMessages(clue, p1in, S) {
  const n = p1in.length;
  const m = clue.length;
  const W = m + 1;
  const { pre1, pref, suff, blockProd, msg0, msg1 } = S;
  // Clamped copy of the incoming messages, kept in S.p1buf.
  const p = S.p1buf;
  for (let i = 0; i < n; i++) {
    const v = p1in[i];
    p[i] = v < BP_CLAMP ? BP_CLAMP : v > 1 - BP_CLAMP ? 1 - BP_CLAMP : v;
  }
  pre1[0] = 1;
  for (let i = 0; i < n; i++) pre1[i + 1] = pre1[i] * p[i];
  for (let j = 0; j < m; j++) {
    const L = clue[j];
    const base = j * (n + 1);
    for (let s = 0; s + L <= n; s++) {
      if (pre1[s] > 0) blockProd[base + s] = pre1[s + L] / pre1[s];
      else {
        let pr = 1;
        for (let k = s; k < s + L; k++) pr *= p[k];
        blockProd[base + s] = pr;
      }
    }
  }
  pref.fill(0, 0, (n + 1) * W);
  suff.fill(0, 0, (n + 1) * W);
  pref[0] = 1;
  for (let i = 0; i <= n; i++) {
    for (let b = 0; b <= m; b++) {
      const c = pref[i * W + b];
      if (c === 0) continue;
      if (i >= n) continue;
      pref[(i + 1) * W + b] += c * (1 - p[i]);
      if (b < m) {
        const L = clue[b];
        if (i + L <= n) {
          if (i + L === n) pref[n * W + b + 1] += c * blockProd[b * (n + 1) + i];
          else {
            pref[(i + L + 1) * W + b + 1] +=
              c * blockProd[b * (n + 1) + i] * (1 - p[i + L]);
          }
        }
      }
    }
  }
  suff[n * W + m] = 1;
  for (let i = n; i >= 0; i--) {
    for (let b = m; b >= 0; b--) {
      if (i === n && b === m) continue;
      let v = 0;
      if (i < n) {
        v += suff[(i + 1) * W + b] * (1 - p[i]);
        if (b < m) {
          const L = clue[b];
          if (i + L <= n) {
            if (i + L === n) {
              if (b + 1 === m) v += blockProd[b * (n + 1) + i];
            } else {
              v +=
                suff[(i + L + 1) * W + b + 1] *
                blockProd[b * (n + 1) + i] *
                (1 - p[i + L]);
            }
          }
        }
      }
      suff[i * W + b] = v;
    }
  }
  for (let i = 0; i < n; i++) {
    let e = 0;
    for (let b = 0; b <= m; b++) e += pref[i * W + b] * suff[(i + 1) * W + b];
    for (let j = 0; j < m; j++) {
      const L = clue[j];
      const s = i - L;
      if (s < 0) continue;
      e += pref[s * W + j] * blockProd[j * (n + 1) + s] * suff[(i + 1) * W + j + 1];
    }
    let f = 0;
    for (let j = 0; j < m; j++) {
      const L = clue[j];
      const sMin = Math.max(0, i - L + 1);
      const sMax = Math.min(i, n - L);
      for (let s = sMin; s <= sMax; s++) {
        const bpExcl = blockProd[j * (n + 1) + s] / p[i];
        const end = s + L;
        if (end === n) {
          if (j + 1 === m) f += pref[s * W + j] * bpExcl;
        } else {
          f += pref[s * W + j] * bpExcl * (1 - p[end]) * suff[(end + 1) * W + j + 1];
        }
      }
    }
    msg0[i] = e;
    msg1[i] = f;
  }
}

// Run `iters` BP iterations, warm-started from ctx messages. Writes the belief
// (probability filled) for every cell into ctx.belief. Fixed cells get 0/1.
function runBP(puzzle, grid, ctx, iters) {
  const { W, H, rowClues, colClues } = puzzle;
  const N = W * H;
  const { mRow, mCol, newRow, newCol, belief, p1row, p1col, scratch } = ctx;
  for (let it = 0; it < iters; it++) {
    for (let r = 0; r < H; r++) {
      for (let c = 0; c < W; c++) {
        p1row[c] =
          grid[r * W + c] !== UNKNOWN ? (grid[r * W + c] === FILLED ? 1 : 0) : mCol[r * W + c];
      }
      lineMessages(rowClues[r], p1row, scratch);
      for (let c = 0; c < W; c++) {
        if (grid[r * W + c] !== UNKNOWN) {
          newRow[r * W + c] = grid[r * W + c] === FILLED ? 1 : 0;
          continue;
        }
        const s = scratch.msg0[c] + scratch.msg1[c];
        newRow[r * W + c] = s > 0 ? scratch.msg1[c] / s : 0.5;
      }
    }
    for (let c = 0; c < W; c++) {
      for (let r = 0; r < H; r++) {
        p1col[r] =
          grid[r * W + c] !== UNKNOWN ? (grid[r * W + c] === FILLED ? 1 : 0) : mRow[r * W + c];
      }
      lineMessages(colClues[c], p1col, scratch);
      for (let r = 0; r < H; r++) {
        if (grid[r * W + c] !== UNKNOWN) {
          newCol[r * W + c] = grid[r * W + c] === FILLED ? 1 : 0;
          continue;
        }
        const s = scratch.msg0[r] + scratch.msg1[r];
        newCol[r * W + c] = s > 0 ? scratch.msg1[r] / s : 0.5;
      }
    }
    for (let i = 0; i < N; i++) {
      mRow[i] = 0.5 * mRow[i] + 0.5 * newRow[i];
      mCol[i] = 0.5 * mCol[i] + 0.5 * newCol[i];
    }
  }
  for (let i = 0; i < N; i++) {
    if (grid[i] !== UNKNOWN) {
      belief[i] = grid[i] === FILLED ? 1 : 0;
      continue;
    }
    const a = mRow[i];
    const b = mCol[i];
    belief[i] = (a * b) / (a * b + (1 - a) * (1 - b) + 1e-300);
  }
}

function countUnknown(grid) {
  let n = 0;
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) n++;
  return n;
}

function solvePuzzle(puzzle) {
  const { W, H, rowClues, colClues } = puzzle;
  const N = W * H;
  const grid = new Int8Array(N).fill(UNKNOWN);
  if (propagate(grid, W, H, rowClues, colClues) === 0) {
    if (verifyGrid(grid, W, H, rowClues, colClues)) return grid;
  }
  // BP context, allocated once per puzzle and reused across rounds.
  let maxN = Math.max(W, H);
  let maxM = 0;
  for (const c of rowClues) maxM = Math.max(maxM, c.length);
  for (const c of colClues) maxM = Math.max(maxM, c.length);
  const scratch = makeLineScratch(maxN, maxM);
  scratch.p1buf = new Float64Array(maxN);
  const ctx = {
    mRow: new Float64Array(N).fill(0.5),
    mCol: new Float64Array(N).fill(0.5),
    newRow: new Float64Array(N),
    newCol: new Float64Array(N),
    belief: new Float64Array(N),
    p1row: new Float64Array(W),
    p1col: new Float64Array(H),
    scratch,
  };
  // Checkpoint at the first moment the unknown count drops to the retry band,
  // for a second attempt with smaller batches if the exact tail search fails.
  let checkpoint = null;
  const decimateWithCheckpoint = (batchCap, maxRounds) => {
    const { W: w, H: h, rowClues: rc, colClues: cc } = puzzle;
    let firstRound = true;
    for (let round = 0; round < maxRounds; round++) {
      const unk = countUnknown(grid);
      if (unk === 0) return true;
      if (unk <= TAIL_UNKNOWNS) return false;
      if (checkpoint === null && unk <= 300) {
        checkpoint = {
          grid: grid.slice(),
          mRow: ctx.mRow.slice(),
          mCol: ctx.mCol.slice(),
        };
      }
      runBP(puzzle, grid, ctx, firstRound ? BP_ITERS_FIRST : BP_ITERS_WARM);
      firstRound = false;
      const cand = [];
      for (let i = 0; i < N; i++) {
        if (grid[i] !== UNKNOWN) continue;
        cand.push([Math.abs(ctx.belief[i] - 0.5), i, ctx.belief[i]]);
      }
      cand.sort((x, y) => y[0] - x[0] || x[1] - y[1]);
      let batchSize = 0;
      for (const [ext] of cand) {
        if (ext > 0.49) batchSize++;
      }
      batchSize = Math.min(batchSize, batchCap);
      if (batchSize === 0) batchSize = 1;
      let applied = false;
      while (batchSize >= 1 && !applied) {
        const g2 = grid.slice();
        for (let k = 0; k < batchSize; k++) {
          const [, i, bel] = cand[k];
          g2[i] = bel > 0.5 ? FILLED : EMPTY;
        }
        if (propagate(g2, w, h, rc, cc) !== -1) {
          grid.set(g2);
          applied = true;
        } else {
          batchSize = Math.floor(batchSize / 2);
        }
      }
      if (!applied) {
        const [, i, bel] = cand[0];
        const g2 = grid.slice();
        g2[i] = bel > 0.5 ? EMPTY : FILLED;
        if (propagate(g2, w, h, rc, cc) !== -1) grid.set(g2);
        else return false;
      }
    }
    return countUnknown(grid) === 0;
  };

  decimateWithCheckpoint(BATCH_CAP, DECIMATE_MAX_ROUNDS);
  if (countUnknown(grid) === 0 && verifyGrid(grid, W, H, rowClues, colClues)) {
    return grid;
  }
  // Exact tail search on the reduced problem.
  const state = { nodes: 0, nodeBudget: TAIL_NODE_BUDGET, exhausted: false };
  if (search(grid, W, H, rowClues, colClues, state)) {
    if (verifyGrid(grid, W, H, rowClues, colClues)) return grid;
  }
  // Retry from the checkpoint with smaller batches, then search again.
  if (checkpoint !== null) {
    grid.set(checkpoint.grid);
    ctx.mRow.set(checkpoint.mRow);
    ctx.mCol.set(checkpoint.mCol);
    checkpoint = null;
    decimateWithCheckpoint(RETRY_BATCH_CAP, DECIMATE_MAX_ROUNDS);
    if (countUnknown(grid) === 0 && verifyGrid(grid, W, H, rowClues, colClues)) {
      return grid;
    }
    const state2 = { nodes: 0, nodeBudget: TAIL_NODE_BUDGET, exhausted: false };
    if (search(grid, W, H, rowClues, colClues, state2)) {
      if (verifyGrid(grid, W, H, rowClues, colClues)) return grid;
    }
  }
  // Fallback: best propagated grid, unknowns written as empty. Always answered.
  const g2 = new Int8Array(N).fill(UNKNOWN);
  propagate(g2, W, H, rowClues, colClues);
  for (let i = 0; i < N; i++) if (g2[i] === UNKNOWN) g2[i] = EMPTY;
  return g2;
}

function parsePuzzle(text) {
  const lines = text
    .trim()
    .split('\n')
    .map((l) => l.trim())
    .filter((l) => l.length > 0);
  const [W, H] = lines[0].split(/\s+/).map(Number);
  const parseClue = (s) => {
    const nums = s.split(/\s+/).map(Number);
    if (nums.length === 1 && nums[0] === 0) return [];
    return nums;
  };
  const rowClues = [];
  const colClues = [];
  for (let r = 0; r < H; r++) rowClues.push(parseClue(lines[1 + r]));
  for (let c = 0; c < W; c++) colClues.push(parseClue(lines[1 + H + c]));
  return { W, H, rowClues, colClues };
}

function main() {
  const inputDir = process.env.MAKEFUN_INPUT_DIR || '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR || '/output';
  const ids = readdirSync(inputDir)
    .filter((d) => /^i\d{3}$/.test(d))
    .sort();
  for (const id of ids) {
    const text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    const puzzle = parsePuzzle(text);
    const grid = solvePuzzle(puzzle);
    const rows = [];
    for (let r = 0; r < puzzle.H; r++) {
      let row = '';
      for (let c = 0; c < puzzle.W; c++) {
        row += grid[r * puzzle.W + c] === FILLED ? '#' : '.';
      }
      rows.push(row);
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), rows.join('\n') + '\n');
  }
}

main();
