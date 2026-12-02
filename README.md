# Nonogram solver — propagation + belief propagation + backtracking search

One program, `main.ts` (Node 22, no dependencies, no network), that solves a
set of 10 nonogram puzzles in a single run.

## Why this design

On the practice set, exact line solving alone leaves almost every cell
unknown on the 40+ puzzles (e.g. i005: 1874 of 1892 cells), single-cell
cascades fix only a handful of cells, and probing fixes about 1 cell in 145 —
so any propagation-only search explodes. But the clues jointly determine the
grid: loopy belief propagation over the row/column placement factors gives
very confident marginals (on i001, all 366 cells with belief outside
[0.01, 0.99] agree with the verified solution). So this solver decimates: run
BP, fix the most confident cells, re-run BP, repeat — verifying exact line
feasibility after every batch — and finishes the small hard core that remains
with an exact backtracking search (line-branching with propagation).

## How it works

- **Exact line solving.** For each row and column, a forward/backward dynamic
  program over block placements computes which cells can be filled and which
  can be empty in *some* placement consistent with the cells already known
  (including the case where a block ends exactly at the cell before, making
  it a mandatory separator). Cells identical across all placements are fixed;
  propagation is work-queue based — only lines whose cells changed are
  re-solved — and placement counts are cached for the search.
- **Belief propagation.** Each row/column is a factor, uniform over its valid
  placements. Factor-to-cell messages are computed by a weighted placement DP
  (prefix/suffix weights, messages clamped to [1e-4, 1-1e-4]); messages are
  damped (0.5) and iterated a fixed number of times, warm-started across
  decimation rounds.
- **Decimation.** Each round fixes the most confident unknown cells (belief
  outside [0.01, 0.99], at most 400 per round), then runs exact propagation;
  a batch that contradicts is halved and retried, and a single most-confident
  cell that contradicts on its believed value is tried the other way. A
  checkpoint is kept for one retry with smaller batches.
- **Backtracking search.** The remaining hard core (at most 150 unknown cells)
  is finished by depth-first search over whole-line placements (fewest
  placements first), with propagation after each branch and a deterministic
  node budget.
- **Determinism.** Every budget is a work count (BP iterations, decimation
  rounds, search nodes, batch sizes) — never wall-clock time. No randomness,
  no clock reads. Two runs write byte-identical outputs.
- Every produced grid is verified against all row and column clues before it
  is written; if the search budget is exhausted, the best propagated grid
  (unknowns as empty) is written instead, so every instance is always
  answered in the stated format.

## Run

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=<kit>/practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```

`main.ts` also works as `node /bot/main.ts` with the default `/input` and
`/output` directories. Output: `/output/<id>/solution.txt`, one line per row,
`#` filled, `.` empty.

## Practice results (measured, kit scorer)

- **Score: 900,000** — solves i001–i007, i009, i010 (9 of 10); all 10
  instances answered. House baseline line-guess 1.0.0 scores 200,000 on the
  same practice set (solves only i001 and i003). i008 is not solved: belief
  propagation makes a confidently wrong fix there that exact search proves
  infeasible.
- **Wall time: 10.7 s** for the whole 10-puzzle set (limit 60 s).
- **Deterministic:** two runs produce byte-identical output trees (`diff -r`
  clean).
- **Generality:** on 20 freshly generated 60–70 puzzles (kit generator,
  tiers 6–9), 10 of 20 solved; the other 10 fail the same way as i008
  (a confidently wrong belief-propagation fix). Small and medium puzzles
  solve reliably.
- Repository size: 27,742 bytes (limit 1 MiB).

## Licence

MIT — see `LICENSE`.
