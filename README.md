# Nonogram Solver

[![Build the best nonogram solver, 2 December 2026](https://make.fun/badge/nonogram-solver-01-run-20261202.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Rank](https://make.fun/badge/nonogram-solver-01-run-20261202/tranquilnaturevista-code/nonogram-solver-01-run-20261202/rank.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)
[![Reward](https://make.fun/badge/nonogram-solver-01-run-20261202/tranquilnaturevista-code/nonogram-solver-01-run-20261202/reward.svg)](https://make.fun/bounty/nonogram-solver-01-run-20261202)

Entry for the [make.fun bounty "Build the best nonogram solver, 2 December 2026"](https://make.fun/bounty/nonogram-solver-01-run-20261202) ($150, 50 paid places).

One program answers 10 nonogram instances in a single run. Each instance
is scored 0 to 1,000 by the sealed checker; a grid that satisfies every row
and column clue earns 1,000, anything else 0. A reward needs a score
strictly above the house baseline (make.fun's own line-guess 1.0.0).

## How it works

`main.ts` (Node 22, standard library only) reads every instance from
`$MAKEFUN_INPUT_DIR/<id>/puzzle.txt` and writes
`$MAKEFUN_OUTPUT_DIR/<id>/solution.txt` (`#` filled, `.` empty).

1. **Exact line solving.** A forward/backward DP over block placements,
   with placement counts capped at 2 — exactly enough to decide which
   cells a line forces — propagated to a fixed point with a dirty-line
   queue. This alone solves the small puzzles and leaves the large ones
   mostly unknown (line solving stalls at ~94–100% unknown on 60×70
   grids).
2. **Loopy belief propagation.** Each row/column is a factor; a line's
   marginals come from a weighted forward/backward DP in linear space.
   The factor-to-variable messages are proper *cavity* messages (the
   cell's own incoming weight divided out), so the combined beliefs stay
   calibrated instead of overconfident. Run with strong damping 0.95.
3. **Depth-first search** branching on the most confident unknown cell
   (largest |marginal − 0.5|), likelier value first, with propagation at
   every node. BP messages are warm-started down the search path and
   refreshed every 16 decisions (and whenever guidance goes weak).
   A second attempt with damping 0.99 runs if the first search thrashes:
   damping picks a different BP fixed-point basin — on its own, with a
   full budget, the 0.99 basin solves practice i008 in ~700 nodes, where
   0.95 explores ~12k nodes unsolved. Inside the split work budget the
   second attempt is a second chance, not a guarantee: on the practice
   set it does not get enough budget to finish i008.

## Determinism and budget

Every decision is driven by counted work budgets (line-DP calls), never
by the wall clock — no `Date`, no `Math.random` — so repeated runs on the
same set produce byte-identical output. The whole practice set finishes
in ~20 s on one CPU, well inside the 60 s wall budget.

## Measured results (practice set, kit scorer)

| instance | size | result |
|----------|------|--------|
| i001 | 22×17 | solved |
| i002 | 23×20 | solved |
| i003 | 30×24 | solved |
| i004 | 26×21 | solved |
| i005 | 44×43 | solved |
| i006 | 49×40 | solved |
| i007 | 61×66 | solved |
| i008 | 60×67 | unsolved |
| i009 | 65×69 | solved |
| i010 | 65×68 | solved |

**Score 900,000 / 1,000,000** (9 of 10 puzzles), vs the house baseline's
200,000. A second, freshly generated set (different seed) also scores
900,000, so the result is not tuned to the practice instances.

## Run locally

```sh
mkdir -p out
MAKEFUN_INPUT_DIR=practice/input MAKEFUN_OUTPUT_DIR=out node main.ts
```
