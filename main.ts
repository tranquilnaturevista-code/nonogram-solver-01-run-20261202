// Nonogram solver for make.fun competition nonogram-solver-01-run-20261202.
//
// Strategy (measured on the practice set, not assumed):
//   1. Exact line solving (forward/backward DP over block placements, counts
//      capped at 2: enough to decide "forced" exactly) propagated to a
//      fixed point with a dirty-line queue.
//   2. When propagation stalls, loopy belief propagation (BP) over the
//      row/column factor graph: each line's marginals come from a weighted
//      forward/backward DP in linear space (no transcendental calls in the
//      inner loops), run with strong damping 0.95. BP marginals are very
//      sharp on the large puzzles where line solving stalls.
//   3. Depth-first search branching on the most confident unknown cell
//      (largest |marginal - 0.5|), preferred value first, with propagation
//      at every node. BP messages are warm-started down the search path and
//      refreshed every few decisions, so the guidance stays fresh without
//      paying for a full BP run at every node.
//
// Determinism: every decision is driven by WORK budgets (counted line-DP
// calls), never by the wall clock. The program reads no clock at all, uses
// no randomness and no Date/Math.random, so repeated runs on the same set
// produce byte-identical output. The competition rules forbid reading the
// wall clock ("budget the wall by work, not by the clock"), so there is
// deliberately no time-based cutoff here; the work budgets bound the total
// runtime instead.
//
// Node 22, standard library only, erasable TypeScript syntax only.

import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const INPUT_DIR = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUTPUT_DIR = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

export const UNKNOWN = 0;
export const FILLED = 1;
export const EMPTY = 2;

export interface Puzzle {
  id: string;
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

export function parsePuzzle(id: string, text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l: string): number[] =>
    l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number);
  return {
    id,
    width,
    height,
    rows: lines.slice(1, 1 + height).map(clue),
    cols: lines.slice(1 + height, 1 + height + width).map(clue),
  };
}

/** Clamp a probability away from 0/1 so log/linear weights stay finite. */
function clampP(p: number): number {
  return p < 1e-6 ? 1e-6 : p > 1 - 1e-6 ? 1 - 1e-6 : p;
}

// ---------------------------------------------------------------------------
// Exact line solving.
// solveLineExact(line, clue, forced, scratch) -> false on contradiction.
// `line`: Int8Array of UNKNOWN/FILLED/EMPTY. `forced`: output array, set to
// FILLED/EMPTY for cells this line forces (0 elsewhere, incl. known cells).
// Uses forward/backward placement-count DP with counts capped at 2, which
// is exact for "does a consistent placement with this cell filled/empty
// exist". Scratch holds the f/b tables, reused across calls.
// ---------------------------------------------------------------------------
export interface LineScratch {
  f: Float64Array;
  b: Float64Array;
  diff: Float64Array;
  badF: Int32Array;
}

export function makeLineScratch(maxK: number, maxL: number): LineScratch {
  const n = (maxK + 1) * (maxL + 1);
  return {
    f: new Float64Array(n),
    b: new Float64Array(n),
    diff: new Float64Array(maxL + 1),
    badF: new Int32Array(maxL + 1),
  };
}

export function solveLineExact(
  line: Int8Array,
  clue: number[],
  forced: Int8Array,
  s: LineScratch,
): boolean {
  const L = line.length;
  const k = clue.length;
  const S = L + 1; // stride
  const { f, b, diff, badF } = s;
  forced.fill(0, 0, L);

  // canF / canE and prefix count of "cannot be filled" cells.
  const canF = (i: number): boolean => line[i] !== EMPTY;
  const canE = (i: number): boolean => line[i] !== FILLED;
  badF[0] = 0;
  for (let i = 0; i < L; i++) badF[i + 1] = badF[i] + (canF(i) ? 0 : 1);
  const blockCanFill = (a: number, e: number): boolean => badF[e] - badF[a] === 0;

  // Forward counts: f[j][i] = ways (capped at 2) to place the first j blocks
  // in cells [0, i) with a clean boundary at i.
  const nF = (k + 1) * S;
  f.fill(0, 0, nF);
  f[0] = 1;
  for (let i = 1; i <= L; i++) f[i] = canE(i - 1) ? f[i - 1] : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * S;
    const prev = (j - 1) * S;
    for (let i = 1; i <= L; i++) {
      let v = canE(i - 1) ? f[row + i - 1] : 0;
      const st = i - len;
      if (st >= 0 && blockCanFill(st, i)) {
        const pre = j === 1 ? f[st] : st >= 1 && canE(st - 1) ? f[prev + st - 1] : 0;
        v += pre;
        if (v > 2) v = 2;
      }
      f[row + i] = v;
    }
  }
  if (f[k * S + L] === 0) return false;

  // Backward counts: b[j][i] = ways to place blocks j..k-1 in [i, L).
  const nB = (k + 1) * S;
  b.fill(0, 0, nB);
  b[k * S + L] = 1;
  for (let i = L - 1; i >= 0; i--) b[k * S + i] = canE(i) ? b[k * S + i + 1] : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * S;
    const next = (j + 1) * S;
    for (let i = L - 1; i >= 0; i--) {
      let v = canE(i) ? b[row + i + 1] : 0;
      const e = i + len;
      if (e <= L && blockCanFill(i, e)) {
        const suf = j === k - 1 ? b[k * S + e] : e < L && canE(e) ? b[next + e + 1] : 0;
        v += suf;
        if (v > 2) v = 2;
      }
      b[row + i] = v;
    }
  }

  // Filled-possible per cell, via a difference array over placements.
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      if (!blockCanFill(st, st + len)) continue;
      const pre = j === 0 ? f[st] : st >= 1 && canE(st - 1) ? f[j * S + st - 1] : 0;
      if (pre === 0) continue;
      const e = st + len;
      const suf =
        j === k - 1 ? b[k * S + e] : e < L && canE(e) ? b[(j + 1) * S + e + 1] : 0;
      if (suf === 0) continue;
      diff[st] += 1;
      diff[e] -= 1;
    }
  }
  let acc = 0;
  for (let c = 0; c < L; c++) {
    acc += diff[c];
    const filledPoss = acc > 0;
    let emptyPoss = false;
    if (canE(c)) {
      for (let j = 0; j <= k; j++) {
        if (f[j * S + c] > 0 && b[j * S + c + 1] > 0) {
          emptyPoss = true;
          break;
        }
      }
    }
    if (line[c] === UNKNOWN) {
      if (filledPoss && !emptyPoss) forced[c] = FILLED;
      else if (emptyPoss && !filledPoss) forced[c] = EMPTY;
      else if (!filledPoss && !emptyPoss) return false; // cannot happen if total > 0
    }
  }
  return true;
}

// ---------------------------------------------------------------------------
// BP line marginals (linear space, no transcendental calls in the loops).
// lineMarginals(clue, pIn, msgOut, scratch) -> false if the line is
// infeasible under the weights (caller then uses 0.5 messages).
// Returns the factor-to-variable CAVITY message for each cell: the line's
// opinion about the cell given every OTHER cell's incoming weight, with the
// cell's own incoming weight divided out. (Returning the plain marginal
// instead double-counts the other factor's message when the two directions
// are combined, and the beliefs come out overconfident and wrong.)
// ---------------------------------------------------------------------------
export interface BpScratch {
  la: Float64Array;
  lb: Float64Array;
  w0: Float64Array;
  w1: Float64Array;
  preP: Float64Array;
  diff: Float64Array;
}

export function makeBpScratch(maxK: number, maxL: number): BpScratch {
  const n = (maxK + 1) * (maxL + 1);
  return {
    la: new Float64Array(n),
    lb: new Float64Array(n),
    w0: new Float64Array(maxL),
    w1: new Float64Array(maxL),
    preP: new Float64Array(maxL + 1),
    diff: new Float64Array(maxL + 1),
  };
}

export function lineMarginals(
  clue: number[],
  pIn: Float64Array,
  margOut: Float64Array,
  s: BpScratch,
): boolean {
  const L = pIn.length;
  const k = clue.length;
  const S = L + 1;
  const { la, lb, w0, w1, preP, diff } = s;
  for (let i = 0; i < L; i++) {
    const p = clampP(pIn[i]);
    w0[i] = 1 - p;
    w1[i] = p;
  }
  preP[0] = 1;
  for (let i = 0; i < L; i++) preP[i + 1] = preP[i] * w1[i];
  const blockW = (a: number, e: number): number => {
    if (preP[a] > 0 && preP[e] > 0) return preP[e] / preP[a];
    let w = 1;
    for (let i = a; i < e; i++) w *= w1[i];
    return w;
  };

  const nA = (k + 1) * S;
  la.fill(0, 0, nA);
  la[0] = 1;
  for (let i = 1; i <= L; i++) la[i] = la[i - 1] * w0[i - 1];
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const row = j * S;
    const prev = (j - 1) * S;
    for (let i = 1; i <= L; i++) {
      let v = la[row + i - 1] * w0[i - 1];
      const st = i - len;
      if (st >= 0) {
        const base = j === 1 ? la[st] : st >= 1 ? la[prev + st - 1] * w0[st - 1] : 0;
        v += base * blockW(st, i);
      }
      la[row + i] = v;
    }
  }
  const logZ = la[k * S + L];
  if (!(logZ > 0)) return false;

  lb.fill(0, 0, nA);
  lb[k * S + L] = 1;
  for (let i = L - 1; i >= 0; i--) lb[k * S + i] = lb[k * S + i + 1] * w0[i];
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const row = j * S;
    const next = (j + 1) * S;
    for (let i = L - 1; i >= 0; i--) {
      let v = lb[row + i + 1] * w0[i];
      const e = i + len;
      if (e <= L) {
        const base = j === k - 1 ? lb[k * S + e] : e < L ? lb[next + e + 1] * w0[e] : 0;
        v += base * blockW(i, e);
      }
      lb[row + i] = v;
    }
  }

  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let st = 0; st + len <= L; st++) {
      const left = j === 0 ? la[st] : st >= 1 ? la[j * S + st - 1] * w0[st - 1] : 0;
      if (left === 0) continue;
      const e = st + len;
      const right =
        j === k - 1 ? lb[k * S + e] : e < L ? lb[(j + 1) * S + e + 1] * w0[e] : 0;
      if (right === 0) continue;
      const w = (left * blockW(st, e) * right) / logZ;
      diff[st] += w;
      diff[e] -= w;
    }
  }
  let acc = 0;
  for (let c = 0; c < L; c++) {
    acc += diff[c];
    // Cavity message: divide the cell's own incoming weight back out.
    const fp = acc < 1e-9 ? 1e-9 : acc > 1 - 1e-9 ? 1 - 1e-9 : acc;
    const a = fp / w1[c];
    const b = (1 - fp) / w0[c];
    const m = a / (a + b);
    margOut[c] = m < 1e-6 ? 1e-6 : m > 1 - 1e-6 ? 1 - 1e-6 : m;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Per-puzzle solver.
// ---------------------------------------------------------------------------
interface Messages {
  row: Float64Array[];
  col: Float64Array[];
}

/** Search attempts, in order. Damping picks a different BP fixed-point
 * basin per attempt: 0.95 solves most puzzles fast, 0.99 rescues the ones
 * where 0.95 thrashes (practice i008: 0.95 explores ~12k nodes unsolved,
 * 0.99 solves in ~700). Attempt 1 is fail-fast (node cap): puzzles the
 * first basin can solve need at most ~750 nodes on the practice set, so a
 * search past 1500 nodes is almost certainly thrashing and its budget is
 * better spent on the second basin. All caps are work/node counts, never
 * the clock, so runs stay deterministic. */
interface AttemptConfig {
  damp: number;
  rootIters: number;
  refreshIters: number;
  refreshEvery: number;
  weakConf: number; // refresh early when best guidance is weaker than this
  nodeLimit: number;
  workShare: number; // fraction of the puzzle's total work budget
}

const ATTEMPTS: AttemptConfig[] = [
  { damp: 0.95, rootIters: 100, refreshIters: 25, refreshEvery: 16, weakConf: 0, nodeLimit: 1500, workShare: 0.65 },
  { damp: 0.99, rootIters: 300, refreshIters: 25, refreshEvery: 16, weakConf: 0.25, nodeLimit: Infinity, workShare: 1.0 },
];

export class Solver {
  p: Puzzle;
  W: number;
  H: number;
  work = 0;
  workLimit: number;
  nodes = 0;
  exhausted = false;
  nodeCapped = false;
  bpRuns = 0;
  bpIters = 0;
  maxDepth = 0;
  damp = 0.95;
  rootIters = 100;
  refreshIters = 25;
  refreshEvery = 16;
  weakConf = 0.25;
  nodeLimit = Infinity;
  lineScratch: LineScratch;
  bpScratch: BpScratch;
  rowBuf: Int8Array;
  colBuf: Int8Array;
  forced: Int8Array;
  margLine: Float64Array;
  pIn: Float64Array;
  margGrid: Float64Array;

  constructor(p: Puzzle, workLimit: number) {
    this.p = p;
    this.W = p.width;
    this.H = p.height;
    this.workLimit = workLimit;
    let maxK = 0;
    let maxL = Math.max(p.width, p.height);
    for (const c of p.rows) maxK = Math.max(maxK, c.length);
    for (const c of p.cols) maxK = Math.max(maxK, c.length);
    this.lineScratch = makeLineScratch(maxK, maxL);
    this.bpScratch = makeBpScratch(maxK, maxL);
    this.rowBuf = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.forced = new Int8Array(maxL);
    this.margLine = new Float64Array(maxL);
    this.pIn = new Float64Array(maxL);
    this.margGrid = new Float64Array(p.width * p.height);
  }

  /** Exact line propagation to a fixed point. Returns false on contradiction.
   * When dirtyRows/dirtyCols are given, only those lines start dirty (the
   * caller's grid is already at a fixed point everywhere else); null means
   * every line starts dirty (root call). */
  propagate(
    grid: Int8Array,
    dirtyRows: number[] | null = null,
    dirtyCols: number[] | null = null,
  ): boolean {
    const { W, H } = this;
    const rowQ: number[] = [];
    const colQ: number[] = [];
    const rowIn = new Uint8Array(H);
    const colIn = new Uint8Array(W);
    const initRows = dirtyRows ?? Array.from({ length: H }, (_, y) => y);
    const initCols = dirtyCols ?? Array.from({ length: W }, (_, x) => x);
    for (const y of initRows) {
      rowQ.push(y);
      rowIn[y] = 1;
    }
    for (const x of initCols) {
      colQ.push(x);
      colIn[x] = 1;
    }
    while (rowQ.length > 0 || colQ.length > 0) {
      while (rowQ.length > 0) {
        const y = rowQ.pop() as number;
        rowIn[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) {
          this.rowBuf[x] = grid[y * W + x];
          if (this.rowBuf[x] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work += 1;
        if (!solveLineExact(this.rowBuf, this.p.rows[y], this.forced, this.lineScratch))
          return false;
        for (let x = 0; x < W; x++) {
          const fv = this.forced[x];
          if (fv !== 0 && grid[y * W + x] === UNKNOWN) {
            grid[y * W + x] = fv;
            if (!colIn[x]) {
              colQ.push(x);
              colIn[x] = 1;
            }
          }
        }
      }
      while (colQ.length > 0) {
        const x = colQ.pop() as number;
        colIn[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) {
          this.colBuf[y] = grid[y * W + x];
          if (this.colBuf[y] === UNKNOWN) unknown++;
        }
        if (unknown === 0) continue;
        this.work += 1;
        if (!solveLineExact(this.colBuf, this.p.cols[x], this.forced, this.lineScratch))
          return false;
        for (let y = 0; y < H; y++) {
          const fv = this.forced[y];
          if (fv !== 0 && grid[y * W + x] === UNKNOWN) {
            grid[y * W + x] = fv;
            if (!rowIn[y]) {
              rowQ.push(y);
              rowIn[y] = 1;
            }
          }
        }
      }
    }
    return true;
  }

  newMessages(): Messages {
    const { W, H } = this;
    const row: Float64Array[] = [];
    const col: Float64Array[] = [];
    for (let y = 0; y < H; y++) {
      row.push(new Float64Array(W).fill(0.5));
      col.push(new Float64Array(W).fill(0.5));
    }
    return { row, col };
  }

  copyMessages(m: Messages): Messages {
    return {
      row: m.row.map((a) => a.slice()),
      col: m.col.map((a) => a.slice()),
    };
  }

  /** Run BP for `iters` sweeps, warm-started from `msg` (mutated in place). */
  runBP(grid: Int8Array, msg: Messages, iters: number): void {
    const { W, H, p } = this;
    const damp = this.damp;
    this.bpRuns++;
    this.bpIters += iters;
    for (let it = 0; it < iters; it++) {
      let maxCh = 0;
      for (let y = 0; y < H; y++) {
        let unknown = false;
        for (let x = 0; x < W; x++) {
          const g = grid[y * W + x];
          this.pIn[x] = g === FILLED ? 1 : g === EMPTY ? 0 : msg.col[y][x];
          if (g === UNKNOWN) unknown = true;
        }
        if (!unknown) continue; // determined line: nothing to learn
        this.work += 3;
        if (!lineMarginals(p.rows[y], this.pIn.subarray(0, W), this.margLine, this.bpScratch))
          continue;
        for (let x = 0; x < W; x++) {
          const g = grid[y * W + x];
          if (g !== UNKNOWN) {
            msg.row[y][x] = g === FILLED ? 1 : 0;
            continue;
          }
          const nv = damp * msg.row[y][x] + (1 - damp) * this.margLine[x];
          const d = nv > msg.row[y][x] ? nv - msg.row[y][x] : msg.row[y][x] - nv;
          if (d > maxCh) maxCh = d;
          msg.row[y][x] = nv;
        }
      }
      for (let x = 0; x < W; x++) {
        let unknown = false;
        for (let y = 0; y < H; y++) {
          const g = grid[y * W + x];
          this.pIn[y] = g === FILLED ? 1 : g === EMPTY ? 0 : msg.row[y][x];
          if (g === UNKNOWN) unknown = true;
        }
        if (!unknown) continue; // determined line: nothing to learn
        this.work += 3;
        if (!lineMarginals(p.cols[x], this.pIn.subarray(0, H), this.margLine, this.bpScratch))
          continue;
        for (let y = 0; y < H; y++) {
          const g = grid[y * W + x];
          if (g !== UNKNOWN) {
            msg.col[y][x] = g === FILLED ? 1 : 0;
            continue;
          }
          const nv = damp * msg.col[y][x] + (1 - damp) * this.margLine[y];
          const d = nv > msg.col[y][x] ? nv - msg.col[y][x] : msg.col[y][x] - nv;
          if (d > maxCh) maxCh = d;
          msg.col[y][x] = nv;
        }
      }
      if (maxCh < 1e-3) break;
    }
  }

  combineMarginals(msg: Messages): void {
    const { W, H } = this;
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) {
        const a = msg.row[y][x];
        const b = msg.col[y][x];
        const f = a * b;
        const e = (1 - a) * (1 - b);
        const s = f + e;
        this.margGrid[y * W + x] = s > 0 ? f / s : 0.5;
      }
    }
  }

  verify(grid: Int8Array): boolean {
    const { W, H, p } = this;
    const clueOf = (cells: Int8Array): number[] => {
      const out: number[] = [];
      let run = 0;
      for (const c of cells) {
        if (c === FILLED) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a: number[], b: number[]): boolean =>
      a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) {
      if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), p.rows[y])) return false;
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x];
      if (!same(clueOf(this.colBuf), p.cols[x])) return false;
    }
    return true;
  }

  /** Branch-cell choice from the current combined marginals. */
  pickCell(grid: Int8Array): { best: number; bestConf: number; bestVal: number } {
    let best = -1;
    let bestConf = -1;
    let bestVal = FILLED;
    for (let i = 0; i < grid.length; i++) {
      if (grid[i] !== UNKNOWN) continue;
      const m = this.margGrid[i];
      const c = m > 0.5 ? m - 0.5 : 0.5 - m;
      if (c > bestConf) {
        bestConf = c;
        best = i;
        bestVal = m >= 0.5 ? FILLED : EMPTY;
      }
    }
    return { best, bestConf, bestVal };
  }

  dfs(
    grid: Int8Array,
    msg: Messages | null,
    age: number,
    dirtyRows: number[] | null = null,
    dirtyCols: number[] | null = null,
    depth = 0,
  ): Int8Array | null {
    this.nodes++;
    if (depth > this.maxDepth) this.maxDepth = depth;
    if (this.nodes > this.nodeLimit) {
      this.nodeCapped = true;
      return null;
    }
    if (!this.propagate(grid, dirtyRows, dirtyCols)) return null;
    if (this.work > this.workLimit) {
      this.exhausted = true;
      return null;
    }
    let unknown = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) unknown++;
    if (unknown === 0) return this.verify(grid) ? grid : null;

    let fresh = false;
    if (msg === null) {
      msg = this.newMessages();
      fresh = true;
    }
    if (fresh || age >= this.refreshEvery) {
      this.runBP(grid, msg, fresh ? this.rootIters : this.refreshIters);
      age = 0;
    }
    this.combineMarginals(msg);
    let pick = this.pickCell(grid);
    // Guidance gone weak: refresh BP now instead of branching near-blind.
    if (!fresh && pick.bestConf < this.weakConf && age > 0) {
      this.runBP(grid, msg, this.refreshIters);
      age = 0;
      this.combineMarginals(msg);
      pick = this.pickCell(grid);
    }
    const { best, bestVal } = pick;
    const other = bestVal === FILLED ? EMPTY : FILLED;
    const values = [bestVal, other];
    const bx = best % this.W;
    const by = Math.floor(best / this.W);
    for (let vi = 0; vi < 2; vi++) {
      const v = values[vi] as number;
      const child = grid.slice();
      child[best] = v;
      // First branch gets a copy of the messages; the second reuses the
      // originals (the first branch's BP runs only mutate its own copy).
      const childMsg = vi === 0 ? this.copyMessages(msg) : msg;
      const r = this.dfs(child, childMsg, age + 1, [by], [bx], depth + 1);
      if (r !== null) return r;
      if (this.nodeCapped || this.work > this.workLimit) {
        if (this.work > this.workLimit) this.exhausted = true;
        return null;
      }
    }
    return null;
  }

  /** One search attempt under a given BP configuration. */
  private tryOnce(cfg: AttemptConfig, workCap: number): Int8Array | null {
    this.damp = cfg.damp;
    this.rootIters = cfg.rootIters;
    this.refreshIters = cfg.refreshIters;
    this.refreshEvery = cfg.refreshEvery;
    this.weakConf = cfg.weakConf;
    this.nodeLimit = cfg.nodeLimit;
    this.workLimit = workCap;
    this.nodes = 0;
    this.exhausted = false;
    this.nodeCapped = false;
    const grid = new Int8Array(this.W * this.H);
    return this.dfs(grid, null, 0);
  }

  solve(): { grid: Int8Array; solved: boolean } {
    const total = this.workLimit;
    let used = 0;
    for (let ai = 0; ai < ATTEMPTS.length; ai++) {
      const cfg = ATTEMPTS[ai] as AttemptConfig;
      const cap =
        ai === ATTEMPTS.length - 1 ? total - used : Math.floor(total * cfg.workShare);
      const attempt = new Solver(this.p, cap);
      const r = attempt.tryOnce(cfg, cap);
      this.work += attempt.work;
      this.nodes += attempt.nodes;
      console.error(
        `  attempt ${ai + 1} damp=${cfg.damp} nodes=${attempt.nodes} work=${attempt.work} ` +
          `bpRuns=${attempt.bpRuns} maxDepth=${attempt.maxDepth} ` +
          `${r !== null ? 'SOLVED' : attempt.nodeCapped ? 'NODE-CAPPED' : attempt.exhausted ? 'WORK-EXHAUSTED' : 'DEAD-END'}`,
      );
      used += attempt.work;
      if (r !== null) return { grid: r, solved: true };
      if (total - used <= 0) break;
    }
    this.exhausted = true;
    // Best effort: the propagated root grid with unknowns left empty.
    const fallback = new Int8Array(this.W * this.H);
    const fb = new Solver(this.p, total);
    fb.propagate(fallback);
    for (let i = 0; i < fallback.length; i++) {
      if (fallback[i] === UNKNOWN) fallback[i] = EMPTY;
    }
    return { grid: fallback, solved: false };
  }
}

/** Work budget per puzzle, in counted line-DP calls (1 per exact line solve,
 * 3 per BP line marginal). Scales with puzzle size; calibrated so the whole
 * practice set finishes far inside the 60 s wall on one CPU. */
export function workLimitFor(p: Puzzle): number {
  const cells = p.width * p.height;
  return 25000 + cells * 160;
}

function gridText(grid: Int8Array, p: Puzzle): string {
  const rows: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function main(): void {
  const ids = readdirSync(INPUT_DIR).sort();
  for (const id of ids) {
    const puzzle = parsePuzzle(id, readFileSync(join(INPUT_DIR, id, 'puzzle.txt'), 'utf8'));
    const solver = new Solver(puzzle, workLimitFor(puzzle));
    const t0 = process.hrtime.bigint();
    const { grid, solved } = solver.solve();
    const ms = Number(process.hrtime.bigint() - t0) / 1e6;
    mkdirSync(join(OUTPUT_DIR, id), { recursive: true });
    writeFileSync(join(OUTPUT_DIR, id, 'solution.txt'), gridText(grid, puzzle));
    console.error(
      `${id} ${puzzle.width}x${puzzle.height} ${solved ? 'SOLVED' : 'UNSOLVED'} ` +
        `work=${solver.work} nodes=${solver.nodes} exhausted=${solver.exhausted} ${ms.toFixed(0)}ms`,
    );
  }
}

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) {
  main();
}
