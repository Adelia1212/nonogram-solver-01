// Nonogram solver: exact DP line propagation + probing + DFS with
// line-placement branching. Search is capped by a WORK budget (line solves),
// never by the wall clock, so two runs are byte-identical.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0, FILLED = 1, EMPTY = 2;

function readPuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(' ').map(Number));
  return { width, height, rows: lines.slice(1, 1 + height).map(clue), cols: lines.slice(1 + height, 1 + height + width).map(clue) };
}
function gridText(p, grid) {
  const rows = [];
  for (let y = 0; y < p.height; y++) {
    let s = '';
    for (let x = 0; x < p.width; x++) s += grid[y * p.width + x] === 1 ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

// ---- exact DP line solve ----
function solveLine(line, clue, out) {
  const L = line.length, k = clue.length;
  const emptyBefore = new Int32Array(L + 1);
  const filledBefore = new Int32Array(L + 1);
  for (let i = 0; i < L; i++) {
    emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyBefore[b] - emptyBefore[a] === 0;
  const noFilled = (a, b) => filledBefore[b] - filledBefore[a] === 0;
  const W1 = L + 1;
  const fwd = new Uint8Array((k + 1) * W1);
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    for (let i = 1; i <= L; i++) {
      let ok = fwd[j * W1 + i - 1] === 1 && line[i - 1] !== FILLED;
      const s = i - len;
      if (!ok && s >= 0 && noEmpty(s, i)) {
        if (j === 1) ok = fwd[s] === 1;
        else ok = s >= 1 && line[s - 1] !== FILLED && fwd[(j - 1) * W1 + s - 1] === 1;
      }
      fwd[j * W1 + i] = ok ? 1 : 0;
    }
  }
  if (fwd[k * W1 + L] !== 1) return false;
  const W2 = L + 2;
  const bwd = new Uint8Array((k + 1) * W2);
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    for (let i = L - 1; i >= 0; i--) {
      let ok = line[i] !== FILLED && bwd[j * W2 + i + 1] === 1;
      const e = i + len;
      if (!ok && e <= L && noEmpty(i, e)) {
        if (j === k - 1) ok = bwd[k * W2 + e] === 1;
        else ok = e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      }
      bwd[j * W2 + i] = ok ? 1 : 0;
    }
  }
  const canEmpty = new Uint8Array(L);
  const fillMark = new Int32Array(L + 1);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] === 1 && bwd[j * W2 + c + 1] === 1) { canEmpty[c] = 1; break; }
    }
  }
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] === 1 : s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] === 1 : e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      fillMark[s]++; fillMark[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillMark[c];
    const f = run > 0, e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---- propagation with dirty tracking; returns {status, work} ----
function propagate(p, grid, rowDirty, colDirty, budget) {
  const { width: W, height: H, rows, cols } = p;
  const rowBuf = new Int8Array(W), rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H), colOut = new Int8Array(H);
  let work = 0;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unk = 0;
      for (let x = 0; x < W; x++) { rowBuf[x] = grid[y * W + x]; if (rowBuf[x] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
      for (let x = 0; x < W; x++) if (rowOut[x] !== rowBuf[x]) { grid[y * W + x] = rowOut[x]; colDirty[x] = 1; more = true; }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unk = 0;
      for (let y = 0; y < H; y++) { colBuf[y] = grid[y * W + x]; if (colBuf[y] === UNKNOWN) unk++; }
      if (unk === 0) continue;
      if (++work > budget) return { status: 'stuck', work };
      if (!solveLine(colBuf, cols[x], colOut)) return { status: 'contradiction', work };
      for (let y = 0; y < H; y++) if (colOut[y] !== colBuf[y]) { grid[y * W + x] = colOut[y]; rowDirty[y] = 1; more = true; }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work };
  // full grid: verify (a full line was skipped above)
  for (let y = 0; y < H; y++) {
    for (let x = 0; x < W; x++) rowBuf[x] = grid[y * W + x];
    if (!solveLine(rowBuf, rows[y], rowOut)) return { status: 'contradiction', work };
  }
  return { status: 'solved', work };
}

function allDirty(p) {
  return [new Uint8Array(p.height).fill(1), new Uint8Array(p.width).fill(1)];
}

// ---- probing: try each unknown cell both ways; budget in line solves ----
function probe(p, grid, budget) {
  let work = 0;
  const [dr0, dc0] = allDirty(p);
  let r = propagate(p, grid, dr0, dc0, budget);
  work += r.work;
  if (r.status !== 'stuck' || work > budget) return { status: r.status, work };
  const { width: W, height: H } = p;
  for (let moved = true; moved;) {
    moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      const y = (cell / W) | 0, x = cell % W;
      const trials = [];
      let solvedGrid = null, contraCount = 0;
      for (const v of [FILLED, EMPTY]) {
        const g = grid.slice(); g[cell] = v;
        const dr = new Uint8Array(H), dc = new Uint8Array(W);
        dr[y] = 1; dc[x] = 1;
        const tr = propagate(p, g, dr, dc, budget - work);
        work += tr.work;
        trials.push({ g, status: tr.status });
        if (tr.status === 'solved') { solvedGrid = g; break; }
        if (tr.status === 'contradiction') contraCount++;
      }
      if (solvedGrid) { grid.set(solvedGrid); return { status: 'solved', work }; }
      if (work > budget) return { status: 'stuck', work };
      const [a, b] = trials;
      if (a.status === 'contradiction' && b.status === 'contradiction') return { status: 'contradiction', work };
      let changed = false;
      if (a.status === 'contradiction') { grid.set(b.g); changed = true; }
      else if (b.status === 'contradiction') { grid.set(a.g); changed = true; }
      else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.g[i] !== UNKNOWN && a.g[i] === b.g[i]) { grid[i] = a.g[i]; changed = true; }
        }
        if (changed) {
          const [dr, dc] = allDirty(p);
          const rr = propagate(p, grid, dr, dc, budget - work);
          work += rr.work;
          if (rr.status !== 'stuck') return { status: rr.status, work };
        }
      }
      if (changed) moved = true;
      if (work > budget) return { status: 'stuck', work };
    }
  }
  return { status: 'stuck', work };
}

// ---- DFS: probe at every node, then branch on a cell (first unknown of the
// line with fewest unknowns), FILLED first. Work counted in line solves. ----
let nodes = 0;
let workTotal = 0;
let workLimit = 0;
function branchCell(p, grid) {
  const { width: W, height: H } = p;
  let best = -1, bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0, first = -1;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  for (let x = 0; x < W; x++) {
    let n = 0, first = -1;
    for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) { n++; if (first < 0) first = y * W + x; }
    if (n > 0 && n < bestCount) { bestCount = n; best = first; }
  }
  return best;
}
function dfs(p, grid) {
  nodes++;
  if (workTotal > workLimit) return null;
  const pr = probe(p, grid, workLimit - workTotal);
  workTotal += pr.work;
  if (pr.status === 'solved') return grid;
  if (pr.status === 'contradiction' || workTotal > workLimit) return null;
  const cell = branchCell(p, grid);
  if (cell < 0) return null;
  for (const v of [FILLED, EMPTY]) {
    const g = grid.slice(); g[cell] = v;
    const sol = dfs(p, g);
    if (sol) return sol;
    if (workTotal > workLimit) return null;
  }
  return null;
}

function solveOne(p, workBudget) {
  const grid = new Int8Array(p.width * p.height);
  nodes = 0; workTotal = 0; workLimit = workBudget;
  const sol = dfs(p, grid);
  return { grid: sol || grid, work: workTotal, nodes, solved: !!sol };
}

// Work budget per puzzle by size: big puzzles (side > 50) get a small budget —
// they do not solve at 500k either, and an uncapped budget blows the 60s wall
// for the whole set. Small puzzles keep the full budget.
function budgetFor(p) {
  return Math.max(p.width, p.height) > 50 ? 100000 : 500000;
}

// Global work cap across the whole set: even if several puzzles each burned
// their full budget, total work stays bounded, so the run stays well under
// the 60s wall on a slower 1-CPU container. Practice total is ~486k work.
const WORK_CAP = 800000;
let workSpent = 0;

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
for (const id of readdirSync(I).sort()) {
  const text = readFileSync(join(I, id, 'puzzle.txt'), 'utf8');
  const p = readPuzzle(text);
  const b = Math.max(0, Math.min(budgetFor(p), WORK_CAP - workSpent));
  const r = solveOne(p, b);
  workSpent += r.work;
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, r.grid));
}
