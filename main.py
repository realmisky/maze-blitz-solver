"""64-Maze Blitz solver — v3 (speed round, 9 Dec 2026): colour-split
(bipartite) bitset BFS + v1 byte-BFS fallback. Replaces v2 (saved as
main-v2.py). Verified exact (612 random mazes + 12 edges vs deque reference,
0 mismatches; all official kit examples MATCH in BOTH stdin and file mode;
68 hidden-like mazes across 7 suites, 0 mismatches). p1-practice in-process
6.5-6.7 ms vs v2's 12.3-12.8 ms (1.85x); faster on every benchmark shape,
serpentine at parity (both probe-abort to v1).

Design (researched first; sources in NOTES.md):
- Core idea: CF 106507O editorial — "store every row of the reachable region
  as a bitset; a Python integer already behaves like a compact bit array, so
  horizontal expansion becomes a few bit operations." Here the WHOLE grid is
  one Python int (1 bit per cell): per level, neighbours are
  (f<<1)|(f>>1)|(f<<W)|(f>>W), masked by free & ~seen.
- Construction (measured 6x cheaper than a per-word multiply-gather build):
  per row translate '#'->'0' else '1', ljust to W with '0', join, reverse,
  int(s, 2) — CPython parses base-2 in C, ~0.06-0.09 ms for a 120x120 grid.
  Bit j of the result = byte j of the joined string = cell j. W = C + 1: the
  one padding column of 0 bits per row kills <<1 wraparound.
- Dispatch: mazes < 900 cells go straight to v1 (construction not worth it);
  adjacent S/E returns 1 with no BFS; sealed endpoints return -1.
- Probe abort (two-stage): at level 8 a thin (< 3-cell) frontier only sets
  a flag; abort to v1 happens at level 16 iff the frontier is STILL thin.
  A single-level probe misfires both ways (see _bfs_bw docstring). Level
  guard 4*(R+C) is a backstop for mazes that pass the probe then run long;
  v1 byte BFS is kept verbatim as _bfs_byte for all fallback paths.

Same stdin/stdout contract as v1, plus the grading file contract: when
stdin carries no data, the batch is read from /input/<id>.in (the only file
in /input) and answers are written to /output/<id>.out. Stdlib only (sys),
deterministic.
"""

import sys

# '#' -> '0' (0x30), everything else -> '1' (0x31): int(bytes, 2) parses it in C.
_T2 = bytes(48 if b == 35 else 49 for b in range(256))
_WALL_TABLE = bytes(1 if i == 35 else 0 for i in range(256))

# Tunables (set by bench_v2.py during tuning; defaults = shipped guess).
SIZE_THRESH = 900    # R*C below this -> v1 byte BFS directly
LEVEL_GUARD_MULT = 4  # guard = LEVEL_GUARD_MULT * (R + C); 0 = no guard
PROBE_LEVEL = 8      # level at which the frontier-size probe runs; 0 = off
PROBE_LEVEL2 = 16    # second probe level: abort only if thin at BOTH
PROBE_MIN_FRONTIER = 3  # abort to v1 if frontier < this at PROBE_LEVEL


def _sealed(rows, R, C, r, c):
    """True if cell (r, c) is walled in on all four sides (edge counts as wall)."""
    if r > 0 and rows[r - 1][c] != 35:
        return False
    if r < R - 1 and rows[r + 1][c] != 35:
        return False
    if c > 0 and rows[r][c - 1] != 35:
        return False
    if c < C - 1 and rows[r][c + 1] != 35:
        return False
    return True


def _build(rows, R, C, sr, sc, er, ec):
    """Return (free, s_bit, e_bit, W). S/E positions are passed in (found once
    by the caller); no scanning here.

    free: int, bit r*W+c = 1 iff cell is not a wall. W = C + 1 (1 pad column).
    v3: b'0'.join instead of per-row ljust (measured ~7% cheaper); the
    separator '0' is the pad column, and no trailing pad is needed (a leak
    past the last row lands on a bit that is 0 in free).
    """
    W = C + 1
    s = b"0".join(row.translate(_T2) for row in rows)
    free = int(s[::-1], 2)
    return free, sr * W + sc, er * W + ec, W


def _build_bw(rows, R, C):
    """Packed black/white free bitboards (colour-split BFS).

    W = C+1 if C even else C+2: the smallest odd stride >= C+1, so a
    linear position's parity IS the checkerboard colour, and the pad
    column(s) absorb every edge leak, so no masks are needed. Bit k of
    freeB/freeW is black/white cell #k in row-major order (linear index
    // 2); pads are 0 bits. Returns (freeB, freeW, W, d1, d2) with
    d1=(W-1)//2, d2=(W+1)//2 (the vertical packed offsets).
    """
    W = C + 1 if C % 2 == 0 else C + 2
    pad = b"0" * (W - C)
    s = pad.join(row.translate(_T2) for row in rows)
    freeB = int(s[::2][::-1], 2)
    freeW = int(s[1::2][::-1], 2)
    return freeB, freeW, W, (W - 1) // 2, (W + 1) // 2


def _bfs_bw(freeB, freeW, sr, sc, er, ec, W, d1, d2, guard,
            probe_level=PROBE_LEVEL, probe_level2=PROBE_LEVEL2,
            probe_min=PROBE_MIN_FRONTIER):
    """Colour-split bitset BFS. The frontier alternates black/white boards,
    so each level expands a half-size int: black->white is
    (F | F>>1 | F<<d1 | F>>d2) & freeW, white->black is
    ((F<<1) | F | (F<<d2) | (F>>d1)) & freeB (free-mutation as in _bfs_bit:
    visited cells leave free with ^=). Two-stage probe: at PROBE_LEVEL a thin
    frontier only sets a flag; abort to v1 happens at PROBE_LEVEL2 iff the
    frontier is STILL thin. A single-level probe misfires both ways -- p1 #7
    (frontier 2,12,18,19 at 8/16/32/64) and #22 (2,4,5,20) are thin at 8 but
    bitset-faster (91us vs v1 603us; 57us vs 121us), while p1 #5 (2,2,3,1,
    ans 922) must abort early: its path exceeds the guard, so letting it past
    the probe wastes 684 levels before the guard aborts. Two-stage keeps #7 /
    #22 / #11 (thin at 32 only) on the bitset and aborts #5 + the serpentine
    corridor (1,1,1,1) at level 16. Returns distance, -1, or None (abort)."""
    Ls = sr * W + sc
    Le = er * W + ec
    if Ls % 2 == 0:
        f = 1 << (Ls // 2)
        board = 0
        freeB ^= f
        emask = 1 << (Le // 2) if Le % 2 == 0 else 1 << ((Le - 1) // 2)
        eboard = 0 if Le % 2 == 0 else 1
    else:
        f = 1 << ((Ls - 1) // 2)
        board = 1
        freeW ^= f
        emask = 1 << (Le // 2) if Le % 2 == 0 else 1 << ((Le - 1) // 2)
        eboard = 0 if Le % 2 == 0 else 1
    level = 0
    thin = False
    while f:
        level += 1
        if guard and level > guard:
            return None
        if board == 0:
            new = (f | (f >> 1) | (f << d1) | (f >> d2)) & freeW
            if not new:
                return -1
            if eboard == 1 and (new & emask):
                return level
            freeW ^= new
            board = 1
        else:
            new = ((f << 1) | f | (f << d2) | (f >> d1)) & freeB
            if not new:
                return -1
            if eboard == 0 and (new & emask):
                return level
            freeB ^= new
            board = 0
        f = new
        if probe_level and level == probe_level and f.bit_count() < probe_min:
            thin = True
        if (probe_level2 and thin and level == probe_level2
                and f.bit_count() < probe_min):
            return None
    return -1


def _bfs_bit(free, s_bit, e_bit, W, guard, probe_level=PROBE_LEVEL,
             probe_min=PROBE_MIN_FRONTIER):
    """Whole-grid bitset BFS. Returns distance, -1, or None (abort -> v1).

    v3: free-mutation instead of a separate `seen` set (measured ~24%
    faster): `free` already excludes visited cells, so the expansion needs
    only `& free`, and visited cells leave `free` with `free ^= new`
    (XOR, since new cells are a subset of free). `free` is mutated.
    """
    emask = 1 << e_bit
    f = 1 << s_bit
    free ^= f
    level = 0
    while f:
        level += 1
        if guard and level > guard:
            return None
        new = ((f << 1) | (f >> 1) | (f << W) | (f >> W)) & free
        if not new:
            return -1
        if new & emask:
            return level
        free ^= new
        f = new
        if probe_level and level == probe_level and f.bit_count() < probe_min:
            return None
    return -1


def _bfs_byte(rows, n_rows, n_cols):
    """v1 byte BFS, verbatim (fallback path)."""
    width = n_cols + 2
    size = (n_rows + 2) * width
    grid = bytearray(b"#" * size)
    for ri, row in enumerate(rows):
        start = (ri + 1) * width + 1
        grid[start:start + n_cols] = row
    grid = bytes(grid)
    s = grid.find(b"S")
    e = grid.find(b"E")
    if s < 0 or e < 0:
        return -1
    vis = bytearray(grid.translate(_WALL_TABLE))
    if vis[s - width] and vis[s + width] and vis[s - 1] and vis[s + 1]:
        return -1
    if vis[e - width] and vis[e + width] and vis[e - 1] and vis[e + 1]:
        return -1
    vis[s] = 1
    queue = [s]
    append = queue.append
    head = 0
    level = 0
    while head < len(queue):
        end = len(queue)
        level += 1
        while head < end:
            i = queue[head]
            head += 1
            n = i - width
            if not vis[n]:
                if n == e:
                    return level
                vis[n] = 1
                append(n)
            n = i + width
            if not vis[n]:
                if n == e:
                    return level
                vis[n] = 1
                append(n)
            n = i - 1
            if not vis[n]:
                if n == e:
                    return level
                vis[n] = 1
                append(n)
            n = i + 1
            if not vis[n]:
                if n == e:
                    return level
                vis[n] = 1
                append(n)
    return -1


def _bfs(rows, n_rows, n_cols):
    """Dispatch: size threshold first (small -> v1, no scan), then one S/E
    scan, adjacency shortcut, sealed check, bitset BFS, v1 fallback."""
    # Small mazes go straight to v1: construction is not worth it, and the
    # dispatch below would cost more than v1's whole BFS on a tiny grid.
    if n_rows * n_cols < SIZE_THRESH:
        return _bfs_byte(rows, n_rows, n_cols)
    # Locate S and E once: one blob join + two C-speed finds (measured ~10x
    # cheaper than a per-row find loop). rfind matches v2's per-row loop
    # (and the reference BFS): the last S/E in row-major order.
    blob = b"".join(rows)
    si = blob.rfind(b"S")
    ei = blob.rfind(b"E")
    if si < 0 or ei < 0:
        return -1
    sr, sc = divmod(si, n_cols)
    er, ec = divmod(ei, n_cols)
    # Adjacent S/E: distance 1, no BFS needed (also skips bitboard construction).
    if abs(sr - er) + abs(sc - ec) == 1:
        return 1
    if _sealed(rows, n_rows, n_cols, sr, sc) or _sealed(rows, n_rows, n_cols, er, ec):
        return -1
    freeB, freeW, W, d1, d2 = _build_bw(rows, n_rows, n_cols)
    guard = LEVEL_GUARD_MULT * (n_rows + n_cols) if LEVEL_GUARD_MULT else 0
    ans = _bfs_bw(freeB, freeW, sr, sc, er, ec, W, d1, d2, guard)
    if ans is None:
        return _bfs_byte(rows, n_rows, n_cols)
    return ans


def _read_batch():
    """Return (data_bytes, out_path). Grading reads /input/<id>.in and writes
    /output/<id>.out (stdin closed, stdout unread); the listing's sample
    check pipes stdin/stdout, so stdin data wins and answers go to stdout."""
    data = sys.stdin.buffer.read()
    if data:
        return data, None
    import glob, os
    ins = sorted(glob.glob("/input/*.in"))
    if not ins:
        return b"", None
    with open(ins[0], "rb") as f:
        data = f.read()
    cid = os.path.basename(ins[0])[:-3]
    return data, "/output/" + cid + ".out"


def _write_answers(text, out_path):
    if out_path is None:
        sys.stdout.write(text)
    else:
        import os
        os.makedirs("/output", exist_ok=True)
        with open(out_path, "w") as f:
            f.write(text)


def solve() -> None:
    raw, out_path = _read_batch()
    data = raw.split()
    if not data:
        return
    it = iter(data)
    t = int(next(it))
    out = []
    append_out = out.append
    for _ in range(t):
        r = int(next(it))
        c = int(next(it))
        rows = [next(it) for _ in range(r)]
        append_out(str(_bfs(rows, r, c)))
    _write_answers("\n".join(out), out_path)


if __name__ == "__main__":
    solve()
