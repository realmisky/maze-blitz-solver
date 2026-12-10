"""64-Maze Blitz solver — v4 (10 Dec 2026): v3 + run-jump corridor fast path.

v3 (colour-split bitset BFS + v1 byte-BFS fallback) is kept verbatim. v4 adds
a run-jump corridor solver, tried ONLY when the bitset probe aborts (thin
frontier -> corridor-like), before falling back to the v1 byte BFS. In a
1-wide corridor the BFS frontier is a single cell for thousands of levels, so
the bitset BFS pays ~9 big-int ops/level to move one bit and the v1 byte BFS
pays ~4 Python neighbour checks/node; both are O(cells) in Python. The
run-jump skips whole straight runs: a horizontal run's extent comes from
C-level bytes.find/rfind, side branches from C-level translate+count on the
two adjacent row slices. A 120x120 serpentine (answer 7140) then costs ~120
run-jumps instead of ~7,140 cell steps: the corridor solver takes ~0.33 ms
vs v1's ~2.9 ms (~8.8x) on the fallback portion.

The corridor solver returns a distance, -1, or None (not a simple corridor;
caller falls back to v1). It is exact: 0 mismatches vs a deque reference BFS
on the 612-maze battery, gen_hidden.py suites and the official kit examples
(see NOTES-v4.md). Because it is only tried on the probe-abort path, shapes
where the bitset does not abort (perfect/braided/open/dense/rooms/cave/...)
never invoke it and are byte-identical to v3 (no regression by
construction). Trying it before the bitset build was measured and dropped:
it saved the ~1.2 ms build on corridors but cost ~285 us per perfect maze
(the walk runs ~200 jumps before hitting the first junction), a 0.83x
regression on f11-perfect. Short vertical runs (serpentine gaps, <= 4 cells)
are single-stepped, not jumped: a jump's side-opening check aborts on the
even rows a gap column crosses, but those openings are dead-end branches;
the neighbour computation + E-adjacency check handles the crossing
correctly. Long vertical runs (spirals) pay for the lazily built transpose.
Same stdin/stdout + file contract as v3. Stdlib only (sys), deterministic.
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

# --- v4 corridor fast path -------------------------------------------------
_OPEN1 = bytes(0 if b == 35 else 1 for b in range(256))  # '#'->0, else 1


def _open_offsets(s):
    """Offsets in bytes s where the byte is not '#'. All C-level."""
    t = s.translate(_OPEN1)
    n = t.count(1)
    if n == 0:
        return []
    out = []
    st = 0
    for _ in range(n):
        i = t.find(1, st)
        out.append(i)
        st = i + 1
    return out


def _corridor_solve(rows, R, C, sr, sc, er, ec):
    """Run-jump single-path corridor solver.

    Returns distance (>=1), -1 (unreachable), or None (not a simple corridor;
    caller must fall back). Preconditions: S and E exist, S != E.
    Loop invariant: after every jump the walk is at a run's far end, so the
    next move is always a turn -- the direction alternates H/V, and the cell
    we came from is always a side opening of the run about to be traversed
    (the "entry", excluded from the branch check). At S there is no entry.
    """
    r, c = sr, sc
    pr, pc = -1, -1
    dist = 0
    cols = None

    def get_cols():
        nonlocal cols
        if cols is None:
            blob = b"".join(rows)
            cols = [blob[i::C] for i in range(C)]
        return cols

    while True:
        if r == er and c == ec:
            return dist
        # E adjacent to the current cell: shortest path found (any other
        # route to E must leave here and come back, so it is longer).
        if abs(r - er) + abs(c - ec) == 1:
            return dist + 1
        # open neighbours of (r,c) excluding the cell we came from
        nbs = []
        if r > 0 and rows[r - 1][c] != 35 and (r - 1, c) != (pr, pc):
            nbs.append((r - 1, c))
        if r < R - 1 and rows[r + 1][c] != 35 and (r + 1, c) != (pr, pc):
            nbs.append((r + 1, c))
        if c > 0 and rows[r][c - 1] != 35 and (r, c - 1) != (pr, pc):
            nbs.append((r, c - 1))
        if c < C - 1 and rows[r][c + 1] != 35 and (r, c + 1) != (pr, pc):
            nbs.append((r, c + 1))
        if not nbs:
            return -1
        if len(nbs) > 1:
            return None
        nr, nc = nbs[0]
        if (nr, nc) == (er, ec):
            return dist + 1
        dr, dc = nr - r, nc - c
        if dc != 0:
            # ---- horizontal run in row r, from c toward dc
            row = rows[r]
            if dc == 1:
                ri = row.find(35, c)
                far = C - 1 if ri < 0 else ri - 1
                lo, hi = c, far
            else:
                li = row.rfind(35, 0, c)
                far = 0 if li < 0 else li + 1
                lo, hi = far, c
            # side openings along [lo,hi] (columns), from the rows above/below
            opens = []
            if r > 0:
                opens += [lo + o for o in _open_offsets(rows[r - 1][lo:hi + 1])]
            if r < R - 1:
                opens += [lo + o for o in _open_offsets(rows[r + 1][lo:hi + 1])]
            # drop the entry opening (the cell we came from, at column c)
            if pr != -1:
                try:
                    opens.remove(c)
                except ValueError:
                    pass
            # E inside this run?
            if er == r and lo <= ec <= hi:
                for oc in opens:
                    if dc == 1 and c < oc < ec:
                        return None
                    if dc == -1 and ec < oc < c:
                        return None
                return dist + abs(ec - c)
            if not opens:
                return -1
            if len(opens) > 1:
                return None
            if opens[0] != far:
                return None
            dist += abs(far - c)
            # previous cell is the one just before the far end (adjacent),
            # NOT the run's start: the loop must exclude it as a neighbour.
            pr, pc = r, far - dc
            r, c = r, far
            continue
        # ---- vertical run in column c, moving dr
        nxt_r = r + dr
        if not (0 <= nxt_r < R) or rows[nxt_r][c] == 35:
            return -1  # should not happen (neighbour was open)
        # Short vertical runs (serpentine gaps: <=4 cells) are single-stepped,
        # not jumped: a jump's side-opening check aborts on the even rows the
        # gap column crosses, but those openings are dead-end branches and
        # the neighbour computation + E-adjacency check handles the crossing
        # correctly. Only long runs (spirals) pay for the transpose.
        short = False
        for k in range(2, 5):
            rk = r + k * dr
            if not (0 <= rk < R) or rows[rk][c] == 35:
                short = True
                break
        if short:
            pr, pc = r, c
            r, c = nxt_r, c
            dist += 1
            continue
        col = get_cols()[c]
        if dr == 1:
            bi = col.find(35, r)
            far = R - 1 if bi < 0 else bi - 1
            lo, hi = r, far
        else:
            ti = col.rfind(35, 0, r)
            far = 0 if ti < 0 else ti + 1
            lo, hi = far, r
        opens = []
        if c > 0:
            opens += [lo + o for o in _open_offsets(get_cols()[c - 1][lo:hi + 1])]
        if c < C - 1:
            opens += [lo + o for o in _open_offsets(get_cols()[c + 1][lo:hi + 1])]
        if pr != -1:
            try:
                opens.remove(r)
            except ValueError:
                pass
        if ec == c and lo <= er <= hi:
            for orow in opens:
                if dr == 1 and r < orow < er:
                    return None
                if dr == -1 and er < orow < r:
                    return None
            return dist + abs(er - r)
        if not opens:
            return -1
        if len(opens) > 1:
            return None
        if opens[0] != far:
            return None
        dist += abs(far - r)
        pr, pc = far - dr, c
        r, c = far, c
        continue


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
    scan, adjacency shortcut, sealed check, bitset BFS, v4 corridor fast
    path (only on probe abort), v1 fallback."""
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
        # v4: probe aborted (thin frontier -> corridor-like). Try the
        # run-jump corridor solver before the v1 byte BFS: it solves 1-wide
        # serpentine/spiral mazes in ~0.3 ms vs v1's ~2.9 ms. None means
        # "not a simple corridor" -> v1 byte BFS as before. The corridor
        # solver is ONLY tried on this probe-abort path, so shapes where
        # the bitset does not abort (perfect/braided/open/dense/...) are
        # byte-identical to v3: no regression there by construction.
        corr = _corridor_solve(rows, n_rows, n_cols, sr, sc, er, ec)
        if corr is not None:
            return corr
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
