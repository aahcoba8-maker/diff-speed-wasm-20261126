// diff-wasm: a fast drop-in for makefun-diff 1.0.0, compiled to WebAssembly.
//
// The module answers one case (diff_utf8) or a whole cases.json file
// (run_all) with byte-identical output to makefun-diff 1.0.0, at a
// fraction of its CPU time. The algorithm, in outline:
//
//   1. tokenize each text into lines (split after every '\n'; a last line
//      without '\n' is a line too; the empty text has no lines);
//   2. keep the longest common prefix, then the longest common suffix;
//   3. split the middle at certified unique-line anchors: a line that
//      occurs exactly once in each middle slice, taken in their longest
//      increasing subsequence, kept only where it lies in a run of at
//      least three consecutive anchors on one diagonal (MIN_RUN = 3);
//   4. solve every segment between anchors with the exact Myers greedy
//      (furthest reach per diagonal, deletion wins ties, no edge
//      pruning, snakes followed to the end);
//   5. write the patch in makefun-diff's format (header, hunks with
//      three lines of context, deletions before insertions per run,
//      a bare last line written with a newline and a '%' line).
//
// Everything is deterministic: one fixed hash, one bump allocator that
// is reset per call, no randomness, no I/O, no cross-case state. The
// host (solve.js) owns all byte movement; this module only computes.
//
// SPDX-License-Identifier: MIT

#![no_std]
#![no_main]

use core::arch::wasm32::{memory_grow, memory_size};
use core::panic::PanicInfo;
use core::ptr;

// ---------------------------------------------------------------------------
// Panic: trap loudly. A trap is a test failure, never a silent wrong answer.
#[panic_handler]
fn panic(_info: &PanicInfo) -> ! {
    core::arch::wasm32::unreachable()
}

// ---------------------------------------------------------------------------
// Bump allocator over linear memory. The heap starts just above the
// memory the module was loaded with (statics + stack) and grows by
// whole pages as needed. `reset_heap` rewinds it; every exported call
// resets first, so no state survives from one case to the next.
static mut HEAP_PTR: usize = 0;
static mut HEAP_END: usize = 0;
static mut HEAP_BASE: usize = 0;

fn heap_base() -> usize {
    unsafe {
        if HEAP_BASE == 0 {
            let base = (memory_size(0) as usize) << 16;
            HEAP_BASE = base;
            HEAP_PTR = base;
            HEAP_END = base;
        }
        HEAP_BASE
    }
}

fn bump_alloc(size: usize, align: usize) -> *mut u8 {
    unsafe {
        if HEAP_PTR == 0 {
            // First use: start just above the loaded module.
            let base = heap_base();
            HEAP_PTR = base;
            HEAP_END = base;
        }
        let mut p = HEAP_PTR;
        let mask = align - 1;
        p = (p + mask) & !mask;
        let end = p.checked_add(size).expect("bump: size overflow");
        if end > HEAP_END {
            let need = end - HEAP_END;
            let pages = (need + 65535) >> 16;
            let prev = memory_grow(0, pages);
            if prev == usize::MAX {
                panic!("bump: out of memory");
            }
            HEAP_END += pages << 16;
        }
        HEAP_PTR = end;
        p as *mut u8
    }
}

/// Rewind the bump allocator. Called at the start of every export.
#[no_mangle]
pub extern "C" fn reset_heap() {
    unsafe {
        HEAP_PTR = heap_base();
    }
}

/// Bump-allocate `size` bytes for the host (inputs / outputs).
#[no_mangle]
pub extern "C" fn alloc(size: usize) -> *mut u8 {
    bump_alloc(size, 16)
}

// ---------------------------------------------------------------------------
// A tiny growable vector over the bump allocator. Old blocks leak until
// the next reset, which is fine: every vector here is local to one call.
struct BVec<T> {
    ptr: *mut T,
    len: usize,
    cap: usize,
}

impl<T: Copy> BVec<T> {
    fn new() -> Self {
        BVec { ptr: ptr::null_mut(), len: 0, cap: 0 }
    }

    fn with_capacity(cap: usize) -> Self {
        let mut v = BVec::new();
        if cap > 0 {
            v.ptr = bump_alloc(cap * core::mem::size_of::<T>(), core::mem::align_of::<T>()) as *mut T;
            v.cap = cap;
        }
        v
    }

    #[inline]
    fn len(&self) -> usize {
        self.len
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.len == 0
    }

    fn push(&mut self, v: T) {
        if self.len == self.cap {
            let ncap = if self.cap == 0 { 16 } else { self.cap * 2 };
            let nptr = bump_alloc(ncap * core::mem::size_of::<T>(), core::mem::align_of::<T>()) as *mut T;
            if self.len > 0 {
                unsafe { ptr::copy_nonoverlapping(self.ptr, nptr, self.len) };
            }
            self.ptr = nptr;
            self.cap = ncap;
        }
        unsafe { *self.ptr.add(self.len) = v };
        self.len += 1;
    }

    fn extend_from_slice(&mut self, s: &[T]) {
        for &x in s {
            self.push(x);
        }
    }

    fn as_slice(&self) -> &[T] {
        if self.len == 0 {
            &[]
        } else {
            unsafe { core::slice::from_raw_parts(self.ptr, self.len) }
        }
    }

    fn as_mut_slice(&mut self) -> &mut [T] {
        if self.len == 0 {
            &mut []
        } else {
            unsafe { core::slice::from_raw_parts_mut(self.ptr, self.len) }
        }
    }
}

impl BVec<u8> {
    fn push_str(&mut self, s: &str) {
        self.extend_from_slice(s.as_bytes());
    }

    fn push_u32(&mut self, mut n: u32) {
        // Decimal, no allocation.
        let mut buf = [0u8; 10];
        let mut i = 10;
        loop {
            i -= 1;
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        self.extend_from_slice(&buf[i..]);
    }

    fn push_u64(&mut self, mut n: u64) {
        // Decimal, no allocation.
        let mut buf = [0u8; 20];
        let mut i = 20;
        loop {
            i -= 1;
            buf[i] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        self.extend_from_slice(&buf[i..]);
    }
}

// ---------------------------------------------------------------------------
// Lines. A line is a byte range [start, end) of a text: it ends just
// after its '\n', except the last line, which may end without one.
// Two lines are equal when their bytes are equal, newline included.

/// Start offsets of a text's lines. `starts[i]` is line i's first byte;
/// line i ends at starts[i+1], or at text.len() for the last line.
fn tokenize(text: &[u8], starts: &mut BVec<u32>) {
    if text.is_empty() {
        return;
    }
    starts.push(0);
    for (i, &b) in text.iter().enumerate() {
        if b == b'\n' && i + 1 < text.len() {
            starts.push((i + 1) as u32);
        }
    }
}

#[inline]
fn line_range<'a>(text: &'a [u8], starts: &[u32], i: usize) -> &'a [u8] {
    let s = starts[i] as usize;
    let e = if i + 1 < starts.len() { starts[i + 1] as usize } else { text.len() };
    &text[s..e]
}

// ---------------------------------------------------------------------------
// Hashing (FxHash-style, fixed seed: deterministic across runs).

const HASH_SEED: u64 = 0x51_7c_c1_b7_27_22_0a_95;

fn hash_bytes(b: &[u8]) -> u64 {
    let mut h: u64 = 0;
    let mut chunks = b.chunks_exact(8);
    for c in &mut chunks {
        let w = u64::from_le_bytes(c.try_into().unwrap());
        h = (h.rotate_left(5) ^ w).wrapping_mul(HASH_SEED);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail: u64 = 0;
        let mut shift = 0u32;
        for &x in rem {
            tail |= (x as u64) << shift;
            shift += 8;
        }
        h = (h.rotate_left(5) ^ tail).wrapping_mul(HASH_SEED);
    }
    // Final avalanche: spread the high bits down.
    h ^= h >> 32;
    h = h.wrapping_mul(0xd6e8_feb8_6659_fd93);
    h ^= h >> 32;
    h
}

// ---------------------------------------------------------------------------
// Interning. One open-addressing table maps each distinct line of the
// two middle slices to its counts and first positions. A slot is
// verified by byte comparison, so a hash collision can never merge two
// different lines: correctness is exact, not probabilistic.

const EMPTY_HASH: u64 = u64::MAX;

#[derive(Clone, Copy)]
struct LineEntry {
    hash: u64,
    // First occurrence: which text (0 = old, 1 = new), start byte, length.
    src: u8,
    start: u32,
    len: u32,
    count_old: u32,
    count_new: u32,
    first_old: u32,
    first_new: u32,
    id: u32,
}

struct Interner<'a> {
    old_text: &'a [u8],
    new_text: &'a [u8],
    old_starts: &'a [u32],
    new_starts: &'a [u32],
    table: BVec<LineEntry>,
    mask: usize,
    next_id: u32,
    // id -> table slot, so an id's entry is found in O(1).
    id_to_slot: BVec<u32>,
    // Per-position line id for the old / new middle slices.
    old_ids: BVec<u32>,
    new_ids: BVec<u32>,
}

impl<'a> Interner<'a> {
    fn new(old_text: &'a [u8], new_text: &'a [u8], old_starts: &'a [u32], new_starts: &'a [u32]) -> Self {
        let total = old_starts.len() + new_starts.len();
        let mut cap = 1024usize;
        while cap < total.saturating_mul(2) {
            cap <<= 1;
        }
        let mut table = BVec::with_capacity(cap);
        for _ in 0..cap {
            table.push(LineEntry {
                hash: EMPTY_HASH,
                src: 0,
                start: 0,
                len: 0,
                count_old: 0,
                count_new: 0,
                first_old: 0,
                first_new: 0,
                id: 0,
            });
        }
        Interner {
            old_text,
            new_text,
            old_starts,
            new_starts,
            table,
            mask: cap - 1,
            next_id: 0,
            id_to_slot: BVec::new(),
            old_ids: BVec::new(),
            new_ids: BVec::new(),
        }
    }

    fn line_bytes(&self, src: u8, start: u32, len: u32) -> &[u8] {
        let text = if src == 0 { self.old_text } else { self.new_text };
        &text[start as usize..(start as usize + len as usize)]
    }

    /// Find the entry for a line, inserting it when new. Returns the
    /// table index. The caller updates counts / positions.
    fn intern(&mut self, src: u8, line: &[u8], start: u32) -> usize {
        let hash = hash_bytes(line);
        let mut slot = (hash as usize) & self.mask;
        loop {
            let e = self.table.as_slice()[slot];
            if e.hash == EMPTY_HASH {
                let id = self.next_id;
                self.next_id += 1;
                self.id_to_slot.push(slot as u32);
                self.table.as_mut_slice()[slot] = LineEntry {
                    hash,
                    src,
                    start,
                    len: line.len() as u32,
                    count_old: 0,
                    count_new: 0,
                    first_old: u32::MAX,
                    first_new: u32::MAX,
                    id,
                };
                return slot;
            }
            if e.hash == hash && self.line_bytes(e.src, e.start, e.len) == line {
                return slot;
            }
            slot = (slot + 1) & self.mask;
        }
    }

    /// Intern every line of both middle slices; fill old_ids / new_ids.
    fn build(&mut self, old_lo: usize, old_hi: usize, new_lo: usize, new_hi: usize) {
        for i in old_lo..old_hi {
            let line = line_range(self.old_text, self.old_starts, i);
            let slot = self.intern(0, line, self.old_starts[i]);
            let e = &mut self.table.as_mut_slice()[slot];
            if e.count_old == 0 {
                e.first_old = (i - old_lo) as u32;
            }
            e.count_old += 1;
            self.old_ids.push(e.id);
        }
        for j in new_lo..new_hi {
            let line = line_range(self.new_text, self.new_starts, j);
            let slot = self.intern(1, line, self.new_starts[j]);
            let e = &mut self.table.as_mut_slice()[slot];
            if e.count_new == 0 {
                e.first_new = (j - new_lo) as u32;
            }
            e.count_new += 1;
            self.new_ids.push(e.id);
        }
    }
}

// ---------------------------------------------------------------------------
// Anchors. A unique line (exactly once in each middle slice) is an
// anchor candidate. Their longest increasing subsequence, kept only
// where it runs at least MIN_RUN consecutive anchors on one diagonal,
// splits the middle into small segments. A run of fewer than MIN_RUN
// anchors can be a tie the greedy resolves the other way; runs of
// MIN_RUN or more never are (dropping one costs two edits each).

const MIN_RUN: usize = 3;

#[derive(Clone, Copy)]
struct Anchor {
    i: u32, // index in the old middle slice
    j: u32, // index in the new middle slice
}

/// Longest strictly increasing subsequence of the anchors' j values.
/// The anchors arrive in increasing i; returns the LIS as anchor
/// indices (increasing i and j). Standard patience with binary search.
fn lis(anchors: &[Anchor]) -> BVec<usize> {
    let mut tails: BVec<usize> = BVec::new(); // anchor indices, j increasing
    let mut prev: BVec<i32> = BVec::new(); // predecessor anchor index, -1 none
    for (idx, a) in anchors.iter().enumerate() {
        prev.push(-1);
        // Lower bound on tails by j (first tail with j >= a.j).
        let mut lo = 0usize;
        let mut hi = tails.len();
        while lo < hi {
            let mid = (lo + hi) / 2;
            if anchors[tails.as_slice()[mid]].j < a.j {
                lo = mid + 1;
            } else {
                hi = mid;
            }
        }
        if lo > 0 {
            prev.as_mut_slice()[idx] = tails.as_slice()[lo - 1] as i32;
        }
        if lo == tails.len() {
            tails.push(idx);
        } else {
            tails.as_mut_slice()[lo] = idx;
        }
    }
    // Reconstruct from the last tail.
    let mut out: BVec<usize> = BVec::new();
    if tails.is_empty() {
        return out;
    }
    let mut cur = tails.as_slice()[tails.len() - 1] as i32;
    // Reverse into a scratch vector, then reverse again.
    let mut rev: BVec<usize> = BVec::new();
    while cur >= 0 {
        rev.push(cur as usize);
        cur = prev.as_slice()[cur as usize];
    }
    for k in (0..rev.len()).rev() {
        out.push(rev.as_slice()[k]);
    }
    out
}

/// Keep only anchors in runs of >= MIN_RUN consecutive anchors on one
/// diagonal (each step i+1 and j+1). `lis_idx` holds LIS anchor indices.
fn certify(anchors: &[Anchor], lis_idx: &[usize]) -> BVec<Anchor> {
    let mut kept: BVec<Anchor> = BVec::new();
    let mut t = 0usize;
    while t < lis_idx.len() {
        let mut e = t + 1;
        while e < lis_idx.len() {
            let a = anchors[lis_idx[e - 1]];
            let b = anchors[lis_idx[e]];
            if b.i == a.i + 1 && b.j == a.j + 1 {
                e += 1;
            } else {
                break;
            }
        }
        if e - t >= MIN_RUN {
            for k in t..e {
                kept.push(anchors[lis_idx[k]]);
            }
        }
        t = e;
    }
    kept
}

// ---------------------------------------------------------------------------
// Edit runs. kind: 0 = keep, 1 = delete, 2 = insert.

const KEEP: u8 = 0;
const DEL: u8 = 1;
const INS: u8 = 2;

#[derive(Clone, Copy)]
struct Run {
    kind: u8,
    count: u32,
}

// ---------------------------------------------------------------------------
// Exact Myers greedy on interned line ids, following makefun-diff's
// rule: furthest reach per diagonal, deletion wins ties, no edge
// pruning, snakes followed to the end. V-history is kept triangular
// (row d at flat offset d*d, entries are x = old lines consumed, or
// NO_PATH) so the script can be backtracked exactly.

const NO_PATH: u16 = 0xFFFF;

fn myers(old_ids: &[u32], new_ids: &[u32], runs: &mut BVec<Run>) {
    let n = old_ids.len() as i32;
    let m = new_ids.len() as i32;
    if n == 0 && m == 0 {
        return;
    }
    // V-history: flat, row d at offset d*d, length 2d+1.
    let mut vh: BVec<u16> = BVec::new();
    // d = 0: the opening snake on diagonal 0.
    let mut x: i32 = 0;
    while x < n && x < m && old_ids[x as usize] == new_ids[x as usize] {
        x += 1;
    }
    vh.push(x as u16);
    let mut dist: i32 = 0;
    if x == n && x == m {
        push_keep(runs, x as u32);
        return;
    }
    // Forward search. Row d has 2d+1 slots (one per diagonal -d..d);
    // only the d+1 diagonals with k = d mod 2 are reachable, the rest
    // stay NO_PATH, so entries are written by slot, not pushed.
    let mut d: i32 = 1;
    let mut found = false;
    while d <= n + m {
        // Row d occupies flat[d*d .. d*d + 2d+1].
        let row_off = (d * d) as usize;
        for _ in 0..(2 * d + 1) {
            vh.push(NO_PATH);
        }
        let mut k: i32 = -d;
        while k <= d {
            let prev_off = ((d - 1) * (d - 1)) as usize;
            // Deletion candidate (from diagonal k-1). It exists only
            // when k-1 is a diagonal of row d-1, i.e. k >= 2-d.
            let mut x_del: i32 = -1;
            let mut del_ok = false;
            if k > -d + 1 {
                let v = vh.as_slice()[prev_off + (k - 1 + (d - 1)) as usize];
                if v != NO_PATH && (v as i32) < n {
                    x_del = v as i32 + 1;
                    del_ok = true;
                }
            }
            // Insertion candidate (from diagonal k+1). It exists only
            // when k+1 is a diagonal of row d-1, i.e. k <= d-2.
            let mut x_ins: i32 = -1;
            let mut ins_ok = false;
            if k < d - 1 {
                let v = vh.as_slice()[prev_off + (k + 1 + (d - 1)) as usize];
                if v != NO_PATH && (v as i32) <= m + k {
                    x_ins = v as i32;
                    ins_ok = true;
                }
            }
            let mut xv: u16 = NO_PATH;
            let mut done = false;
            if del_ok || ins_ok {
                let mut xx: i32;
                if del_ok && (!ins_ok || x_del >= x_ins) {
                    xx = x_del;
                } else {
                    xx = x_ins;
                }
                // Snake: follow equal lines to the end of the run.
                let mut y = xx - k;
                while xx < n && y < m && old_ids[xx as usize] == new_ids[y as usize] {
                    xx += 1;
                    y += 1;
                }
                xv = xx as u16;
                if xx == n && y == m {
                    done = true;
                }
            }
            vh.as_mut_slice()[row_off + (k + d) as usize] = xv;
            if done {
                found = true;
                dist = d;
                break;
            }
            k += 2;
        }
        if found {
            break;
        }
        d += 1;
    }
    if !found {
        panic!("myers: search ended without reaching both ends");
    }
    // Backtrack from (n, m) at distance dist.
    let mut rev: BVec<u8> = BVec::new(); // single ops, reversed order
    let mut x = n;
    let mut y = m;
    let mut dd = dist;
    while dd > 0 {
        let k = x - y;
        let prev_off = ((dd - 1) * (dd - 1)) as usize;
        let mut x_del: i32 = -1;
        let mut del_ok = false;
        if k > -dd + 1 {
            let v = vh.as_slice()[prev_off + (k - 1 + (dd - 1)) as usize];
            if v != NO_PATH && (v as i32) < n {
                x_del = v as i32 + 1;
                del_ok = true;
            }
        }
        let mut x_ins: i32 = -1;
        let mut ins_ok = false;
        if k < dd - 1 {
            let v = vh.as_slice()[prev_off + (k + 1 + (dd - 1)) as usize];
            if v != NO_PATH && (v as i32) <= m + k {
                x_ins = v as i32;
                ins_ok = true;
            }
        }
        let by_del = del_ok && (!ins_ok || x_del >= x_ins);
        let xs = if by_del { x_del } else { x_ins };
        let ys = xs - k;
        // The snake from (xs, ys) to (x, y) is kept lines.
        let mut s = x - xs;
        while s > 0 {
            rev.push(KEEP);
            s -= 1;
        }
        if by_del {
            rev.push(DEL);
            x = xs - 1;
            y = ys;
        } else {
            rev.push(INS);
            x = xs;
            y = ys - 1;
        }
        dd -= 1;
    }
    // The opening snake at d = 0.
    let mut s = x;
    while s > 0 {
        rev.push(KEEP);
        s -= 1;
    }
    // Reverse into runs, merging consecutive ops of one kind.
    let r = rev.as_slice();
    let mut i = r.len();
    while i > 0 {
        let kind = r[i - 1];
        let mut count: u32 = 0;
        while i > 0 && r[i - 1] == kind {
            count += 1;
            i -= 1;
        }
        runs.push(Run { kind, count });
    }
}

fn push_keep(runs: &mut BVec<Run>, count: u32) {
    if count > 0 {
        runs.push(Run { kind: KEEP, count });
    }
}

// ---------------------------------------------------------------------------
// The minimal edit distance alone, forward-only: the same greedy
// furthest-reach search as myers(), but keeping only the previous
// row, so it costs O(D) space and no history. The distance is
// tie-breaking independent; it is the true minimum the anchored
// split must match. Used to verify the anchor certification: if the
// segmented distance is larger, some certified anchor is not on an
// optimal path and the whole middle is solved unanchored instead.

fn myers_distance(old_ids: &[u32], new_ids: &[u32]) -> u32 {
    let n = old_ids.len() as i32;
    let m = new_ids.len() as i32;
    if n == 0 {
        return m as u32;
    }
    if m == 0 {
        return n as u32;
    }
    // d = 0: the opening snake.
    let mut x: i32 = 0;
    while x < n && x < m && old_ids[x as usize] == new_ids[x as usize] {
        x += 1;
    }
    if x == n && x == m {
        return 0;
    }
    // V rows, two at a time, indexed by k + off. Values are x, or -1.
    // k ranges over [-(n+m), n+m], so off = n+m and the width covers it.
    let width = (2 * (n + m) + 1) as usize;
    let mut prev: BVec<i32> = BVec::with_capacity(width);
    let mut cur: BVec<i32> = BVec::with_capacity(width);
    for _ in 0..width {
        prev.push(-1);
        cur.push(-1);
    }
    let off = (n + m) as usize;
    prev.as_mut_slice()[off] = x;
    let mut d: i32 = 1;
    while d <= n + m {
        // Hoist the row slices out of the k loop: the vectors do not
        // reallocate while searching, so these stay valid all round.
        let prev_row = prev.as_slice();
        let cur_row = cur.as_mut_slice();
        let mut k: i32 = -d;
        while k <= d {
            let idx = (k + off as i32) as usize;
            // Deletion candidate (from diagonal k-1).
            let mut x_del: i32 = -1;
            let mut del_ok = false;
            if k > -d + 1 {
                let v = prev_row[idx - 1];
                if v >= 0 && v < n {
                    x_del = v + 1;
                    del_ok = true;
                }
            }
            // Insertion candidate (from diagonal k+1).
            let mut x_ins: i32 = -1;
            let mut ins_ok = false;
            if k < d - 1 {
                let v = prev_row[idx + 1];
                if v >= 0 && v <= m + k {
                    x_ins = v;
                    ins_ok = true;
                }
            }
            if del_ok || ins_ok {
                let mut xx: i32;
                if del_ok && (!ins_ok || x_del >= x_ins) {
                    xx = x_del;
                } else {
                    xx = x_ins;
                }
                let mut y = xx - k;
                while xx < n && y < m && old_ids[xx as usize] == new_ids[y as usize] {
                    xx += 1;
                    y += 1;
                }
                cur_row[idx] = xx;
                if xx == n && y == m {
                    return d as u32;
                }
            } else {
                cur_row[idx] = -1;
            }
            k += 2;
        }
        // Swap rows; clear the new current row's used slots lazily by
        // overwriting them next round (every slot a round touches is
        // written, so no stale values survive).
        core::mem::swap(&mut prev, &mut cur);
        d += 1;
    }
    (n + m) as u32
}

// ---------------------------------------------------------------------------
// The patch writer. Runs are (kind, count) over the whole texts, in
// order; the writer tracks the old/new cursors itself, groups change
// runs, merges runs at most 2*CONTEXT kept lines apart into one hunk,
// and writes the header, hunk headers, and lines exactly as
// makefun-diff does.

const CONTEXT: u32 = 3;

#[derive(Clone, Copy)]
struct Change {
    o: u32, // old line index where the change starts
    p: u32, // new line index where the change starts
    dels: u32,
    ins: u32,
}

fn push_run(runs: &mut BVec<Run>, kind: u8, count: u32) {
    if count == 0 {
        return;
    }
    let n = runs.len();
    if n > 0 && runs.as_slice()[n - 1].kind == kind {
        runs.as_mut_slice()[n - 1].count += count;
    } else {
        runs.push(Run { kind, count });
    }
}

/// One line as the patch writes it: the op, the line, a newline, and
/// '%' on a line of its own when the line had no newline.
fn write_line(out: &mut BVec<u8>, op: u8, line: &[u8]) {
    out.push(op);
    out.extend_from_slice(line);
    if line.is_empty() || line[line.len() - 1] != b'\n' {
        out.push(b'\n');
        out.push_str("%\n");
    }
}

fn write_patch(
    old_text: &[u8],
    new_text: &[u8],
    old_starts: &[u32],
    new_starts: &[u32],
    runs: &[Run],
    out: &mut BVec<u8>,
) {
    let n = old_starts.len() as u32;
    let m = new_starts.len() as u32;
    // Group consecutive non-keep runs into changes.
    let mut changes: BVec<Change> = BVec::new();
    let mut o: u32 = 0;
    let mut p: u32 = 0;
    let mut deleted: u32 = 0;
    let mut inserted: u32 = 0;
    for r in runs {
        if r.kind == KEEP {
            o += r.count;
            p += r.count;
            continue;
        }
        let need_new = changes.is_empty()
            || {
                let c = changes.as_slice()[changes.len() - 1];
                c.o + c.dels != o || c.p + c.ins != p
            };
        if need_new {
            changes.push(Change { o, p, dels: 0, ins: 0 });
        }
        let last = changes.len() - 1;
        let c = &mut changes.as_mut_slice()[last];
        if r.kind == DEL {
            c.dels += r.count;
            o += r.count;
            deleted += r.count;
        } else {
            c.ins += r.count;
            p += r.count;
            inserted += r.count;
        }
    }
    // Merge changes into hunks (gap <= 2*CONTEXT kept lines shares one).
    // A hunk is a range of change indices [first, last].
    let mut hunks: BVec<(usize, usize)> = BVec::new();
    for (idx, c) in changes.as_slice().iter().enumerate() {
        if !hunks.is_empty() {
            let (f, l) = hunks.as_slice()[hunks.len() - 1];
            let prev = changes.as_slice()[l];
            if c.o - (prev.o + prev.dels) <= 2 * CONTEXT {
                let last = hunks.len() - 1;
                hunks.as_mut_slice()[last] = (f, idx);
                continue;
            }
        }
        hunks.push((idx, idx));
    }
    // Header.
    out.push_str("makefun-diff/1 old=");
    out.push_u32(n);
    out.push_str(" new=");
    out.push_u32(m);
    out.push_str(" hunks=");
    out.push_u32(hunks.len() as u32);
    out.push_str(" deleted=");
    out.push_u32(deleted);
    out.push_str(" inserted=");
    out.push_u32(inserted);
    out.push(b'\n');
    // Hunks.
    for (f, l) in hunks.as_slice() {
        let first = changes.as_slice()[*f];
        let last = changes.as_slice()[*l];
        let old_start = first.o.saturating_sub(CONTEXT);
        let new_start = first.p - (first.o - old_start);
        let after = CONTEXT.min(n - (last.o + last.dels));
        let old_end = last.o + last.dels + after;
        let new_end = last.p + last.ins + after;
        out.push(b'@');
        out.push(b' ');
        out.push_u32(old_start + 1);
        out.push(b' ');
        out.push_u32(old_end - old_start);
        out.push(b' ');
        out.push_u32(new_start + 1);
        out.push(b' ');
        out.push_u32(new_end - new_start);
        out.push(b'\n');
        let mut at = old_start;
        for ci in *f..=*l {
            let c = changes.as_slice()[ci];
            while at < c.o {
                write_line(out, b'=', line_range(old_text, old_starts, at as usize));
                at += 1;
            }
            for i in 0..c.dels {
                write_line(out, b'-', line_range(old_text, old_starts, (c.o + i) as usize));
            }
            for i in 0..c.ins {
                write_line(out, b'+', line_range(new_text, new_starts, (c.p + i) as usize));
            }
            at = c.o + c.dels;
        }
        while at < old_end {
            write_line(out, b'=', line_range(old_text, old_starts, at as usize));
            at += 1;
        }
    }
}

// ---------------------------------------------------------------------------
// One case: tokenize, trim, anchor, solve segments, write the patch.

fn solve_segment(old_ids: &[u32], new_ids: &[u32], runs: &mut BVec<Run>) {
    if old_ids.is_empty() && new_ids.is_empty() {
        return;
    }
    if old_ids.is_empty() {
        push_run(runs, INS, new_ids.len() as u32);
        return;
    }
    if new_ids.is_empty() {
        push_run(runs, DEL, old_ids.len() as u32);
        return;
    }
    myers(old_ids, new_ids, runs);
}

fn diff_text(old: &[u8], new: &[u8], out: &mut BVec<u8>) {
    let mut old_starts: BVec<u32> = BVec::new();
    let mut new_starts: BVec<u32> = BVec::new();
    tokenize(old, &mut old_starts);
    tokenize(new, &mut new_starts);
    let os = old_starts.as_slice();
    let ns = new_starts.as_slice();
    let n = os.len();
    let m = ns.len();
    // Common prefix, then common suffix of what is left.
    let mut prefix = 0usize;
    while prefix < n && prefix < m && line_range(old, os, prefix) == line_range(new, ns, prefix) {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < n - prefix
        && suffix < m - prefix
        && line_range(old, os, n - 1 - suffix) == line_range(new, ns, m - 1 - suffix)
    {
        suffix += 1;
    }
    let mut runs: BVec<Run> = BVec::new();
    push_run(&mut runs, KEEP, prefix as u32);
    let old_lo = prefix;
    let old_hi = n - suffix;
    let new_lo = prefix;
    let new_hi = m - suffix;
    if old_lo < old_hi || new_lo < new_hi {
        // Intern the middle slices and collect unique-line anchors.
        let mut interner = Interner::new(old, new, os, ns);
        interner.build(old_lo, old_hi, new_lo, new_hi);
        let old_ids = interner.old_ids.as_slice();
        let new_ids = interner.new_ids.as_slice();
        let mut anchors: BVec<Anchor> = BVec::new();
        for (idx, &id) in interner.old_ids.as_slice().iter().enumerate() {
            let slot = interner.id_to_slot.as_slice()[id as usize] as usize;
            let e = interner.table.as_slice()[slot];
            if e.count_old == 1 && e.count_new == 1 {
                anchors.push(Anchor { i: idx as u32, j: e.first_new });
            }
        }
        let lis_idx = lis(anchors.as_slice());
        let kept = certify(anchors.as_slice(), lis_idx.as_slice());
        // Segments between kept anchor runs. A run is split at only
        // when reaching it is worth its keep: jumping to it costs
        // the diagonal change, while keeping it saves two edits per
        // line (a deletion and an insertion avoided). A long run
        // after a large jump can be a moved block the greedy would
        // not keep, and forcing the split there costs more than the
        // minimum, so such a run is left inside its segment, where
        // the exact Myers decides its fate. The next run is judged
        // from this kept run's diagonal; a skipped run does not move
        // the baseline, so a whole moved block (every run on its
        // shifted diagonal) is left inside one segment for the exact
        // Myers to decide.
        let mut mid_runs: BVec<Run> = BVec::new();
        let mut so: usize = 0;
        let mut sn: usize = 0;
        let mut prev_diag: i32 = 0;
        let mut idx = 0usize;
        while idx < kept.len() {
            // One run: consecutive anchors on one diagonal.
            let run_start = idx;
            let diag = kept.as_slice()[idx].j as i32 - kept.as_slice()[idx].i as i32;
            idx += 1;
            while idx < kept.len() {
                let a = kept.as_slice()[idx - 1];
                let b = kept.as_slice()[idx];
                if b.i == a.i + 1 && b.j == a.j + 1 {
                    idx += 1;
                } else {
                    break;
                }
            }
            let run_end = idx; // kept[run_start..run_end] is one run
            let run_len = (run_end - run_start) as i32;
            // Worth keeping when the jump to reach it is at most the
            // edits keeping it saves (two per line).
            let jump_ok = (diag - prev_diag).abs() <= 2 * run_len;
            if jump_ok {
                let a0 = kept.as_slice()[run_start];
                solve_segment(&old_ids[so..a0.i as usize], &new_ids[sn..a0.j as usize], &mut mid_runs);
                for _ in run_start..run_end {
                    push_run(&mut mid_runs, KEEP, 1);
                }
                so = kept.as_slice()[run_end - 1].i as usize + 1;
                sn = kept.as_slice()[run_end - 1].j as usize + 1;
                prev_diag = diag;
            }
        }
        solve_segment(&old_ids[so..], &new_ids[sn..], &mut mid_runs);
        for r in mid_runs.as_slice() {
            push_run(&mut runs, r.kind, r.count);
        }
    }
    push_run(&mut runs, KEEP, suffix as u32);
    write_patch(old, new, os, ns, runs.as_slice(), out);
}

// ---------------------------------------------------------------------------
// JSON for cases.json. A small parser for exactly the shape the
// harness hands us: an array of {"id", "input": {"old", "new"}}.
// Strings are unescaped to UTF-8 (with WTF-8 for lone surrogates, so
// the byte form stays injective); answers are written back with
// JSON.stringify's escaping. The host resets the heap before each
// call and allocates inputs/outputs with alloc(); the compute exports
// below never reset, because the inputs live in the bump.

fn hex_val(b: u8) -> u32 {
    match b {
        b'0'..=b'9' => (b - b'0') as u32,
        b'a'..=b'f' => (b - b'a' + 10) as u32,
        b'A'..=b'F' => (b - b'A' + 10) as u32,
        _ => panic!("json: bad hex digit"),
    }
}

fn push_utf8(out: &mut BVec<u8>, cp: u32) {
    if cp < 0x80 {
        out.push(cp as u8);
    } else if cp < 0x800 {
        out.push((0xC0 | (cp >> 6)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    } else if cp < 0x10000 {
        out.push((0xE0 | (cp >> 12)) as u8);
        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    } else {
        out.push((0xF0 | (cp >> 18)) as u8);
        out.push((0x80 | ((cp >> 12) & 0x3F)) as u8);
        out.push((0x80 | ((cp >> 6) & 0x3F)) as u8);
        out.push((0x80 | (cp & 0x3F)) as u8);
    }
}

/// A surrogate code unit as WTF-8 (three bytes, ED A0..BF 80..BF).
fn push_surrogate(out: &mut BVec<u8>, u: u32) {
    out.push(0xED);
    out.push((0xA0 | ((u >> 6) & 0x0F)) as u8);
    out.push((0x80 | (u & 0x3F)) as u8);
}

struct Json<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Json<'a> {
    fn peek(&self) -> u8 {
        if self.pos < self.b.len() {
            self.b[self.pos]
        } else {
            0
        }
    }

    fn skip_ws(&mut self) {
        while self.pos < self.b.len() {
            match self.b[self.pos] {
                b' ' | b'\t' | b'\n' | b'\r' => self.pos += 1,
                _ => break,
            }
        }
    }

    fn expect(&mut self, c: u8) {
        if self.peek() != c {
            panic!("json: expected byte");
        }
        self.pos += 1;
    }

    /// Parse a JSON string into `out` as UTF-8. Plain spans (no quote,
    /// backslash or control byte) are bulk-copied; only escapes are
    /// handled byte by byte.
    fn string_into(&mut self, out: &mut BVec<u8>) {
        self.expect(b'"');
        loop {
            // Copy the span up to the next '"' or '\\'.
            let start = self.pos;
            while self.pos < self.b.len() {
                let c = self.b[self.pos];
                if c == b'"' || c == b'\\' {
                    break;
                }
                if c < 0x20 {
                    panic!("json: control char in string");
                }
                self.pos += 1;
            }
            if self.pos > start {
                out.extend_from_slice(&self.b[start..self.pos]);
            }
            if self.pos >= self.b.len() {
                panic!("json: unterminated string");
            }
            let c = self.b[self.pos];
            self.pos += 1;
            match c {
                b'"' => return,
                b'\\' => {
                    if self.pos >= self.b.len() {
                        panic!("json: bad escape");
                    }
                    let e = self.b[self.pos];
                    self.pos += 1;
                    match e {
                        b'"' => out.push(b'"'),
                        b'\\' => out.push(b'\\'),
                        b'/' => out.push(b'/'),
                        b'b' => out.push(0x08),
                        b'f' => out.push(0x0C),
                        b'n' => out.push(b'\n'),
                        b'r' => out.push(b'\r'),
                        b't' => out.push(b'\t'),
                        b'u' => {
                            let mut u: u32 = 0;
                            for _ in 0..4 {
                                if self.pos >= self.b.len() {
                                    panic!("json: bad \\u");
                                }
                                u = (u << 4) | hex_val(self.b[self.pos]);
                                self.pos += 1;
                            }
                            if (0xD800..0xDC00).contains(&u) {
                                // High surrogate: try a low one next.
                                if self.pos + 1 < self.b.len()
                                    && self.b[self.pos] == b'\\'
                                    && self.b[self.pos + 1] == b'u'
                                {
                                    let save = self.pos;
                                    self.pos += 2;
                                    let mut lo: u32 = 0;
                                    for _ in 0..4 {
                                        if self.pos >= self.b.len() {
                                            panic!("json: bad \\u");
                                        }
                                        lo = (lo << 4) | hex_val(self.b[self.pos]);
                                        self.pos += 1;
                                    }
                                    if (0xDC00..0xE000).contains(&lo) {
                                        let cp = 0x10000 + ((u - 0xD800) << 10) + (lo - 0xDC00);
                                        push_utf8(out, cp);
                                    } else {
                                        self.pos = save;
                                        push_surrogate(out, u);
                                    }
                                } else {
                                    push_surrogate(out, u);
                                }
                            } else if (0xDC00..0xE000).contains(&u) {
                                push_surrogate(out, u);
                            } else {
                                push_utf8(out, u);
                            }
                        }
                        _ => panic!("json: bad escape"),
                    }
                }
                // Unreachable: the span loop stops only at '"' or '\\'.
                _ => panic!("json: unreachable string terminator"),
            }
        }
    }

    fn skip_value(&mut self) {
        self.skip_ws();
        match self.peek() {
            b'"' => {
                let mut tmp: BVec<u8> = BVec::new();
                self.string_into(&mut tmp);
            }
            b'{' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == b'}' {
                    self.pos += 1;
                    return;
                }
                loop {
                    let mut k: BVec<u8> = BVec::new();
                    self.skip_ws();
                    self.string_into(&mut k);
                    self.skip_ws();
                    self.expect(b':');
                    self.skip_value();
                    self.skip_ws();
                    match self.peek() {
                        b',' => {
                            self.pos += 1;
                        }
                        b'}' => {
                            self.pos += 1;
                            return;
                        }
                        _ => panic!("json: bad object"),
                    }
                }
            }
            b'[' => {
                self.pos += 1;
                self.skip_ws();
                if self.peek() == b']' {
                    self.pos += 1;
                    return;
                }
                loop {
                    self.skip_value();
                    self.skip_ws();
                    match self.peek() {
                        b',' => {
                            self.pos += 1;
                        }
                        b']' => {
                            self.pos += 1;
                            return;
                        }
                        _ => panic!("json: bad array"),
                    }
                }
            }
            b't' => {
                self.expect(b't');
                self.expect(b'r');
                self.expect(b'u');
                self.expect(b'e');
            }
            b'f' => {
                self.expect(b'f');
                self.expect(b'a');
                self.expect(b'l');
                self.expect(b's');
                self.expect(b'e');
            }
            b'n' => {
                self.expect(b'n');
                self.expect(b'u');
                self.expect(b'l');
                self.expect(b'l');
            }
            _ => {
                // A number: [-0-9.eE+]+
                while self.pos < self.b.len() {
                    match self.b[self.pos] {
                        b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9' => self.pos += 1,
                        _ => break,
                    }
                }
            }
        }
    }

    /// Parse one case object; returns (old, new) as UTF-8 bytes.
    fn parse_case(&mut self) -> (BVec<u8>, BVec<u8>) {
        let mut old: BVec<u8> = BVec::new();
        let mut new: BVec<u8> = BVec::new();
        self.skip_ws();
        self.expect(b'{');
        self.skip_ws();
        if self.peek() == b'}' {
            self.pos += 1;
            return (old, new);
        }
        loop {
            let mut key: BVec<u8> = BVec::new();
            self.skip_ws();
            self.string_into(&mut key);
            self.skip_ws();
            self.expect(b':');
            self.skip_ws();
            if key.as_slice() == b"input" {
                // The input object: {"old": ..., "new": ...}.
                self.expect(b'{');
                self.skip_ws();
                if self.peek() == b'}' {
                    self.pos += 1;
                } else {
                    loop {
                        let mut k2: BVec<u8> = BVec::new();
                        self.skip_ws();
                        self.string_into(&mut k2);
                        self.skip_ws();
                        self.expect(b':');
                        self.skip_ws();
                        if k2.as_slice() == b"old" {
                            self.string_into(&mut old);
                        } else if k2.as_slice() == b"new" {
                            self.string_into(&mut new);
                        } else {
                            self.skip_value();
                        }
                        self.skip_ws();
                        match self.peek() {
                            b',' => {
                                self.pos += 1;
                            }
                            b'}' => {
                                self.pos += 1;
                                break;
                            }
                            _ => panic!("json: bad input object"),
                        }
                    }
                }
            } else {
                self.skip_value();
            }
            self.skip_ws();
            match self.peek() {
                b',' => {
                    self.pos += 1;
                }
                b'}' => {
                    self.pos += 1;
                    return (old, new);
                }
                _ => panic!("json: bad case object"),
            }
        }
    }
}

/// Write a byte string as a JSON string (JSON.stringify's escaping).
fn write_json_string(out: &mut BVec<u8>, s: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push(b'"');
    for &c in s {
        match c {
            b'"' => out.push_str("\\\""),
            b'\\' => out.push_str("\\\\"),
            0x08 => out.push_str("\\b"),
            0x09 => out.push_str("\\t"),
            0x0A => out.push_str("\\n"),
            0x0C => out.push_str("\\f"),
            0x0D => out.push_str("\\r"),
            0x00..=0x1F => {
                out.push_str("\\u00");
                out.push(HEX[(c >> 4) as usize]);
                out.push(HEX[(c & 0x0F) as usize]);
            }
            _ => out.push(c),
        }
    }
    out.push(b'"');
}

fn run_all_bytes(input: &[u8], out: &mut BVec<u8>) {
    let mut p = Json { b: input, pos: 0 };
    p.skip_ws();
    p.expect(b'[');
    out.push(b'[');
    let mut first = true;
    loop {
        p.skip_ws();
        if p.peek() == b']' {
            p.pos += 1;
            break;
        }
        if !first {
            p.expect(b',');
        }
        let (old, new) = p.parse_case();
        let mut patch: BVec<u8> = BVec::new();
        diff_text(old.as_slice(), new.as_slice(), &mut patch);
        if !first {
            out.push(b',');
        }
        first = false;
        write_json_string(out, patch.as_slice());
    }
    out.push(b']');
}

/// Debug: return the kept anchors (i,j) for a case as JSON.
fn anchors_text(old: &[u8], new: &[u8], out: &mut BVec<u8>) {
    let mut old_starts: BVec<u32> = BVec::new();
    let mut new_starts: BVec<u32> = BVec::new();
    tokenize(old, &mut old_starts);
    tokenize(new, &mut new_starts);
    let os = old_starts.as_slice();
    let ns = new_starts.as_slice();
    let n = os.len();
    let m = ns.len();
    let mut prefix = 0usize;
    while prefix < n && prefix < m && line_range(old, os, prefix) == line_range(new, ns, prefix) {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < n - prefix
        && suffix < m - prefix
        && line_range(old, os, n - 1 - suffix) == line_range(new, ns, m - 1 - suffix)
    {
        suffix += 1;
    }
    out.push(b'[');
    let mut first = true;
    if prefix < n || prefix < m {
        let old_lo = prefix;
        let old_hi = n - suffix;
        let new_lo = prefix;
        let new_hi = m - suffix;
        if old_lo < old_hi || new_lo < new_hi {
            let mut interner = Interner::new(old, new, os, ns);
            interner.build(old_lo, old_hi, new_lo, new_hi);
            let mut anchors: BVec<Anchor> = BVec::new();
            for (idx, &id) in interner.old_ids.as_slice().iter().enumerate() {
                let slot = interner.id_to_slot.as_slice()[id as usize] as usize;
                let e = interner.table.as_slice()[slot];
                if e.count_old == 1 && e.count_new == 1 {
                    anchors.push(Anchor { i: idx as u32, j: e.first_new });
                }
            }
            let lis_idx = lis(anchors.as_slice());
            let kept = certify(anchors.as_slice(), lis_idx.as_slice());
            for a in kept.as_slice() {
                if !first {
                    out.push(b',');
                }
                first = false;
                out.push(b'[');
                out.push_u32(a.i);
                out.push(b',');
                out.push_u32(a.j);
                out.push(b']');
            }
        }
    }
    out.push(b']');
}

/// Debug export: kept anchors for one case.
#[no_mangle]
pub extern "C" fn debug_anchors(
    old_ptr: *const u8,
    old_len: usize,
    new_ptr: *const u8,
    new_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
) -> usize {
    let old = unsafe { core::slice::from_raw_parts(old_ptr, old_len) };
    let new = unsafe { core::slice::from_raw_parts(new_ptr, new_len) };
    let mut out: BVec<u8> = BVec::new();
    anchors_text(old, new, &mut out);
    let o = out.as_slice();
    if o.len() > out_cap {
        panic!("debug_anchors: output buffer too small");
    }
    unsafe { ptr::copy_nonoverlapping(o.as_ptr(), out_ptr, o.len()) };
    o.len()
}

/// Debug: report the shape of a case (line counts, prefix/suffix,
/// anchor counts, segment sizes, edit distances). Written as JSON.
fn stats_text(old: &[u8], new: &[u8], out: &mut BVec<u8>) {
    let mut old_starts: BVec<u32> = BVec::new();
    let mut new_starts: BVec<u32> = BVec::new();
    tokenize(old, &mut old_starts);
    tokenize(new, &mut new_starts);
    let os = old_starts.as_slice();
    let ns = new_starts.as_slice();
    let n = os.len();
    let m = ns.len();
    let mut prefix = 0usize;
    while prefix < n && prefix < m && line_range(old, os, prefix) == line_range(new, ns, prefix) {
        prefix += 1;
    }
    let mut suffix = 0usize;
    while suffix < n - prefix
        && suffix < m - prefix
        && line_range(old, os, n - 1 - suffix) == line_range(new, ns, m - 1 - suffix)
    {
        suffix += 1;
    }
    let old_lo = prefix;
    let old_hi = n - suffix;
    let new_lo = prefix;
    let new_hi = m - suffix;
    let mut n_anchors: u32 = 0;
    let mut n_kept: u32 = 0;
    let mut n_segments: u32 = 0;
    let mut max_seg: u32 = 0;
    let mut sum_d2: u64 = 0;
    let mut total_d: u32 = 0;
    if old_lo < old_hi || new_lo < new_hi {
        let mut interner = Interner::new(old, new, os, ns);
        interner.build(old_lo, old_hi, new_lo, new_hi);
        let mut anchors: BVec<Anchor> = BVec::new();
        for (idx, &id) in interner.old_ids.as_slice().iter().enumerate() {
            let slot = interner.id_to_slot.as_slice()[id as usize] as usize;
            let e = interner.table.as_slice()[slot];
            if e.count_old == 1 && e.count_new == 1 {
                anchors.push(Anchor { i: idx as u32, j: e.first_new });
            }
        }
        n_anchors = anchors.len() as u32;
        let lis_idx = lis(anchors.as_slice());
        let kept = certify(anchors.as_slice(), lis_idx.as_slice());
        n_kept = kept.len() as u32;
        let old_ids = interner.old_ids.as_slice();
        let new_ids = interner.new_ids.as_slice();
        let mut so: usize = 0;
        let mut sn: usize = 0;
        let mut measure = |so: usize, sn: usize, eo: usize, en: usize,
                           n_segments: &mut u32, max_seg: &mut u32,
                           sum_d2: &mut u64, total_d: &mut u32| {
            let a = eo - so;
            let b = en - sn;
            if a == 0 && b == 0 {
                return;
            }
            *n_segments += 1;
            let s = (a + b) as u32;
            if s > *max_seg {
                *max_seg = s;
            }
            // Edit distance of this segment (approx via a throwaway run).
            let mut runs: BVec<Run> = BVec::new();
            solve_segment(&old_ids[so..eo], &new_ids[sn..en], &mut runs);
            let mut d: u32 = 0;
            for r in runs.as_slice() {
                if r.kind != KEEP {
                    d += r.count;
                }
            }
            *total_d += d;
            *sum_d2 += (d as u64) * (d as u64);
        };
        for a in kept.as_slice() {
            measure(so, sn, a.i as usize, a.j as usize, &mut n_segments, &mut max_seg, &mut sum_d2, &mut total_d);
            so = a.i as usize + 1;
            sn = a.j as usize + 1;
        }
        measure(so, sn, old_ids.len(), new_ids.len(), &mut n_segments, &mut max_seg, &mut sum_d2, &mut total_d);
    }
    out.push_str("{\"n\":");
    out.push_u32(n as u32);
    out.push_str(",\"m\":");
    out.push_u32(m as u32);
    out.push_str(",\"prefix\":");
    out.push_u32(prefix as u32);
    out.push_str(",\"suffix\":");
    out.push_u32(suffix as u32);
    out.push_str(",\"mid_old\":");
    out.push_u32((old_hi - old_lo) as u32);
    out.push_str(",\"mid_new\":");
    out.push_u32((new_hi - new_lo) as u32);
    out.push_str(",\"anchors\":");
    out.push_u32(n_anchors);
    out.push_str(",\"kept\":");
    out.push_u32(n_kept);
    out.push_str(",\"segments\":");
    out.push_u32(n_segments);
    out.push_str(",\"max_seg\":");
    out.push_u32(max_seg);
    out.push_str(",\"total_d\":");
    out.push_u32(total_d);
    out.push_str(",\"sum_d2\":");
    out.push_u64(sum_d2);
    out.push_str("}");
}

/// Debug export: stats for one case.
#[no_mangle]
pub extern "C" fn debug_stats(
    old_ptr: *const u8,
    old_len: usize,
    new_ptr: *const u8,
    new_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
) -> usize {
    let old = unsafe { core::slice::from_raw_parts(old_ptr, old_len) };
    let new = unsafe { core::slice::from_raw_parts(new_ptr, new_len) };
    let mut out: BVec<u8> = BVec::new();
    stats_text(old, new, &mut out);
    let o = out.as_slice();
    if o.len() > out_cap {
        panic!("debug_stats: output buffer too small");
    }
    unsafe { ptr::copy_nonoverlapping(o.as_ptr(), out_ptr, o.len()) };
    o.len()
}

// ---------------------------------------------------------------------------
// Exports. The host resets the heap, allocates inputs/outputs with
// alloc(), then calls one of these. Outputs are copied to the host
// buffer; the returned length is the byte count written.

/// Diff one case: old/new are UTF-8 bytes; the patch is returned as
/// UTF-8 bytes at out_ptr (capacity out_cap). Returns its length.
#[no_mangle]
pub extern "C" fn diff_utf8(
    old_ptr: *const u8,
    old_len: usize,
    new_ptr: *const u8,
    new_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
) -> usize {
    let old = unsafe { core::slice::from_raw_parts(old_ptr, old_len) };
    let new = unsafe { core::slice::from_raw_parts(new_ptr, new_len) };
    let mut patch: BVec<u8> = BVec::new();
    diff_text(old, new, &mut patch);
    let p = patch.as_slice();
    if p.len() > out_cap {
        panic!("diff_utf8: output buffer too small");
    }
    unsafe { ptr::copy_nonoverlapping(p.as_ptr(), out_ptr, p.len()) };
    p.len()
}

/// Diff a whole cases.json file: returns answers.json bytes at out_ptr.
#[no_mangle]
pub extern "C" fn run_all(
    in_ptr: *const u8,
    in_len: usize,
    out_ptr: *mut u8,
    out_cap: usize,
) -> usize {
    let input = unsafe { core::slice::from_raw_parts(in_ptr, in_len) };
    let mut out: BVec<u8> = BVec::new();
    run_all_bytes(input, &mut out);
    let o = out.as_slice();
    if o.len() > out_cap {
        panic!("run_all: output buffer too small");
    }
    unsafe { ptr::copy_nonoverlapping(o.as_ptr(), out_ptr, o.len()) };
    o.len()
}
