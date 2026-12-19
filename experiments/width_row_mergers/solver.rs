//! H257 指定した位相分割で観測マスを割り当て、使う全行を完成する。
mod audit;

const NONE: u8 = 255;
const ALL: u32 = (1 << 26) - 1;
const K: usize = 16;
const N: usize = 97;
const Q: usize = 26;
const PAIRS: usize = 2 * Q * Q;

#[derive(Clone, Copy, Default)]
struct Cell {
    row: usize,
    col: usize,
    bit: usize,
    degree: u8,
}
#[derive(Clone, Copy, Default)]
struct Edge {
    side: usize,
    node: [usize; 2],
    previous: [u8; 2],
}
struct Trial {
    cells: [Cell; N],
    n: usize,
    k: usize,
    index: [usize; N],
    heads: [u8; N],
    edges: [Edge; 96],
    reserved: [u8; PAIRS],
    letter: [u8; N],
    remaining: [u8; N],
    len: usize,
    row: [u32; K],
    col: [u32; Q],
    pool: [u32; N],
    table: [[u8; Q]; K],
    limit: u32,
    tried: u32,
    incomplete: bool,
    rng: u32,
}

fn augment(column: usize, allowed: &[u32; Q], assigned: &mut [u8; Q], seen: &mut u32) -> bool {
    let mut left = allowed[column] & !*seen;
    while left != 0 {
        let p = left.trailing_zeros() as usize;
        left &= left - 1;
        if assigned[p] == NONE {
            assigned[p] = column as u8;
            return true;
        }
    }
    let mut options = allowed[column] & !*seen;
    while options != 0 {
        let p = options.trailing_zeros() as usize;
        *seen |= 1 << p;
        if augment(assigned[p] as usize, allowed, assigned, seen) {
            assigned[p] = column as u8;
            return true;
        }
        options &= !*seen;
    }
    false
}

impl Trial {
    fn new(limit: u32) -> Self {
        Self {
            cells: [Cell::default(); N],
            n: 0,
            k: 0,
            index: [0; N],
            heads: [NONE; N],
            edges: [Edge::default(); 96],
            reserved: [NONE; PAIRS],
            letter: [NONE; N],
            remaining: [0; N],
            len: 0,
            row: [0; K],
            col: [0; Q],
            pool: [ALL; N],
            table: [[NONE; Q]; K],
            limit,
            tried: 0,
            incomplete: false,
            rng: 25743,
        }
    }

    fn prepare(&mut self, code: &[u8], key: &[u8], pins: &[u8], starts: usize) -> u8 {
        let mut lookup = [[NONE; Q]; K];
        let mut known = [0_u32; 2];
        let mut totals = [[0_usize; 2]; K];
        for i in 0..N {
            let r = key[i % key.len()] as usize;
            self.k = self.k.max(r + 1);
            let c = code[i] as usize;
            let b = (1 + i + c) % 2;
            if lookup[r][c] == NONE {
                lookup[r][c] = self.n as u8;
                self.cells[self.n] = Cell {
                    row: r,
                    col: c,
                    bit: b,
                    degree: 0,
                };
                self.n += 1;
                totals[r][b] += 1;
                if totals[r][b] > 13 {
                    return 6;
                }
            }
            let v = lookup[r][c] as usize;
            self.index[i] = v;
            if self.cells[v].bit != b {
                return 1;
            }
            let p = pins[i];
            if p == NONE {
                continue;
            }
            if p >= 128 {
                self.pool[v] &= !(1u32 << (p - 128));
                continue;
            }
            if self.letter[v] != NONE && self.letter[v] != p {
                return 2;
            }
            self.letter[v] = p;
            known[b] |= 1u32 << p;
            if known[0] & known[1] != 0 {
                return 1;
            }
        }
        if known.iter().any(|m| m.count_ones() > 13) {
            return 6;
        }
        // 未指定の平文字は同時改名で置換できるため、未使用の小さい順に分ける。
        let mut low = ALL & !(known[0] | known[1]);
        while known[0].count_ones() < 13 {
            let p = low.trailing_zeros();
            low &= low - 1;
            known[0] |= 1 << p;
        }
        known[1] |= low;
        for v in 0..self.n {
            let Cell {
                row: r,
                col: c,
                bit: b,
                ..
            } = self.cells[v];
            self.pool[v] &= known[b];
            let p = self.letter[v];
            if p == NONE {
                self.remaining[self.len] = v as u8;
                self.len += 1;
            } else {
                let mask = 1u32 << p;
                if self.pool[v] & mask == 0 {
                    return 2;
                }
                if self.row[r] & mask != 0 {
                    return 3;
                }
                if self.col[c] & mask != 0 {
                    return 4;
                }
                self.row[r] |= mask;
                self.col[c] |= mask;
            }
        }
        let mut seen = [NONE; PAIRS];
        let mut occupied = [[0_u128; 123]; 2];
        let mut length = 0;
        for i in 0..96 {
            let side = i % 2;
            if starts & (1 << side) == 0 {
                continue;
            }
            let code_id = 676 * side + Q * code[i] as usize + code[i + 1] as usize;
            let a = self.index[i];
            let b = self.index[i + 1];
            if seen[code_id] != NONE {
                let e = self.edges[seen[code_id] as usize];
                if e.node != [a, b] {
                    return 5;
                }
                continue;
            }
            seen[code_id] = length as u8;
            let token = |v: usize| {
                if self.letter[v] == NONE {
                    v + Q
                } else {
                    self.letter[v] as usize
                }
            };
            let x = token(a);
            let y = token(b);
            if occupied[side][x] & (1u128 << y) != 0 {
                return 5;
            }
            occupied[side][x] |= 1u128 << y;
            if x < Q && y < Q {
                self.reserved[676 * side + Q * x + y] = N as u8;
            }
            self.edges[length] = Edge {
                side,
                node: [a, b],
                previous: [self.heads[a], self.heads[b]],
            };
            for v in [a, b] {
                self.heads[v] = length as u8;
                self.cells[v].degree += 1;
            }
            length += 1;
        }
        0
    }

    fn update_edges(&mut self, v: usize, add: bool) -> bool {
        let mut cursor = self.heads[v];
        while cursor != NONE {
            let e = self.edges[cursor as usize];
            let [a, b] = e.node;
            cursor = e.previous[usize::from(v == b)];
            let x = self.letter[a];
            let y = self.letter[b];
            if x == NONE || y == NONE {
                continue;
            }
            let p = 676 * e.side + Q * x as usize + y as usize;
            if add {
                if self.reserved[p] != NONE {
                    return false;
                }
                self.reserved[p] = v as u8;
            } else if self.reserved[p] == v as u8 {
                self.reserved[p] = NONE;
            }
        }
        true
    }

    fn finish(&mut self) -> bool {
        // 使用する行を全て埋めたラテン長方形を構成。未使用行は正則二部グラフで延長できる。
        let mut blocked = self.col;
        let mut holes = [ALL; K];
        self.table = [[NONE; Q]; K];
        for v in 0..self.n {
            let c = self.cells[v];
            self.table[c.row][self.letter[v] as usize] = c.col as u8;
            holes[c.row] &= !(1u32 << c.col);
        }
        let mut order: [usize; K] = std::array::from_fn(|j| j);
        order[..self.k].sort_unstable_by_key(|&r| holes[r].count_ones());
        for &r in &order[..self.k] {
            let mut allowed = [0u32; Q];
            let mut todo = holes[r];
            let mut matched = [NONE; Q];
            while todo != 0 {
                let col = todo.trailing_zeros() as usize;
                todo &= todo - 1;
                allowed[col] = ALL & !(blocked[col] | self.row[r]);
                if !augment(col, &allowed, &mut matched, &mut 0) {
                    self.incomplete = true;
                    return false;
                }
            }
            for (p, &y) in matched.iter().enumerate() {
                if y != NONE {
                    self.table[r][p] = y;
                    blocked[y as usize] |= 1u32 << p;
                }
            }
        }
        true
    }

    fn search(&mut self, depth: usize) -> bool {
        if depth == self.len {
            return self.finish();
        }
        if self.tried >= self.limit {
            return false;
        }
        let (mut best, mut pick, mut free) = (u32::MAX, depth, 0);
        for h in depth..self.len {
            let v = self.remaining[h] as usize;
            let c = self.cells[v];
            let possible = self.pool[v] & !(self.row[c.row] | self.col[c.col]);
            if possible == 0 {
                return false;
            }
            let rank = possible.count_ones() * 256 - c.degree as u32;
            if rank < best {
                best = rank;
                pick = h;
                free = possible;
            }
        }
        self.remaining.swap(depth, pick);
        let v = self.remaining[depth] as usize;
        let Cell { row: r, col: c, .. } = self.cells[v];
        while free != 0 && self.tried < self.limit {
            self.tried += 1;
            let jump = self.next() % 26;
            let x = ((jump + free.rotate_right(jump).trailing_zeros()) % 32) as u8;
            let value = 1u32 << x;
            free ^= value;
            self.letter[v] = x;
            if self.update_edges(v, true) {
                self.row[r] |= value;
                self.col[c] |= value;
                if self.search(depth + 1) {
                    return true;
                }
                self.row[r] ^= value;
                self.col[c] ^= value;
            }
            self.update_edges(v, false);
            self.letter[v] = NONE;
        }
        self.remaining.swap(depth, pick);
        false
    }

    fn next(&mut self) -> u32 {
        self.rng ^= self.rng << 13;
        self.rng ^= self.rng >> 17;
        self.rng ^= self.rng << 5;
        self.rng
    }

    fn restart(&mut self, cap: u32) -> bool {
        while self.tried < cap {
            for i in (1..self.len).rev() {
                let j = self.next() as usize % (i + 1);
                self.remaining.swap(i, j);
            }
            // 1回の探索に制限。調べ尽くした枝と、上限による打切りを区別する。
            self.limit = (self.tried + 400).min(cap);
            if self.search(0) {
                return true;
            }
            if self.tried < self.limit {
                return false;
            }
        }
        false
    }
}

// 入力は Python の固定長 bytes。出力は平文97字、続いて使用行を各26字。
#[no_mangle]
pub unsafe extern "C" fn solve(
    raw: *const u8,
    width: usize,
    first: *const u8,
    known: *const u8,
    starts: usize,
    limit: u32,
    answer: *mut u8,
) -> u64 {
    let code = std::slice::from_raw_parts(raw, N);
    let key = std::slice::from_raw_parts(first, width);
    let pins = std::slice::from_raw_parts(known, N);
    let mut t = Trial::new(limit);
    let init = t.prepare(code, key, pins, starts);
    if init != 0 {
        return init as u64;
    }
    let ok = t.restart(limit);
    let status = if ok {
        let out = std::slice::from_raw_parts_mut(answer, N + Q * t.k);
        for (i, &v) in t.index.iter().enumerate() {
            out[i] = t.letter[v];
        }
        for (r, row) in t.table[..t.k].iter().enumerate() {
            out[N + r * Q..N + (r + 1) * Q].copy_from_slice(row);
        }
        if !audit::valid(code, key, pins, starts, out) {
            return 255;
        }
        0
    } else if t.tried >= limit {
        8
    } else if t.incomplete {
        9
    } else {
        7
    };
    (t.tried as u64) * 256 + status
}
