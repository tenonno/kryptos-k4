//! H246 英文窓で、鍵の選択前から強制される接触数を集計する。
use std::io::{self, Read};

type Word = [u8; 97];
const EMPTY: u8 = 255;
const P: usize = 24;
const DATA: usize = 22;
const BUCKETS: usize = 6;
const SETS: usize = 12;

struct Anchors {
    known: Vec<usize>,
    unknown: Vec<usize>,
    front: usize,
    mask: u128,
    equal: Vec<(usize, usize)>,
    conflict: Vec<(usize, usize)>,
}
impl Anchors {
    fn new(p: &Word, c: &Word, front: usize) -> Self {
        let mut out = Self {
            known: vec![],
            unknown: vec![],
            front,
            mask: 0,
            equal: vec![],
            conflict: vec![],
        };
        for i in 0..97 {
            if p[i] == EMPTY {
                out.unknown.push(i);
                continue;
            }
            for &j in &out.known {
                if (p[i] == p[j]) != (c[i] == c[j]) {
                    out.conflict.push((j, i));
                } else if p[i] == p[j] {
                    out.equal.push((j, i));
                }
            }
            out.known.push(i);
            out.mask |= 1 << i;
        }
        assert_eq!(out.known.len(), P);
        out
    }
}

// SplitMix64。窓ごとに独立した状態で、指定位置だけ Fisher–Yates。
fn shuffle(t: &mut Word, ids: &[usize], mut seed: u64) {
    for i in (1..ids.len()).rev() {
        seed = seed.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = seed;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        z ^= z >> 31;
        let j = ((z as u128 * (i + 1) as u128) >> 64) as usize;
        t.swap(ids[i], ids[j]);
    }
}

struct Repeat {
    pairs: [(u8, u8); 48],
    n: usize,
    multiple: bool,
}
impl Repeat {
    fn new(t: &Word, start: usize) -> Self {
        let mut seen = [EMPTY; 676];
        let mut used = 0_u128;
        let mut answer = Self {
            pairs: [(0, 0); 48],
            n: 0,
            multiple: false,
        };
        for i in (start..96).step_by(2) {
            let key = 26 * t[i] as usize + t[i + 1] as usize;
            let j = seen[key];
            if j == EMPTY {
                seen[key] = i as u8;
            } else {
                answer.pairs[answer.n] = (j, i as u8);
                answer.n += 1;
                answer.multiple |= (used >> j) & 1 != 0;
                used |= 1 << j;
            }
        }
        answer
    }
    fn list(&self) -> &[(u8, u8)] {
        &self.pairs[..self.n]
    }
}

#[derive(Clone)]
struct Graph {
    id: [u8; P],
    w: usize,
    n: usize,
}
impl Graph {
    fn new(w: usize) -> Self {
        Self {
            id: std::array::from_fn(|i| i as u8),
            w,
            n: w,
        }
    }
    fn at(&self, i: usize) -> usize {
        self.id[i % self.w] as usize
    }
    fn join(&mut self, i: usize, j: usize) {
        let a = self.at(i) as u8;
        let b = self.at(j) as u8;
        if a == b {
            return;
        }
        self.n -= 1;
        for x in &mut self.id[..self.w] {
            if *x == b {
                *x = a;
            }
        }
    }
    fn scores(&self, t: &Word, a: &Anchors) -> (usize, usize) {
        let mut names = [0_u32; P];
        for &i in &a.known {
            names[self.at(i)] |= 1 << t[i];
        }
        let (mut hits, mut exposure) = (0, 0);
        for &i in &a.unknown {
            let x = names[self.at(i)];
            hits += ((x >> t[i]) & 1) as usize;
            exposure += x.count_ones() as usize;
        }
        (hits, exposure)
    }
}

#[derive(Default)]
struct Stats {
    base: usize,
    hits: usize,
    exposure: usize,
    n: usize,
    largest: usize,
    sizes: [u8; P],
    repeats: usize,
    direct: usize,
    compatible: bool,
    plus: usize,
    plus_n: usize,
}
fn measure(t: &Word, a: &Anchors, ties: &[Repeat; 2], style: usize, pins: bool) -> Stats {
    let w = if style == 2 { 24 } else { 16 };
    let mut g = Graph::new(w);
    let mut r = Stats::default();
    r.base = g.scores(t, a).0;
    let mut direct = 0_u128;
    for (side, rep) in ties.iter().enumerate() {
        if style != 2 && side != style {
            continue;
        }
        r.repeats += rep.n;
        // 3回以上の反復でも、同じ側の任意の1字が既知なら全てに転記可。
        let mut bit = a.mask;
        for &(j, i) in rep.list() {
            g.join(j as usize, i as usize);
            g.join(j as usize + 1, i as usize + 1);
            bit |= ((a.mask >> i) & 3) << j;
        }
        for &(j, i) in rep.list() {
            let ends = (bit >> j) & 3;
            direct |= (ends << i) | (ends << j);
        }
    }
    r.direct = (direct & !a.mask).count_ones() as usize;
    r.n = g.n;
    for i in 0..w {
        r.sizes[g.at(i)] += 1;
    }
    r.sizes.sort_unstable();
    r.largest = r.sizes[P - 1] as usize;
    (r.hits, r.exposure) = g.scores(t, a);
    if pins {
        for &(i, j) in &a.equal {
            g.join(i, j);
        }
        r.compatible = a.conflict.iter().all(|&(i, j)| g.at(i) != g.at(j));
        if r.compatible {
            r.plus = g.scores(t, a).0;
            r.plus_n = g.n;
        }
    }
    r
}

#[derive(Clone, Copy)]
struct Totals {
    v: [u64; DATA],
}
impl Totals {
    fn record(&mut self, r: &Stats, target: &Stats, topology: bool) {
        let values = [
            1,
            r.base,
            r.hits,
            (r.hits <= target.hits) as usize,
            r.n,
            r.largest,
            r.exposure,
            r.repeats,
            r.direct,
            topology as usize,
            r.compatible as usize,
            r.plus,
            (r.compatible && r.plus <= target.plus) as usize,
            r.plus_n,
            (r.n >= target.n) as usize,
            (r.exposure <= target.exposure) as usize,
            (r.hits == target.hits) as usize,
            (r.n == 2) as usize,
            (r.compatible && r.hits <= target.hits) as usize,
            (r.compatible && r.plus_n == target.plus_n) as usize,
            (r.compatible && r.plus_n == target.plus_n && r.plus <= target.plus) as usize,
            (r.compatible && r.direct == target.direct && r.sizes == target.sizes) as usize,
        ];
        for (s, x) in self.v.iter_mut().zip(values) {
            *s += x as u64;
        }
    }
}
type Bank = [[[Totals; BUCKETS]; 3]; SETS];
struct Real {
    ties: [Repeat; 2],
    goal: [Stats; 3],
}

// 位相の統合とは別に、反復した二字組の同じ側に出る位置だけを統合。
fn blocks(real: &Real, style: usize) -> Vec<Vec<usize>> {
    let mut index: [usize; 97] = std::array::from_fn(|i| i);
    for (s, rep) in real.ties.iter().enumerate() {
        if style != 2 && style != s {
            continue;
        }
        for &(j, i) in rep.list() {
            for d in 0..2 {
                let x = index[j as usize + d];
                let y = index[i as usize + d];
                for z in &mut index {
                    if *z == x.max(y) {
                        *z = x.min(y);
                    }
                }
            }
        }
    }
    (0..97)
        .map(|j| (0..97).filter(|&i| index[i] == j).collect::<Vec<usize>>())
        .filter(|b| b.len() > 1)
        .collect()
}

fn projected(
    t: &Word,
    a: &Anchors,
    real: &Real,
    plan: &[Vec<Vec<usize>>; 3],
    state: u64,
    totals: &mut [[Totals; BUCKETS]; 3],
) {
    for style in 0..3 {
        let mut copy = *t;
        for block in &plan[style] {
            let src = block
                .iter()
                .copied()
                .find(|&i| a.mask >> i & 1 != 0)
                .unwrap_or_else(|| {
                    let mut ids: Word = std::array::from_fn(|i| i as u8);
                    let seed = state ^ (((style * 128 + block[0] + 1) as u64) << 51);
                    shuffle(&mut ids, block, seed);
                    ids[block[0]] as usize
                });
            for &i in block {
                if a.mask >> i & 1 != 0 {
                    assert_eq!(t[i], t[src]);
                }
                copy[i] = t[src];
            }
        }
        let exact = (0..2)
            .filter(|&s| style == s || style == 2)
            .all(|s| Repeat::new(&copy, s).list() == real.ties[s].list());
        if exact {
            let x = measure(&copy, a, &real.ties, style, true);
            assert!(x.compatible);
            totals[style][0].record(&x, &real.goal[style], true);
        }
    }
}

fn inspect(t: &Word, a: &Anchors, real: &Real, totals: &mut Bank, class: usize, disjoint: bool) {
    let ties = std::array::from_fn(|s| Repeat::new(t, s));
    let matched = |side: usize| !ties[side].multiple && ties[side].n == real.ties[side].n;
    let m = [matched(0), matched(1), matched(0) && matched(1)];
    let same = |side: usize| ties[side].list() == real.ties[side].list();
    for style in 0..3 {
        if !disjoint && !m[style] {
            continue;
        }
        let goal = &real.goal[style];
        let r = measure(t, a, &ties, style, class == 3 || class == 5);
        let topology = if style == 2 {
            same(0) && same(1)
        } else {
            same(style)
        };
        let mr = m[style] && r.n == goal.n;
        let conditions = [
            true,
            m[style],
            mr,
            mr && r.largest == goal.largest,
            mr && r.direct == goal.direct,
            mr && r.sizes == goal.sizes,
        ];
        for (index, yes) in conditions.into_iter().enumerate() {
            if !yes {
                continue;
            }
            if disjoint {
                totals[class][style][index].record(&r, goal, topology);
            }
            if index > 0 && (class == 3 || class == 5) {
                totals[if class == 3 { 6 } else { 7 }][style][index].record(&r, goal, topology);
            }
        }
    }
}

fn main() {
    let mut raw = vec![];
    io::stdin().read_to_end(&mut raw).unwrap();
    let p: &Word = raw[..97].try_into().unwrap();
    let c: &Word = raw[97..194].try_into().unwrap();
    let front = raw[194] as usize;
    let seed = u64::from_le_bytes(raw[195..203].try_into().unwrap());
    let body = &raw[203..];
    assert!(body.iter().all(|&x| x < 26));
    let a = Anchors::new(p, c, front);
    let ties = std::array::from_fn(|s| Repeat::new(c, s));
    assert!(ties.iter().all(|x| !x.multiple));
    let goal = std::array::from_fn(|style| measure(c, &a, &ties, style, true));
    assert!(goal.iter().all(|x| x.compatible));
    let real = Real { ties, goal };
    let plan = std::array::from_fn(|style| blocks(&real, style));
    let mut totals: Bank = [[[Totals { v: [0; DATA] }; BUCKETS]; 3]; SETS];
    for (offset, s) in body.windows(97).enumerate() {
        let raw: &Word = s.try_into().unwrap();
        let disjoint = offset % 97 == 0;
        let mut pinned = *raw;
        for &i in &a.known {
            pinned[i] = p[i];
        }
        let state = seed ^ ((offset as u64) << 1);
        if disjoint {
            inspect(raw, &a, &real, &mut totals, 0, true);
            for (class, ids) in [(1, &a.known[..a.front]), (2, &a.known[a.front..])] {
                let mut copy = *raw;
                for &i in ids {
                    copy[i] = p[i];
                }
                inspect(&copy, &a, &real, &mut totals, class, true);
            }
            let mut copy = pinned;
            shuffle(&mut copy, &a.known, state ^ 1);
            inspect(&copy, &a, &real, &mut totals, 4, true);
        }
        projected(
            &pinned,
            &a,
            &real,
            &plan,
            state,
            &mut totals[if disjoint { 8 } else { 10 }],
        );
        inspect(&pinned, &a, &real, &mut totals, 3, disjoint);
        shuffle(&mut pinned, &a.unknown, state);
        projected(
            &pinned,
            &a,
            &real,
            &plan,
            state,
            &mut totals[if disjoint { 9 } else { 11 }],
        );
        inspect(&pinned, &a, &real, &mut totals, 5, disjoint);
    }
    for int in 8..10 {
        for st in 0..3 {
            for col in 0..DATA {
                totals[int + 2][st][0].v[col] += totals[int][st][0].v[col];
            }
        }
    }
    for class in totals {
        for style in class {
            for bucket in style {
                for x in bucket.v {
                    print!("{} ", x);
                }
                println!();
            }
        }
    }
}
