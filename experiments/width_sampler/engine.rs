//! H251 行・列の衝突と、重ならない平文二字の衝突を同時に避ける。
use std::io::{self, Read};

const N: usize = 97;
const M: usize = 26;
const MASK: u32 = (1 << M) - 1;
type Letters = [usize; N];
type Board = [u32; 2 * M];

struct Rng(u64);
impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    }
    fn u(&mut self) -> f64 {
        ((self.next() >> 11) as f64) * (1.0 / 9007199254740992.0)
    }
    fn index(&mut self, n: usize) -> usize {
        ((self.next() as u128 * n as u128) >> 64) as usize
    }
    fn accept(&mut self, t: f64) -> bool {
        t >= 0.0 || self.u() < t.exp()
    }
}

#[derive(Clone, Copy)]
struct Pair(usize, usize, usize);
#[derive(Clone, Copy)]
struct Arc(usize, usize);

struct Graph {
    n: usize,
    indices: Letters,
    free: Vec<usize>,
    mutable: Vec<usize>,
    colors: Letters,
    legal: [u32; N],
    exclude: Vec<Vec<usize>>,
    pairs: Vec<Pair>,
    local: Vec<Vec<Pair>>,
    edges: Vec<Arc>,
    incident: Vec<Vec<Arc>>,
    logp: [[f64; M]; M + 1],
}
#[derive(Clone)]
struct State {
    x: Letters,
    odd: u32,
    board: Board,
    score: f64,
}
impl Graph {
    #[inline]
    fn score(&self, x: &Letters, refs: &[Arc]) -> f64 {
        let mut s = 0.0;
        for &Arc(a, b) in refs {
            s += self.logp[if a == N { M } else { x[a] }][x[b]];
        }
        s
    }
    fn valid(&self, x: &Letters, odd: u32) -> Option<Board> {
        for i in 0..self.n {
            let ch = x[i];
            if (self.legal[i] >> ch) & 1 == 0 || ((odd >> ch) & 1) as usize != self.colors[i] {
                return None;
            }
            if self.exclude[i].iter().any(|&j| x[j] == ch) {
                return None;
            }
        }
        let mut tab = [0; M * 2];
        for &Pair(s, a, b) in &self.pairs {
            let row = &mut tab[s * M + x[a]];
            if *row >> x[b] & 1 != 0 {
                return None;
            }
            *row |= 1 << x[b];
        }
        Some(tab)
    }
    // 現在の文字の全出現箇所を一度に外し、他の割当てを固定した条件付分布を使う。
    fn single(&self, state: &mut State, rng: &mut Rng, temp: f64, i: usize) {
        let x = &mut state.x;
        let old = x[i];
        let mut avail = self.legal[i]
            & (if self.colors[i] == 1 {
                state.odd
            } else {
                MASK ^ state.odd
            });
        for &j in &self.exclude[i] {
            avail &= !(1 << x[j]);
        }
        if avail.count_ones() < 2 {
            return;
        }
        let links = &self.local[i];
        let mut tab = [(0usize, 0u32); N];
        for &Pair(s, a, b) in links {
            state.board[s * M + x[a]] &= !(1 << x[b]);
        }
        let base = self.score(x, &self.incident[i]);
        let mut values = [0.; M];
        let mut options = [0usize; M];
        let mut weights = [0.; M];
        let mut sum = 0.;
        let mut n = 0;
        while avail > 0 {
            let y = avail.trailing_zeros() as usize;
            avail &= avail - 1;
            x[i] = y;
            let mut done = 0;
            for &Pair(s, a, b) in links {
                let j = s * M + x[a];
                let mark = 1u32 << x[b];
                if state.board[j] & mark != 0 {
                    break;
                }
                state.board[j] |= mark;
                tab[done] = (j, mark);
                done += 1;
            }
            for &(j, mark) in &tab[..done] {
                state.board[j] ^= mark;
            }
            if done != links.len() {
                continue;
            }
            let v = if y == old {
                base
            } else {
                self.score(x, &self.incident[i])
            };
            let p = ((v - base) * temp).exp();
            sum += p;
            values[n] = v;
            options[n] = y;
            weights[n] = sum;
            n += 1;
        }
        assert!(n > 0 && sum.is_finite());
        let pick = sum * rng.u();
        let k = (0..n).find(|&k| pick < weights[k]).unwrap_or(n - 1);
        x[i] = options[k];
        state.score += values[k] - base;
        for &Pair(s, a, b) in links {
            state.board[s * M + x[a]] |= 1 << x[b];
        }
    }
    fn change(&self, state: &mut State, rng: &mut Rng, temp: f64, relabel: bool) {
        let mut x = state.x;
        let mut odd = state.odd;
        if relabel {
            // 未知の平文字名を全箇所で交換し、13対13の所属も交換する。
            let a = self.free[rng.index(self.free.len())];
            let b = self.free[rng.index(self.free.len())];
            if a == b {
                return;
            }
            if ((odd >> a) ^ (odd >> b)) & 1 != 0 {
                odd ^= (1 << a) | (1 << b);
            }
            for v in &mut x[..self.n] {
                if *v == a {
                    *v = b
                } else if *v == b {
                    *v = a
                }
            }
        } else {
            if self.mutable.is_empty() {
                return;
            }
            let i = self.mutable[rng.index(self.mutable.len())];
            let j = self.mutable[rng.index(self.mutable.len())];
            if self.colors[i] != self.colors[j] || x[i] == x[j] {
                return;
            }
            x.swap(i, j);
        }
        if let Some(tab) = self.valid(&x, odd) {
            let e = self.score(&x, &self.edges);
            if rng.accept(temp * (e - state.score)) {
                state.x = x;
                state.odd = odd;
                state.score = e;
                state.board = tab;
            }
        }
    }
    fn sweep(&self, state: &mut State, rng: &mut Rng, beta: f64, visit: &mut [usize]) {
        for k in (1..visit.len()).rev() {
            let j = rng.index(k + 1);
            visit.swap(k, j);
        }
        for &i in visit.iter() {
            self.single(state, rng, beta, i);
        }
        for _ in 0..3 {
            self.change(state, rng, beta, false);
        }
        for _ in 0..2 {
            self.change(state, rng, beta, true);
        }
    }
    fn test(&self, state: &State) {
        assert_eq!(self.valid(&state.x, state.odd).unwrap(), state.board);
        assert_eq!(state.odd.count_ones(), 13);
        assert!((self.score(&state.x, &self.edges) - state.score).abs() < 1e-7);
    }
    fn word(&self, x: &Letters) -> String {
        self.indices
            .iter()
            .map(|&i| (b'A' + x[i] as u8) as char)
            .collect()
    }
}

fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut tokens = input.split_whitespace();
    macro_rules! num {
        () => {
            tokens.next().unwrap().parse::<usize>().unwrap()
        };
    }
    let mut rng = Rng(num!() as u64);
    let steps = num!();
    let warmup = num!();
    let count = num!();
    let n = num!();
    let mut logp = [[0.; M]; M + 1];
    for v in logp.iter_mut().flatten() {
        *v = tokens.next().unwrap().parse().unwrap();
    }
    let mut indices = [0; N];
    for v in &mut indices {
        *v = num!();
    }
    let free = (0..num!()).map(|_| num!()).collect();
    let mut colors = [0; N];
    let mut legal = [0; N];
    let mut exclude = vec![vec![]; n];
    let mut mutable = vec![];
    for i in 0..n {
        colors[i] = num!();
        legal[i] = num!() as u32;
        if legal[i].count_ones() > 1 {
            mutable.push(i);
        }
        exclude[i] = (0..num!()).map(|_| num!()).collect();
    }
    let mut pairs = vec![];
    let mut local = vec![vec![]; n];
    for _ in 0..num!() {
        let pair = Pair(num!(), num!(), num!());
        local[pair.1].push(pair);
        if pair.1 != pair.2 {
            local[pair.2].push(pair);
        }
        pairs.push(pair);
    }
    let mut edges = vec![];
    let mut incident = vec![vec![]; n];
    for _ in 0..num!() {
        let a = num!();
        let b = num!();
        let arc = Arc(a, b);
        incident[b].push(arc);
        if a != N && a != b {
            incident[a].push(arc);
        }
        edges.push(arc);
    }
    let g = Graph {
        n,
        indices,
        free,
        mutable,
        colors,
        legal,
        exclude,
        pairs,
        local,
        edges,
        incident,
        logp,
    };
    let mut ensemble = Vec::new();
    for _ in 0..=steps {
        let odd = num!() as u32;
        let mut x = [0; N];
        for v in &mut x[..n] {
            *v = num!();
        }
        let board = g.valid(&x, odd).unwrap();
        let score = g.score(&x, &g.edges);
        ensemble.push(State {
            x,
            odd,
            board,
            score,
        });
    }
    assert!(tokens.next().is_none());
    let mut best = ensemble[steps].clone();
    let mut means = vec![0.; steps + 1];
    let mut squared = vec![0.; steps + 1];
    let mut swaps = vec![0usize; steps];
    let mut samples = [[0u32; M]; N];
    let mut joint = [0u32; M * M];
    let mut visit = g.mutable.clone();
    let mut cuts = [0u32; 8];
    for turn in 0..warmup + count {
        for (k, state) in ensemble.iter_mut().enumerate() {
            g.sweep(state, &mut rng, k as f64 / steps as f64, &mut visit);
            if turn % 128 == 0 {
                g.test(state);
            }
        }
        for k in (turn % 2..steps).step_by(2) {
            if rng.accept((ensemble[k].score - ensemble[k + 1].score) / steps as f64) {
                ensemble.swap(k, k + 1);
                if turn >= warmup {
                    swaps[k] += 1;
                }
            }
        }
        if turn < warmup {
            continue;
        }
        for (k, state) in ensemble.iter().enumerate() {
            means[k] += state.score;
            squared[k] += state.score * state.score;
        }
        let current = &ensemble[steps];
        if current.score > best.score {
            best = current.clone();
        }
        for (i, &j) in g.indices.iter().enumerate() {
            samples[i][current.x[j]] += 1;
        }
        joint[M * current.x[g.indices[44]] + current.x[g.indices[45]]] += 1;
        if current.x[g.indices[40]] == 0 {
            cuts[(turn - warmup) * 8 / count] += 1;
        }
    }
    g.test(&best);
    for state in &ensemble {
        g.test(state)
    }
    println!("{} {} {}", g.word(&best.x), best.odd, best.score);
    println!("{:?}", means);
    println!("{:?}", squared);
    println!("{:?}", swaps);
    println!("{:?}", cuts);
    println!("{:?}", samples);
    println!("{:?}", joint);
}
