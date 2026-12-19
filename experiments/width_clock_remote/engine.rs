// H276 送りが少なくとも一つ残る平文を一度ずつ数える重点抽出。
use std::io::{self, Read};
const N: usize = 97;
const M: usize = 26;
const ALL: u32 = (1 << M) - 1;
type Model = [[f64; M]; 54];
struct Rng(u64);
impl Rng {
    fn draw(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((z ^ (z >> 31)) >> 11) as f64 / ((1u64 << 53) as f64)
    }
}
#[derive(Clone, Copy)]
struct State {
    step: [u32; 9],
    group: [u32; 2],
    x: [u8; N + 1],
    wt: f64,
    // 1字目・2字目開始のそれぞれで、各平文字の右と左に現れた文字。
    pairs: [[u32; M]; 4],
    diag: [u32; 2],
}
impl State {
    fn insert(&mut self, dir: usize, x: usize, y: usize) {
        debug_assert_eq!(self.pairs[dir][x] & (1 << y), 0);
        self.pairs[dir][x] |= 1 << y;
        self.pairs[dir ^ 1][y] |= 1 << x;
        if x == y {
            self.diag[dir / 2] |= 1 << x;
        }
    }
}
#[derive(Default)]
struct Slot {
    r: usize,
    q: usize,
    cols: Vec<(usize, Vec<(usize, u32)>)>,
    pairs: Vec<(usize, usize)>,
    factors: Vec<(usize, usize)>,
}
struct Plan {
    init: State,
    slots: Vec<Slot>,
    root: Vec<usize>,
    base: Vec<(usize, usize)>,
}
fn setup(code: &[u8], tags: &[u8], fixed: &[u8], live: &[u8], step: [u32; 9]) -> Plan {
    let root: Vec<usize> = tags.iter().map(|&v| (v - b'!') as usize).collect();
    let q = |i: usize| (i + 1 + (code[i] - b'A') as usize) % 2;
    let mut init = State {
        step,
        group: [0; 2],
        x: [26; N + 1],
        wt: 1.,
        pairs: [[0; M]; 4],
        diag: [0; 2],
    };
    let mut order = [0usize; N + 1];
    let mut slots = Vec::<Slot>::new();
    for (i, &r) in root.iter().enumerate() {
        assert!(r < N && q(r) == q(i));
        if fixed[i] != b'-' {
            let x = fixed[i] - b'A';
            init.x[r] = x;
            init.group[q(i)] |= 1 << x;
        } else if order[r] == 0 {
            slots.push(Slot {
                r,
                q: q(i),
                ..Default::default()
            });
            order[r] = slots.len();
        }
    }
    assert!(init.group[0] & init.group[1] == 0 && init.group.iter().all(|v| v.count_ones() <= 13));
    // Pythonの事前伝播で固定マス同士、同じ変数の列内一致は既に処理した。
    for c in 0..9 {
        let mut col: Vec<usize> = (c..N).step_by(9).collect();
        col.sort_by_key(|&i| (order[root[i]], root[i]));
        col.dedup_by_key(|i| root[*i]);
        for (k, &i) in col.iter().enumerate() {
            let t = order[root[i]];
            if t == 0 {
                continue;
            }
            let mut prior = Vec::new();
            for &j in &col[..k] {
                if q(i) != q(j) {
                    continue;
                }
                let mut mask = 0;
                for d in (1..26).step_by(2) {
                    if (code[i] as i32 - code[j] as i32 - (i as i32 / 9 - j as i32 / 9) * d) % 26
                        == 0
                    {
                        mask |= 1u32 << d;
                    }
                }
                prior.push((root[j], mask));
            }
            slots[t - 1].cols.push((c, prior));
        }
    }
    let mut seen = [[false; 676]; 2];
    let mut base = Vec::new();
    for i in 0..N {
        let b = root[i];
        if i > 0 {
            let a = root[i - 1];
            let side = (i - 1) % 2;
            let v = 26 * (code[i - 1] - b'A') as usize + (code[i] - b'A') as usize;
            if !seen[side][v] {
                seen[side][v] = true;
                let t = order[a].max(order[b]);
                if t == 0 {
                    init.insert(2 * side, init.x[a] as usize, init.x[b] as usize);
                } else if order[a] == t {
                    slots[t - 1].pairs.push((2 * side, b));
                } else {
                    slots[t - 1].pairs.push((2 * side + 1, a));
                }
            }
        }
        if live[i] == b'1' {
            let a = if i == 0 || live[i - 1] != b'1' {
                N
            } else {
                root[i - 1]
            };
            let t = order[a].max(order[b]);
            if t == 0 {
                base.push((init.x[a] as usize, init.x[b] as usize));
            } else if a == b {
                slots[t - 1].factors.push((53, N));
            } else if order[b] == t {
                slots[t - 1].factors.push((0, a));
            } else {
                slots[t - 1].factors.push((27, b));
            }
        }
    }
    Plan {
        init,
        slots,
        root,
        base,
    }
}
// 既に制約を満たす同じ列の全位置は、同じ文字ならどの残存送りでも
// 同じマスを占める。従って各文字への一致マスクと空きマスクだけで足りる。
#[inline]
fn choices(s: &State, c: usize, prior: &[(usize, u32)]) -> (u32, u32, [u32; M]) {
    let old = s.step[c];
    let (mut used, mut ok, mut free) = (0u32, 0u32, old);
    let mut hits = [0; M];
    for &(r, d) in prior {
        let y = s.x[r] as usize;
        used |= 1 << y;
        if d & old != 0 {
            hits[y] |= d & old;
            ok |= 1 << y;
            free &= !d;
        }
    }
    if free != 0 {
        ok |= ALL & !used;
    }
    (ok, free, hits)
}
#[inline]
fn update(s: &mut State, t: &Slot, lm: &Model, rng: &mut Rng) -> f64 {
    let own = s.group[t.q];
    let spare = 13 - own.count_ones();
    let new = ALL & !(own | s.group[1 - t.q]);
    let frac = spare as f64 / new.count_ones().max(1) as f64;
    let mut allow = if spare == 0 { own } else { own | new };
    let mut near = [0u32; 4];
    let mut loops = [false; 2];
    for &(d, j) in &t.pairs {
        if j == t.r {
            loops[d / 2] = true;
            allow &= !s.diag[d / 2];
        } else {
            let y = s.x[j] as usize;
            if near[d] & (1 << y) != 0 {
                return 0.;
            }
            near[d] |= 1 << y;
            allow &= !s.pairs[d ^ 1][y];
        }
    }
    for j in [0, 2] {
        allow &= !(near[j] & near[j + 1]);
        if loops[j / 2] {
            allow &= !(near[j] | near[j + 1]);
        }
    }
    let (c, prior) = &t.cols[0];
    let (ok, free, hits) = choices(s, *c, prior);
    allow &= ok;
    for (j, p) in &t.cols[1..] {
        allow &= choices(s, *j, p).0;
    }
    if allow == 0 {
        return 0.;
    }
    let mut f = [1.0; M];
    for &(k, j) in &t.factors {
        let a = if k == 53 { 53 } else { k + s.x[j] as usize };
        for (v, w) in f.iter_mut().zip(&lm[a]) {
            *v *= w;
        }
    }
    let mut total = 0.;
    let mut bits = allow;
    while bits > 0 {
        let x = bits.trailing_zeros() as usize;
        if own & (1 << x) == 0 {
            f[x] *= frac;
        }
        total += f[x];
        f[x] = total;
        bits &= bits - 1;
    }
    let draw = rng.draw() * total;
    let mut x;
    loop {
        x = allow.trailing_zeros() as usize;
        allow &= allow - 1;
        if draw < f[x] || allow == 0 {
            break;
        }
    }
    s.step[*c] = if hits[x] != 0 { hits[x] } else { free };
    for &(ref j, ref p) in &t.cols[1..] {
        let (_, empty, matched) = choices(s, *j, p);
        s.step[*j] = if matched[x] != 0 { matched[x] } else { empty };
    }
    s.group[t.q] |= 1 << x;
    s.x[t.r] = x as u8;
    for &(d, j) in &t.pairs {
        s.insert(d, x, s.x[j] as usize);
    }
    total
}
fn simulate(plan: &Plan, lm: &Model, n: usize, seed: u64) {
    let mut rng = Rng(seed);
    let mut z: f64 = plan.base.iter().map(|&(a, b)| lm[a][b].ln()).sum();
    let mut v = vec![plan.init; n];
    let mut tmp = v.clone();
    for (k, t) in plan.slots.iter().enumerate() {
        let (mut a, mut b) = (0., 0.);
        for s in &mut v {
            if s.wt > 0. {
                s.wt *= update(s, t, lm, &mut rng);
            }
            a += s.wt;
            b += s.wt * s.wt;
        }
        if a <= 0.0 {
            println!("-inf - -");
            return;
        }
        if k + 1 < plan.slots.len() && a * a < 0.5 * n as f64 * b {
            z += (a / n as f64).ln();
            let u = rng.draw();
            let mut j = 0;
            let mut acc = v[j].wt;
            for (i, s) in tmp.iter_mut().enumerate() {
                let goal = (i as f64 + u) * (a / n as f64);
                while acc <= goal && j + 1 < n {
                    j += 1;
                    acc += v[j].wt;
                }
                *s = v[j];
                s.wt = 1.;
            }
            std::mem::swap(&mut v, &mut tmp);
        }
    }
    let a: f64 = v.iter().map(|s| s.wt).sum();
    z += (a / n as f64).ln();
    let sample = v.iter().find(|s| s.wt > 0.).unwrap();
    let text: String = plan
        .root
        .iter()
        .map(|&j| (b'A' + sample.x[j]) as char)
        .collect();
    let steps: String = sample
        .step
        .iter()
        .map(|d| (b'A' + d.trailing_zeros() as u8) as char)
        .collect();
    println!("{z:.14} {text} {steps}");
}
fn main() {
    let mut buf = String::new();
    io::stdin().read_to_string(&mut buf).unwrap();
    let mut vals = buf.split_ascii_whitespace();
    let n: usize = vals.next().unwrap().parse().unwrap();
    let reps: u64 = vals.next().unwrap().parse().unwrap();
    let num: usize = vals.next().unwrap().parse().unwrap();
    let mut models = Vec::new();
    for _ in 0..num {
        let mut lm = [[0.; M]; 54];
        for a in 0..27 {
            for b in 0..M {
                lm[a][b] = vals.next().unwrap().parse().unwrap();
                if a < M {
                    lm[27 + b][a] = lm[a][b];
                }
                if a == b {
                    lm[53][b] = lm[a][b];
                }
            }
        }
        models.push(lm);
    }
    while let Some(key) = vals.next() {
        let seed: u64 = key.parse().unwrap();
        let code = vals.next().unwrap().as_bytes();
        // 97通りの番号は十進数のまま受け取り、内部で33を加える。
        let tags: Vec<u8> = (0..N)
            .map(|_| vals.next().unwrap().parse::<u8>().unwrap() + 33)
            .collect();
        let fixed = vals.next().unwrap().as_bytes();
        let live = vals.next().unwrap().as_bytes();
        let steps = std::array::from_fn(|_| vals.next().unwrap().parse::<u32>().unwrap());
        let plan = setup(code, &tags, fixed, live, steps);
        for (idx, lm) in models.iter().enumerate() {
            for k in 0..reps {
                simulate(&plan, lm, n, seed + idx as u64 * 100 + k);
            }
        }
    }
}
