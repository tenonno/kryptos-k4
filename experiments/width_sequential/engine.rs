//! 文字の二群と各列の送りを、次の平文に必要な時点まで積分しておく。
use std::io::{self, Read, Write};

const N: usize = 97;
const M: usize = 26;
const MASK: u32 = (1 << M) - 1;
const MAX: usize = 16;
type Model = [[f64; M]; M + 1];

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
}
#[derive(Clone, Copy)]
struct State {
    letters: [u8; N],
    group: [u32; 2],
    allowed: [u16; MAX],
    weight: f64,
}
struct Slot {
    i: usize,
    col: usize,
    side: usize,
    cont: bool,
    // 同じ列・同じ群で、先に決めた位置と同じマスに来る送り。
    prior: Vec<(usize, u16)>,
}

fn setup(code: &[u8], known: &[u8], width: usize, limit: i32) -> (State, Vec<Slot>) {
    assert_eq!(code.len(), N);
    assert_eq!(known.len(), N);
    let w = width.max(1);
    assert!(w <= MAX);
    let shifts: Vec<_> = (0..26)
        .filter(|&d: &i32| (d + w as i32) % 2 == 0 && d.min(26 - d) <= limit)
        .collect();
    let mut state = State {
        letters: [26; N],
        group: [0; 2],
        allowed: [(1 << shifts.len()) - 1; MAX],
        weight: 1.0,
    };
    let mut prior: [Vec<usize>; MAX] = std::array::from_fn(|_| Vec::new());
    let side = |i: usize| (i + 1 + (code[i] - b'A') as usize) % 2;
    let compare = |i: usize, j: usize| {
        let delta = (i / w) as i32 - (j / w) as i32;
        let diff = code[i] as i32 - code[j] as i32;
        let mut same = 0;
        for (k, &d) in shifts.iter().enumerate() {
            if (diff - d * delta) % 26 == 0 {
                same |= 1 << k;
            }
        }
        same
    };
    for i in 0..N {
        if known[i] == b'-' {
            continue;
        }
        assert!(code[i].is_ascii_uppercase());
        let col = i % w;
        let x = known[i] - b'A';
        state.letters[i] = x;
        state.group[side(i)] |= 1 << x;
        if width > 0 {
            for &j in &prior[col] {
                let mask = compare(i, j);
                state.allowed[col] &= if state.letters[j] == x { mask } else { !mask };
            }
            assert_ne!(state.allowed[col], 0);
            prior[col].push(i);
        }
    }
    assert_eq!(state.group[0] & state.group[1], 0);
    assert!(state.group.iter().all(|m| m.count_ones() <= 13));
    let mut slots = Vec::new();
    for i in 0..N {
        if known[i] != b'-' || code[i] == b'-' {
            continue;
        }
        let col = i % w;
        let q = side(i);
        let links = prior[col]
            .iter()
            .copied()
            .filter(|&j| side(j) == q)
            .map(|j| (j, compare(i, j)))
            .collect();
        let cont = i > 0 && code[i - 1] != b'-' && known[i - 1] == b'-';
        slots.push(Slot {
            i,
            col,
            side: q,
            cont,
            prior: links,
        });
        if width > 0 {
            prior[col].push(i);
        }
    }
    (state, slots)
}

#[inline]
fn update(s: &mut State, t: &Slot, model: &Model, rng: &mut Rng) {
    let old = s.allowed[t.col];
    let mut used = 0u32;
    let mut free = old;
    let mut matching = [0u16; 26];
    for &(j, mask) in &t.prior {
        let x = s.letters[j] as usize;
        used |= 1 << x;
        matching[x] |= mask & old;
        free &= !mask;
    }
    let prior = if t.cont {
        s.letters[t.i - 1] as usize
    } else {
        M
    };
    let p = &model[prior];
    let own = s.group[t.side];
    let unassigned = MASK & !(own | s.group[1 - t.side]);
    let room = 13 - own.count_ones();
    let empty = 13 - used.count_ones();
    let blank = if empty == 0 {
        0.0
    } else {
        free.count_ones() as f64 / empty as f64
    };
    let unknown = if room == 0 {
        0.0
    } else {
        blank * room as f64 / unassigned.count_ones() as f64
    };
    let mut cum = [0.0; M];
    let mut sum = 0.0;
    for x in 0..M {
        let b = 1 << x;
        let factor = if used & b != 0 {
            matching[x].count_ones() as f64
        } else if own & b != 0 {
            blank
        } else if unassigned & b != 0 {
            unknown
        } else {
            0.0
        };
        sum += p[x] * factor;
        cum[x] = sum;
    }
    // 26 は一様英文の基準。分母はその列の今の可能な送りの数。
    s.weight *= 26.0 * sum / (old.count_ones() as f64);
    let target = rng.uniform() * sum;
    let mut x = 0;
    while x < 25 && cum[x] <= target {
        x += 1;
    }
    if cum[x] <= target {
        x = cum.iter().position(|&v| v >= sum).unwrap();
    }
    let bit = 1 << x;
    s.group[t.side] |= bit;
    s.letters[t.i] = x as u8;
    s.allowed[t.col] = if used & bit != 0 { matching[x] } else { free };
    assert!(s.allowed[t.col] != 0 && s.weight > 0.0);
}

fn simulate(
    model: &Model,
    particles: usize,
    seed: u64,
    init: State,
    slots: &[Slot],
    queries: &[Vec<usize>],
) -> Vec<f64> {
    let mut rng = Rng(seed);
    let mut current = vec![init; particles];
    let mut copy = vec![init; particles];
    let n = particles as f64;
    let mut z = 1.0;
    let mut rescales = 0;
    for (k, t) in slots.iter().enumerate() {
        let (mut a, mut b) = (0.0, 0.0);
        for s in &mut current {
            update(s, t, model, &mut rng);
            a += s.weight;
            b += s.weight * s.weight;
        }
        if k + 1 < slots.len() && a * a < 0.5 * n * b {
            z *= a / n;
            let mut j = 0;
            let mut pos = current[0].weight;
            let u = rng.uniform();
            for (l, s) in copy.iter_mut().enumerate() {
                let mark = (l as f64 + u) * (a / n);
                while pos < mark && j + 1 < particles {
                    j += 1;
                    pos += current[j].weight;
                }
                *s = current[j];
                s.weight = 1.0;
            }
            std::mem::swap(&mut current, &mut copy);
            rescales += 1;
        }
    }
    let mass = current.iter().map(|s| s.weight).sum::<f64>();
    z *= mass / n;
    let mut result = vec![z, rescales as f64];
    for q in queries {
        let mut letters = [0.0; M];
        for s in &current {
            let x = s.letters[q[0]];
            if q.iter().all(|&i| s.letters[i] == x) {
                letters[x as usize] += s.weight / mass;
            }
        }
        result.extend(letters);
    }
    result
}

fn main() {
    let mut data = String::new();
    io::stdin().read_to_string(&mut data).unwrap();
    let mut f = data.split_whitespace();
    let mut model = [[0.0; M]; M + 1];
    for row in &mut model {
        for p in row.iter_mut() {
            *p = f.next().unwrap().parse().unwrap();
        }
        assert!((row.iter().sum::<f64>() - 1.0).abs() < 1e-8);
    }
    let mut out = io::BufWriter::new(io::stdout().lock());
    while let Some(count) = f.next() {
        let particles = count.parse().unwrap();
        let seed = f.next().unwrap().parse().unwrap();
        let width = f.next().unwrap().parse().unwrap();
        let limit = f.next().unwrap().parse().unwrap();
        let code = f.next().unwrap().as_bytes();
        let known = f.next().unwrap().as_bytes();
        let (init, slots) = setup(code, known, width, limit);
        let q: usize = f.next().unwrap().parse().unwrap();
        let queries: Vec<Vec<usize>> = (0..q)
            .map(|_| {
                f.next()
                    .unwrap()
                    .split(',')
                    .map(|s| s.parse::<usize>().unwrap() - 1)
                    .collect()
            })
            .collect();
        let row = simulate(&model, particles, seed, init, &slots, &queries);
        for x in row {
            out.write_all(&x.to_le_bytes()).unwrap();
        }
    }
}
