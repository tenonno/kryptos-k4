// H235 一様な二字組表の割当を周辺化し、英字連鎖を逐次サンプリングする。
use std::io::{self, BufRead, Write};

const B: usize = 26;
const M: usize = B * B;
const N: usize = 97;
const GAP: u8 = B as u8;
const WATCH: [usize; 9] = [14, 15, 35, 46, 60, 78, 7, 47, 79];
const SIGNALS: usize = 11;
type Text = [u8; N];

fn text(s: &str) -> Text {
    assert_eq!(s.len(), N);
    std::array::from_fn(|k| match s.as_bytes()[k] {
        b'?' => GAP,
        x @ b'A'..=b'Z' => x - b'A',
        _ => panic!("alphabet"),
    })
}

fn label(t: &Text, i: usize) -> usize {
    t[i] as usize * B + t[i + 1] as usize
}

struct Rng(u64);
impl Rng {
    fn unit(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) >> 11) as f64 * (1.0 / 9007199254740992.0)
    }
}

#[derive(Clone, Copy, Default)]
struct Law {
    prob: [f64; B],
    cut: [f64; B],
    alt: [u8; B],
}

impl Law {
    fn build(p: &[f64]) -> Law {
        let n: f64 = p.iter().sum();
        let mut r = Law::default();
        let (mut low, mut high) = (Vec::new(), Vec::new());
        for i in 0..B {
            r.prob[i] = p[i] / n;
            r.cut[i] = B as f64 * r.prob[i];
            if r.cut[i] < 1.0 {
                low.push(i)
            } else {
                high.push(i)
            }
        }
        while !low.is_empty() && !high.is_empty() {
            let i = low.pop().unwrap();
            let j = high.pop().unwrap();
            r.alt[i] = j as u8;
            r.cut[j] -= 1.0 - r.cut[i];
            if r.cut[j] < 1.0 {
                low.push(j)
            } else {
                high.push(j)
            }
        }
        for i in low.into_iter().chain(high) {
            r.cut[i] = 1.0;
        }
        r
    }

    #[inline]
    fn draw(&self, rng: &mut Rng) -> u8 {
        let u = rng.unit() * B as f64;
        let i = u as usize;
        if u - (i as f64) < self.cut[i] {
            i as u8
        } else {
            self.alt[i]
        }
    }
}

#[derive(Clone, Copy)]
struct Particle {
    plain: Text,
    used: [u64; 11],
    weight: f64,
}
impl Particle {
    #[inline]
    fn allocate(&mut self, z: usize) -> bool {
        let cell = &mut self.used[z / 64];
        let bit = 1 << (z % 64);
        if *cell & bit != 0 {
            return false;
        }
        *cell |= bit;
        true
    }
}

// 片側の刻字だけを見せた2組。全て見える組の割当を固定してから、
// 未使用の出力を重複なく割り当てる場合の数を数える。
struct Partial {
    sites: [usize; 2],
    side: [usize; 2],
    free: usize,
    matches: [usize; 2],
    both: usize,
}

impl Partial {
    fn new(ct: &Text, sites: &[usize], assigned: &[usize; M]) -> Self {
        let mut p = Partial {
            sites: [sites[0], sites[1]],
            side: [0, 0],
            free: 0,
            matches: [0, 0],
            both: 0,
        };
        for k in 0..2 {
            p.side[k] = (ct[sites[k]] == GAP) as usize;
        }
        for (z, &a) in assigned.iter().enumerate() {
            if a != N {
                continue;
            }
            let value = [(z / B) as u8, (z % B) as u8];
            let mut joint = true;
            p.free += 1;
            for k in 0..2 {
                let s = p.side[k];
                if value[s] == ct[sites[k] + s] {
                    p.matches[k] += 1;
                } else {
                    joint = false;
                }
            }
            if joint {
                p.both += 1;
            }
        }
        p
    }

    fn probability(&self, t: &Text, ct: &Text, complete: &[usize]) -> f64 {
        let mut taken = [false; 2];
        for k in 0..2 {
            let i = self.sites[k];
            let s = self.side[k];
            if let Some(&j) = complete.iter().find(|&&j| label(t, j) == label(t, i)) {
                if ct[i + s] != ct[j + s] {
                    return 0.0;
                }
                taken[k] = true;
            }
        }
        let m = self.free as f64;
        match taken {
            [true, true] => 1.0,
            [false, true] => self.matches[0] as f64 / m,
            [true, false] => self.matches[1] as f64 / m,
            [false, false] => {
                if label(t, self.sites[0]) == label(t, self.sites[1]) {
                    self.both as f64 / m
                } else {
                    (self.matches[0] * self.matches[1] - self.both) as f64 / (m * (m - 1.0))
                }
            }
        }
    }
}

struct Estimate {
    status: &'static str,
    log_prob: f64,
    repeats: usize,
    resamples: usize,
    values: [f64; SIGNALS + 9 * B],
}

fn estimate(
    seed: u64,
    n: usize,
    offset: usize,
    detail: bool,
    ct: &Text,
    pin: &Text,
    laws: &[Law; B + 1],
    pinned: f64,
) -> Estimate {
    let mut rng = Rng(seed);
    let mut start = Particle {
        plain: *pin,
        used: [0; 11],
        weight: 1.0,
    };
    let mut assigned = [N; M];
    let mut must = [[GAP; 2]; M];
    let mut complete = Vec::new();
    let mut partial = Vec::new();
    let mut repeats = 0;
    let mut bad = false;
    for i in (offset..N - 1).step_by(2) {
        match (ct[i] != GAP, ct[i + 1] != GAP) {
            (false, false) => continue,
            (true, true) => {}
            _ => {
                partial.push(i);
                continue;
            }
        }
        let z = label(ct, i);
        if assigned[z] == N {
            assigned[z] = i;
            complete.push(i);
        } else {
            repeats += 1;
        }
        for k in 0..2 {
            if pin[i + k] != GAP {
                bad |= must[z][k] != GAP && must[z][k] != pin[i + k];
                must[z][k] = pin[i + k];
            }
        }
    }
    let mut ans = Estimate {
        status: "structural",
        log_prob: f64::NEG_INFINITY,
        repeats,
        resamples: 0,
        values: [0.0; SIGNALS + B * 9],
    };
    for &i in &complete {
        let [a, b] = must[label(ct, i)];
        if a != GAP && b != GAP {
            bad |= !start.allocate(a as usize * B + b as usize);
        }
    }
    if bad {
        return ans;
    }
    assert!(partial.is_empty() || partial.len() == 2);
    let incomplete = (!partial.is_empty()).then(|| Partial::new(ct, &partial, &assigned));
    let mut pop = vec![start; n];
    let mut next = vec![start; n];
    let mut total = 0.0;
    ans.status = "empty";
    // 各ステップが単字か二字組。両側が公開語なら最初に確保しただけでよい。
    let mut i = 0;
    while i < N {
        let len = if i < offset || i + 1 == N { 1 } else { 2 };
        let observed = len == 2 && ct[i] != GAP && ct[i + 1] != GAP;
        let z = if observed { label(ct, i) } else { 0 };
        let first = if observed { assigned[z] } else { N };
        let force = if observed { must[z] } else { [GAP; 2] };
        let fresh = first == i && force.contains(&GAP);
        if pin[i..i + len].iter().all(|&ch| ch != GAP) {
            i += len;
            continue;
        }
        let mut sw = 0.0;
        let mut sw2 = 0.0;
        for part in pop.iter_mut() {
            if part.weight == 0.0 {
                continue;
            }
            for k in 0..len {
                let j = i + k;
                if pin[j] != GAP {
                    continue;
                }
                let prev = if j == 0 || pin[j - 1] != GAP {
                    GAP
                } else {
                    part.plain[j - 1]
                };
                let law = &laws[prev as usize];
                let fix = if first < i {
                    part.plain[first + k]
                } else {
                    force[k]
                };
                if fix == GAP {
                    part.plain[j] = law.draw(&mut rng);
                } else {
                    part.plain[j] = fix;
                    part.weight *= law.prob[fix as usize];
                }
            }
            if fresh && !part.allocate(label(&part.plain, i)) {
                part.weight = 0.0;
            }
            sw += part.weight;
            sw2 += part.weight * part.weight;
        }
        if sw == 0.0 {
            return ans;
        }
        i += len;
        if i < N && sw * sw < 0.5 * n as f64 * sw2 {
            total += (sw / n as f64).ln();
            ans.resamples += 1;
            let offset = rng.unit();
            let mut from = 0;
            let mut covered = pop[0].weight;
            for (index, dest) in next.iter_mut().enumerate() {
                let at = (offset + index as f64) * (sw / n as f64);
                while covered <= at && from + 1 < n {
                    from += 1;
                    covered += pop[from].weight;
                }
                *dest = pop[from];
                dest.weight = 1.0;
            }
            std::mem::swap(&mut pop, &mut next);
        }
    }
    let mut sw = 0.0;
    for part in &pop {
        if part.weight == 0.0 {
            continue;
        }
        let t = &part.plain;
        let weight = part.weight
            * incomplete
                .as_ref()
                .map_or(1.0, |q| q.probability(t, ct, &complete));
        sw += weight;
        if !detail {
            continue;
        }
        let [a, b, c, d, e, f, g, h, j] = WATCH.map(|k| t[k - 1]);
        let flags = [
            a == t[33],
            b == c,
            d == f,
            h == j,
            d == e && e == f,
            g == h && h == j,
            a == t[33] && b == c,
            d == f && h == j,
            e == f,
            g == j,
            a == t[33] && b == c && d == f && h == j,
        ];
        for (k, ok) in flags.iter().enumerate() {
            if *ok {
                ans.values[k] += weight;
            }
        }
        for (k, pos) in WATCH.iter().enumerate() {
            ans.values[SIGNALS + B * k + t[pos - 1] as usize] += weight;
        }
    }
    if sw == 0.0 {
        return ans;
    }
    for x in &mut ans.values {
        *x /= sw;
    }
    total += (sw / n as f64).ln();
    total -= (B as f64).ln();
    for j in 0..complete.len() {
        total -= ((M - j) as f64).ln();
    }
    let free = ct.iter().filter(|&&x| x != GAP).count() - pin.iter().filter(|&&x| x != GAP).count();
    ans.log_prob = total - pinned + free as f64 * (B as f64).ln();
    ans.status = "ok";
    ans
}

fn main() {
    let mut lines = io::stdin().lock().lines().map(Result::unwrap);
    let pin = text(&lines.next().unwrap());
    let counts: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let pinned: Vec<f64> = lines
        .next()
        .unwrap()
        .split_whitespace()
        .map(|s| s.parse().unwrap())
        .collect();
    let mut laws = [Law::default(); B + 1];
    let mut totals = [0.0; B];
    for i in 0..B {
        let row = &counts[B * i..B * (i + 1)];
        totals[i] = row.iter().sum();
        laws[i] = Law::build(row);
    }
    laws[B] = Law::build(&totals);
    let mut out = io::BufWriter::new(io::stdout().lock());
    for line in lines {
        let mut f = line.split_whitespace();
        let seed = f.next().unwrap().parse().unwrap();
        let n = f.next().unwrap().parse().unwrap();
        let offset = f.next().unwrap().parse().unwrap();
        let detail = f.next().unwrap() == "1";
        let ct = text(f.next().unwrap());
        let result = estimate(seed, n, offset, detail, &ct, &pin, &laws, pinned[offset]);
        write!(
            out,
            "{} {} {} {}",
            result.status, result.log_prob, result.repeats, result.resamples
        )
        .unwrap();
        if detail && result.status == "ok" {
            for val in result.values {
                write!(out, " {}", val).unwrap();
            }
        }
        writeln!(out).unwrap();
    }
}
