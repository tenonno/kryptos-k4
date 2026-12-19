//! H264　全位置の偶奇に合う英字連鎖から独立に抽出し、両開始の種類数を同時集計。
use std::io::{self, Read};

const N: usize = 97;
const A: usize = 26;
const H: usize = A / 2;
const D: usize = N / 2 + 1;
const TARGET: usize = 40;
type Model = [[f64; A]; A + 1];
type Labels = [usize; A];

struct Rng(u64);
impl Rng {
    fn uniform(&mut self) -> f64 {
        self.0 = self.0.wrapping_add(0x9e3779b97f4a7c15);
        let mut x = self.0;
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        ((x ^ (x >> 31)) >> 11) as f64 / (1u64 << 53) as f64
    }
}

struct Step {
    pos: usize,
    restart: bool,
    letters: [usize; H],
    cut: [[f64; H - 1]; A + 1],
}

fn backward(
    q: &[usize],
    fixed: &[usize],
    part: &Labels,
    model: &Model,
    trace: bool,
) -> (f64, Vec<Step>) {
    let mut choices = [[0usize; H]; 2];
    let mut size = [0; 2];
    for (i, &b) in part.iter().enumerate() {
        choices[b][size[b]] = i;
        size[b] += 1;
    }
    assert_eq!(size, [H, H]);
    let mut path = Vec::new();
    let mut future = [1.; A];
    let mut z = 1.;
    for i in (0..N).rev() {
        if fixed[i] != A {
            assert_eq!(part[fixed[i]], q[i]);
            future = [1.; A];
            continue;
        }
        let start = i == 0 || fixed[i - 1] != A;
        let mut step = Step {
            pos: i,
            restart: start,
            letters: choices[q[i]],
            cut: [[0.; H - 1]; A + 1],
        };
        let mut previous = [0.; A];
        let (lo, hi) = if start { (A, A + 1) } else { (0, A) };
        for p in lo..hi {
            let mut mass = 0.;
            for (j, &x) in step.letters.iter().enumerate() {
                mass += model[p][x] * future[x];
                if trace && j < H - 1 {
                    step.cut[p][j] = mass;
                }
            }
            assert!(mass > 0. && mass.is_finite());
            if trace {
                for point in &mut step.cut[p] {
                    *point /= mass;
                }
            }
            // H243と同じく一様な英字が各位置の偶奇に合う確率1/2を除く。
            if start {
                z *= 2. * mass;
            } else {
                previous[p] = 2. * mass;
            }
        }
        if trace {
            path.push(step);
        }
        future = previous;
    }
    path.reverse();
    (z, path)
}

fn main() {
    let mut source = String::new();
    io::stdin().read_to_string(&mut source).unwrap();
    let mut data = source.split_whitespace();
    let samples: u32 = data.next().unwrap().parse().unwrap();
    let mut rng = Rng(data.next().unwrap().parse().unwrap());
    let count: usize = data.next().unwrap().parse().unwrap();
    let q: [usize; N] = std::array::from_fn(|_| data.next().unwrap().parse().unwrap());
    let fixed: [usize; N] = std::array::from_fn(|_| data.next().unwrap().parse().unwrap());
    let model: Model =
        std::array::from_fn(|_| std::array::from_fn(|_| data.next().unwrap().parse().unwrap()));
    let mut parts = Vec::<Labels>::new();
    let mut weights = Vec::new();
    let mut cdf = Vec::new();
    let mut total = 0.;
    for _ in 0..count {
        let labels = std::array::from_fn(|_| data.next().unwrap().parse().unwrap());
        let (z, _) = backward(&q, &fixed, &labels, &model, false);
        total += z;
        cdf.push(total);
        weights.push(z);
        parts.push(labels);
    }
    assert!(data.next().is_none());
    let mut draws = vec![0u32; count];
    for _ in 0..samples {
        let r = rng.uniform() * total;
        let j = cdf.partition_point(|&t| t <= r).min(count - 1);
        draws[j] += 1;
    }
    let mut seen = [[0u32; A * A]; 2];
    let mut joint = [[0u32; D]; D];
    let mut freq = [[[[0u32; A]; 4]; D]; 2];
    let mut serial = 0u32;
    let mut text = fixed;
    for (id, n) in draws.iter().enumerate() {
        if *n == 0 {
            continue;
        }
        let (z, path) = backward(&q, &fixed, &parts[id], &model, true);
        assert_eq!(weights[id], z);
        for _ in 0..*n {
            serial += 1;
            let mut prev = A;
            for step in &path {
                if step.restart {
                    prev = A;
                }
                let u = rng.uniform();
                let j = step.cut[prev]
                    .iter()
                    .map(|&x| usize::from(x <= u))
                    .sum::<usize>();
                prev = step.letters[j];
                text[step.pos] = prev;
            }
            let mut kinds = [0usize; 2];
            for (j, w) in text.windows(2).enumerate() {
                let side = j % 2;
                let old = &mut seen[side][A * w[0] + w[1]];
                kinds[side] += usize::from(*old != serial);
                *old = serial;
            }
            joint[kinds[0]][kinds[1]] += 1;
            for side in 0..2 {
                for j in 0..4 {
                    freq[side][kinds[side]][j][text[TARGET + j]] += 1;
                }
            }
        }
    }
    assert_eq!(serial, samples);
    println!("{:?}", weights);
    println!("{:?}", draws);
    println!("{:?}", joint);
    println!("{:?}", freq);
}
