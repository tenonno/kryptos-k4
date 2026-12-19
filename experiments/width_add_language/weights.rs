// H247　H204の整数上界を再利用して枝の重みを合計する。
use std::io::{self, Read};

const N: usize = 13;
const M: usize = N * 2;
const BIN: usize = 1024;
const SCALE: i64 = 1_000_000;
type Assignment = [usize; N];
struct Rule {
    prev: Vec<usize>,
    delta: Vec<[i64; N]>,
}
struct Step {
    slot: usize,
    rules: Vec<Rule>,
}
struct Event {
    a: usize,
    b: usize,
    mass: Vec<f64>,
    max: Vec<i64>,
}
struct Sum {
    top: i64,
    max: i64,
    cut: i64,
    checked: u64,
    included: u64,
    leaves: u64,
    visits: u64,
    factorial: [u64; N + 1],
    steps: Vec<Step>,
    events: Vec<Event>,
    names: Assignment,
    assigned: Assignment,
    map: [usize; M + N],
    omitted: [u64; BIN + 1],
}
impl Sum {
    fn leaf(&mut self, score: i64, available: usize) {
        self.leaves += 1;
        let n = available.count_ones() as usize;
        let count = self.factorial[n];
        self.included += count;
        self.checked += count;
        let weight = ((score - self.top) as f64 / SCALE as f64).exp() * count as f64;
        for e in self.events.iter_mut() {
            let x = self.map[e.a];
            let y = self.map[e.b];
            if x < M && y < M {
                let index = x * M + y;
                e.mass[index] += weight;
                e.max[index] = e.max[index].max(score);
                continue;
            }
            let split = if x == M && y == M && e.a != e.b {
                n * (n - 1)
            } else {
                n
            };
            let unit = weight / split as f64;
            let mut left = if x < M { 1 << x } else { available };
            while left != 0 {
                let i = left.trailing_zeros() as usize;
                left &= left - 1;
                let first = if x < M { x } else { self.names[i] };
                let mut right = if y < M {
                    1 << y
                } else if e.a == e.b {
                    1 << i
                } else if x < M {
                    available
                } else {
                    available & !(1 << i)
                };
                while right != 0 {
                    let j = right.trailing_zeros() as usize;
                    right &= right - 1;
                    let index = first * M + if y < M { y } else { self.names[j] };
                    e.mass[index] += unit;
                    e.max[index] = e.max[index].max(score);
                }
            }
        }
    }
    fn visit(&mut self, h: usize, available: usize, upper: i64) {
        self.visits += 1;
        if h == self.steps.len() {
            self.leaf(upper, available);
            return;
        }
        let step = &self.steps[h];
        let slot = step.slot;
        let mut scores = [upper; N];
        for rule in step.rules.iter() {
            let mut id = 0;
            for &v in rule.prev.iter() {
                id = id * N + self.assigned[v];
            }
            for (a, &b) in scores.iter_mut().zip(&rule.delta[id]) {
                *a += b;
            }
        }
        let mut letters = available;
        while letters != 0 {
            let i = letters.trailing_zeros() as usize;
            letters &= letters - 1;
            let next = scores[i];
            if next < self.cut {
                let copies = self.factorial[N - h - 1];
                let b = (((self.top - next.min(self.max)) * 8 / SCALE) as usize).min(BIN);
                self.omitted[b] += copies;
                self.checked += copies;
            } else {
                self.assigned[slot] = i;
                self.map[M + slot] = self.names[i];
                self.visit(h + 1, available ^ (1 << i), next);
            }
        }
    }
}
fn main() {
    let mut buf = Vec::new();
    io::stdin().read_to_end(&mut buf).unwrap();
    let mut iter = buf
        .chunks_exact(8)
        .map(|x| i64::from_le_bytes(x.try_into().unwrap()));
    let mut read = || iter.next().unwrap();
    let top = read();
    let max = read();
    let cut = read();
    let names = std::array::from_fn(|_| read() as usize);
    let events = (0..read())
        .map(|_| Event {
            a: read() as usize,
            b: read() as usize,
            mass: vec![0.; M * M],
            max: vec![i64::MIN; M * M],
        })
        .collect();
    let upper = read();
    let mut steps = Vec::new();
    for _ in 0..read() {
        let slot = read() as usize;
        let mut rules = Vec::new();
        for _ in 0..read() {
            let prev: Vec<_> = (0..read()).map(|_| read() as usize).collect();
            let delta = (0..N.pow(prev.len() as u32))
                .map(|_| std::array::from_fn(|_| read()))
                .collect();
            rules.push(Rule { prev, delta });
        }
        steps.push(Step { slot, rules });
    }
    assert!(iter.next().is_none());
    let factorial = std::array::from_fn(|j| (1..=j as u64).product());
    let mut s = Sum {
        top,
        max,
        cut,
        checked: 0,
        included: 0,
        leaves: 0,
        visits: 0,
        factorial,
        steps,
        events,
        names,
        map: std::array::from_fn(|i| if i < M { i } else { M }),
        assigned: [0; N],
        omitted: [0; BIN + 1],
    };
    s.visit(0, (1 << N) - 1, upper);
    assert!(s.checked == s.factorial[N] && s.included + s.omitted.iter().sum::<u64>() == s.checked);
    println!("{} {} {} {}", s.included, s.leaves, s.visits, s.checked);
    for (i, &count) in s.omitted.iter().enumerate() {
        if count > 0 {
            println!("b {} {}", i, count);
        }
    }
    for (k, event) in s.events.iter().enumerate() {
        for (i, &v) in event.mass.iter().enumerate() {
            if v > 0.0 {
                println!("e {} {} {} {:.17e} {}", k, i / M, i % M, v, event.max[i]);
            }
        }
    }
}
