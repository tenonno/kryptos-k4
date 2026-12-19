// H161の整数上界の減少分を受け取り、順列の最大値・同点数を求める。
use std::io::{self, Read};

const N: usize = 13;
type Choice = [usize; N];

struct Rule {
    previous: Vec<usize>,
    change: Vec<[i64; N]>,
}

struct Stage {
    variable: usize,
    rules: Vec<Rule>,
}

struct Search {
    levels: Vec<Stage>,
    absent: Vec<usize>,
    values: Choice,
    best: Choice,
    highest: i64,
    ties: u64,
    checked: u64,
    nodes: u64,
    fact: [u64; N+1],
}

impl Search {
    fn walk(&mut self, depth: usize, pool: usize, score: i64) {
        self.nodes += 1;
        if depth == self.levels.len() {
            let mut unused = pool;
            for &slot in &self.absent {
                self.values[slot] = unused.trailing_zeros() as usize;
                unused &= unused-1;
            }
            let copies = self.fact[self.absent.len()];
            self.checked += copies;
            if score > self.highest {
                self.highest = score;
                self.ties = 0;
                self.best = self.values;
            }
            if score == self.highest {
                self.ties += copies;
                self.best = self.best.min(self.values);
            }
            return;
        }
        let stage = &self.levels[depth];
        let v = stage.variable;
        let mut scores = [score; N];
        for rule in &stage.rules {
            let mut offset = 0;
            for &k in &rule.previous {
                offset = offset*N+self.values[k];
            }
            let step = &rule.change[offset];
            for i in 0..N { scores[i] += step[i]; }
        }
        let mut options = [(0i64, 0usize); N];
        let mut n = 0;
        let mut remaining = pool;
        while remaining > 0 {
            let letter = remaining.trailing_zeros() as usize;
            remaining &= remaining-1;
            if scores[letter] < self.highest {
                self.checked += self.fact[N-depth-1];
            } else {
                options[n] = (scores[letter], letter);
                n += 1;
            }
        }
        options[..n].sort_unstable_by_key(|&(score, _)| std::cmp::Reverse(score));
        for &(next, letter) in &options[..n] {
            if next < self.highest {
                self.checked += self.fact[N-depth-1];
                continue;
            }
            self.values[v] = letter;
            self.walk(depth+1, pool ^ (1<<letter), next);
        }
    }
}

fn main() {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).unwrap();
    let mut numbers = input.chunks_exact(8).map(|s| i64::from_le_bytes(s.try_into().unwrap()));
    let mut fetch = || numbers.next().unwrap();
    let initial = fetch();
    let mut levels = Vec::new();
    for _ in 0..fetch() {
        let variable = fetch() as usize;
        let mut rules = Vec::new();
        for _ in 0..fetch() {
            let previous: Vec<_> = (0..fetch()).map(|_| fetch() as usize).collect();
            let change: Vec<[i64; N]> = (0..N.pow(previous.len() as u32))
                .map(|_| std::array::from_fn(|_| fetch())).collect();
            rules.push(Rule {previous, change});
        }
        levels.push(Stage {variable, rules});
    }
    assert_eq!(numbers.next(), None);
    let absent = (0..N).filter(|&k| !levels.iter().any(|v| v.variable == k)).collect();
    let fact = std::array::from_fn(|i| (1..=i as u64).product());
    let mut s = Search {levels, absent, values: [0; N], best: [0; N], highest: i64::MIN,
                        ties: 0, checked: 0, nodes: 0, fact};
    s.walk(0, (1<<N)-1, initial);
    assert_eq!(s.checked, s.fact[N]);
    assert!(s.ties > 0);
    print!("{} {} {} {}", s.highest, s.ties, s.nodes, s.checked);
    for &v in &s.best { print!(" {}", v); }
    println!();
}
