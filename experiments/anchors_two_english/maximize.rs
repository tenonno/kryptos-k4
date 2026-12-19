// 同じ未確定文字を先頭に持つ項の上界を先に足し、残る文字を分枝限定。
use std::io::{self, Read, Write};

const K: usize = 13;
type Row = [i32; K];
const NEG: i32 = -1_900_000_000;

struct Term {
    vars: Vec<usize>,
    // head[h] は先頭 h 個を決めたときの残りの最大値。
    head: Vec<Vec<i32>>,
}

struct Search {
    terms: Vec<Term>,
    used: usize,
    digits: [usize; K],
    winner: [usize; K],
    nodes: usize,
    best: i32,
}

impl Search {
    fn visit(&mut self, depth: usize, free: usize, base: i32) {
        self.nodes += 1;
        let mut score = base;
        let mut upper = [[0; K]; K];
        for term in &self.terms {
            let mut index = 0;
            let mut n = 0;
            while n < term.vars.len() && term.vars[n] < depth {
                index = K * index + self.digits[term.vars[n]];
                n += 1;
            }
            if n == term.vars.len() {
                score += term.head[n][index];
            } else {
                let src = &term.head[n + 1][K * index..K * index + K];
                let row = &mut upper[term.vars[n]];
                for i in 0..K {
                    row[i] += src[i];
                }
            }
        }
        if depth == self.used {
            if score > self.best {
                self.best = score;
                self.winner = self.digits;
                let mut rest = free;
                for i in depth..K {
                    self.winner[i] = rest.trailing_zeros() as usize;
                    rest &= rest - 1;
                }
            }
            return;
        }
        let mut bound = score;
        // 各行の最大値は他の行と同じ文字を使ってもよいので上界。
        let mut first = 0;
        for v in depth..self.used {
            let mut pool = free;
            let mut top = NEG;
            while pool > 0 {
                top = top.max(upper[v][pool.trailing_zeros() as usize]);
                pool &= pool - 1;
            }
            if v == depth {
                first = top;
            }
            bound += top;
        }
        if bound <= self.best {
            return;
        }
        // 未使用英字を一つずつ試す。枝ごとに現変数の上界を差し替える。
        let row: Row = upper[depth];
        let mut pool = free;
        while pool > 0 {
            let mut rest = pool;
            let mut best = rest.trailing_zeros() as usize;
            while rest > 0 {
                let i = rest.trailing_zeros() as usize;
                if row[i] > row[best] {
                    best = i;
                }
                rest &= rest - 1;
            }
            if bound - first + row[best] <= self.best {
                break;
            }
            self.digits[depth] = best;
            self.visit(depth + 1, free ^ (1 << best), base);
            pool ^= 1 << best;
        }
    }
}

fn main() {
    let mut input = Vec::new();
    io::stdin().read_to_end(&mut input).unwrap();
    let mut nums = input
        .chunks_exact(4)
        .map(|b| i32::from_le_bytes(b.try_into().unwrap()));
    let mut out = io::BufWriter::new(io::stdout().lock());
    while let Some(base) = nums.next() {
        let count = nums.next().unwrap();
        let mut engine = Search {
            terms: Vec::new(),
            used: 0,
            digits: [0; K],
            winner: [0; K],
            nodes: 0,
            best: NEG,
        };
        for _ in 0..count {
            let size = nums.next().unwrap() as usize;
            let vars: Vec<_> = (0..size).map(|_| nums.next().unwrap() as usize).collect();
            engine.used = engine.used.max(1 + vars.last().unwrap());
            let mut head = vec![Vec::new(); size + 1];
            head[size] = (0..K.pow(size as u32))
                .map(|_| nums.next().unwrap())
                .collect();
            for depth in (1..size).rev() {
                head[depth] = head[depth + 1]
                    .chunks_exact(K)
                    .map(|row| *row.iter().max().unwrap())
                    .collect();
            }
            engine.terms.push(Term { vars, head });
        }
        engine.visit(0, (1 << K) - 1, base);
        write!(out, "{} {}", engine.best, engine.nodes).unwrap();
        for v in engine.winner {
            write!(out, " {}", v).unwrap();
        }
        writeln!(out).unwrap();
    }
}
