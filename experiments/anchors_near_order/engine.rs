// 9列の共通加算と、反復した刻字対の同一性から18個の初期値・送りを全列挙する。
use std::time::{Duration, Instant};

const K: usize = 18;
const M: usize = 26;
const N: usize = 97;
type Eq = [i32; K + M];
type Order = [i32; M];
type Key = [i32; K];

fn offsets(i: usize, sign: i32, row: &mut Eq) {
    row[i % 9] += sign;
    row[i % 9 + 9] += sign * (i / 9) as i32;
}

struct Space {
    conditions: Vec<(i32, Vec<(usize, i32)>)>,
    particular: [Order; K],
    offsets: Vec<Key>,
}

fn solve(mut rows: Vec<Eq>, m: i32) -> Space {
    let mut dependent = Vec::new();
    let mut free = Vec::new();
    for col in 0..K {
        let p = dependent.len();
        let Some(found) = (p..rows.len()).find(|&j| rows[j][col] % m != 0) else {
            free.push(col);
            continue;
        };
        dependent.push(col);
        rows.swap(p, found);
        let inv = (1..m).find(|&n| (rows[p][col] * n).rem_euclid(m) == 1).unwrap();
        rows[p] = rows[p].map(|x| (x * inv).rem_euclid(m));
        for j in 0..rows.len() {
            let k = rows[j][col];
            if k == 0 || j == p { continue; }
            for h in 0..(K + M) {
                rows[j][h] = (rows[j][h] - k * rows[p][h]).rem_euclid(m);
            }
        }
    }
    let mut particular = [[0; M]; K];
    for (i, &col) in dependent.iter().enumerate() {
        particular[col].copy_from_slice(&rows[i][K..]);
    }
    let mut conditions = Vec::new();
    for e in &rows[dependent.len()..] {
        let terms: Vec<_> = e[K..].iter().copied().enumerate().filter(|&(_, v)| v % m != 0).collect();
        if !terms.is_empty() { conditions.push((m, terms)); }
    }
    let mut offsets = Vec::new();
    for mut tag in 0..m.pow(free.len() as u32) {
        let mut o = [0; K];
        for &col in &free {
            o[col] = tag % m;
            tag /= m;
        }
        for (i, &col) in dependent.iter().enumerate() {
            o[col] = (-free.iter().map(|&q| rows[i][q] * o[q]).sum::<i32>()).rem_euclid(m);
        }
        offsets.push(o);
    }
    Space { conditions, particular, offsets }
}

fn encode(a: &[i32]) -> String {
    a.iter().map(|&v| (v as u8 + b'A') as char).collect()
}

struct Search {
    ct: [usize; N],
    given: Vec<usize>,
    pairs: Vec<usize>,
    colors: [usize; N],
    conditions: Vec<(i32, Vec<(usize, i32)>)>,
    coefficients: [Order; K],
    shifts: Vec<(Key, [i32; N])>,
    limit: u64,
    end: Instant,
    visited: u64,
    checked: u64,
    hits: u64,
    adjacent: bool,
}

impl Search {
    fn test_keys(&mut self, order: &Order) {
        let mut y = [0; M];
        for (j, &x) in order.iter().enumerate() { y[x as usize] = j as i32; }
        for (m, terms) in &self.conditions {
            if terms.iter().map(|&(j, v)| y[j]*v).sum::<i32>() % m != 0 { return; }
        }
        self.checked += 1;
        let base: Key = self.coefficients.map(|co| co.iter().zip(y).map(|(v,z)| v*z).sum::<i32>() % 26);
        let mut shifts = [0; N];
        for i in 0..N {
            let w = base[i % 9] + (i / 9) as i32*base[i % 9 + 9];
            shifts[i] = (y[self.ct[i]]-w).rem_euclid(26) + 26;
        }
        'keys: for (add, sub) in &self.shifts {
            let mut present = 0u32;
            for &i in &self.given {
                let r = (shifts[i]-sub[i]) % 26;
                if present & (1 << r) != 0 { continue 'keys; }
                present |= 1 << r;
            }
            let mut seen = [0u32; 2];
            let mut raw = [0; N];
            for i in 0..N {
                let r = (shifts[i]-sub[i]) % 26;
                let b = self.colors[i];
                if seen[1-b] & (1 << r) != 0 { continue 'keys; }
                seen[b] |= 1 << r;
                raw[i] = r;
            }
            if seen.iter().any(|b| b.count_ones() > 13) { continue; }
            let mut paired = [false; M*M];
            for &i in &self.pairs {
                let pair = (raw[i]*26 + raw[i+1]) as usize;
                if paired[pair] { continue 'keys; }
                paired[pair] = true;
            }
            let key: Key = std::array::from_fn(|i| (base[i]+add[i]) % 26);
            self.hits += 1;
            println!("ok {} {}", encode(order), encode(&key));
        }
    }

    fn visit(&mut self, order: &mut Order, start: usize, left: usize) -> bool {
        if left == 0 {
            if self.visited == self.limit ||
                (self.visited & 16383 == 0 && Instant::now() >= self.end) { return false; }
            self.visited += 1;
            self.test_keys(order);
            return true;
        }
        // 新たに動かす最大添字を小さい順に追加する。一つの置換につき表現は一通り。
        for k in start..M {
            if self.adjacent {
                for d in 1..=k.min(left) {
                    order[k-d..=k].rotate_right(1);
                    if !self.visit(order, k+1, left-d) { return false; }
                    order[k-d..=k].rotate_left(1);
                }
            } else {
                for j in 0..k {
                    order.swap(j, k);
                    if !self.visit(order, k+1, left-1) { return false; }
                    order.swap(j, k);
                }
            }
        }
        true
    }

    // 上界の構成用。番号の偶奇が合わない両群を一対ずつ取り替える。
    fn repair(&mut self, order: &mut Order, todo: &[usize], choices: &mut [usize]) -> bool {
        if todo.is_empty() { return self.visit(order, 0, 0); }
        for j in 0..choices.len() {
            choices.swap(0, j);
            order.swap(todo[0], choices[0]);
            if !self.repair(order, &todo[1..], &mut choices[1..]) { return false; }
            order.swap(todo[0], choices[0]);
            choices.swap(0, j);
        }
        true
    }
}

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let ct: [usize; N] = std::array::from_fn(|i| (args[1].as_bytes()[i]-b'A') as usize);
    let mut order: Order = std::array::from_fn(|i| (args[3].as_bytes()[i]-b'A') as i32);
    let mut first = [None; M];
    let mut blocks = [None; M*M];
    let mut given = Vec::new();
    let mut pairs = Vec::new();
    let mut eqs = vec![[0; K+M]];
    eqs[0][0] = 1;
    let mut equal = |a: usize, b: usize| {
        let mut row = [0; K+M];
        offsets(a, 1, &mut row);
        offsets(b, -1, &mut row);
        row[K+ct[a]] += 1;
        row[K+ct[b]] -= 1;
        eqs.push(row);
    };
    for (i, c) in args[2].bytes().enumerate() {
        if c == b'?' { continue; }
        let idx = (c-b'A') as usize;
        if let Some(j) = first[idx] { equal(i,j); }
        else { first[idx] = Some(i); given.push(i); }
    }
    for i in (0..N-1).step_by(2) {
        let idx = ct[i]*26+ct[i+1];
        if let Some(j) = blocks[idx] { equal(i,j); equal(i+1,j+1); }
        else { blocks[idx] = Some(i); pairs.push(i); }
    }
    let mut two = solve(eqs.clone(), 2);
    let thirteen = solve(eqs, 13);
    let crt = |a, b| (13*a + 14*b) % 26;
    println!("ranks {} {}", two.offsets.len(), thirteen.offsets.len());
    let mut shifts = Vec::new();
    for h in &thirteen.offsets {
        for b in &two.offsets {
            let k: Key = std::array::from_fn(|i| crt(b[i], h[i]));
            let sub = std::array::from_fn(|i| (k[i % 9] + (i/9) as i32*k[i % 9 + 9]) % 26);
            shifts.push((k, sub));
        }
    }
    two.conditions.extend(thirteen.conditions);
    let coefficients = std::array::from_fn(|i| std::array::from_fn(|j|
        crt(two.particular[i][j], thirteen.particular[i][j])));
    let mut engine = Search {
        ct, given, pairs, colors: std::array::from_fn(|i| (i+1+ct[i]) % 2),
        conditions: two.conditions, coefficients, shifts,
        adjacent: args[4] == "adjacent", limit: args[5].parse().unwrap(),
        end: Instant::now() + Duration::from_secs(args[6].parse().unwrap()),
        visited: 0, checked: 0, hits: 0,
    };
    if args[4] == "repair" {
        for desired in 0..=1 {
            let mut even = Vec::new();
            let mut odd = Vec::new();
            for i in 0..M {
                if (i + order[i] as usize) % 2 == desired { continue; }
                if i % 2 == 0 { even.push(i); } else { odd.push(i); }
            }
            assert_eq!(even.len(), odd.len());
            let (n, k) = (engine.visited, engine.checked);
            engine.hits = 0;
            let done = engine.repair(&mut order, &even, &mut odd);
            println!("layer {} {} {} {} {}", even.len(), engine.visited-n, engine.checked-k,
                     engine.hits, done as usize);
            if !done { break; }
        }
        return;
    }
    if args[4] == "four" {
        let done = engine.visit(&mut order, 1, 4);
        println!("layer {} {} {} {} {}", 4, engine.visited, engine.checked, engine.hits, done as usize);
        return;
    }
    let extended = args[4] == "through3";
    for distance in 0..=if extended { 3 } else { M*(M-1)/2 } {
        let (n, k) = (engine.visited, engine.checked);
        engine.hits = 0;
        let done = engine.visit(&mut order, 1, distance);
        println!("layer {} {} {} {} {}", distance, engine.visited-n, engine.checked-k,
                 engine.hits, done as usize);
        if !done || (!extended && engine.hits != 0) { break; }
    }
}
