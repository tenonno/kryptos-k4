// H195. 順位の偶奇を既知として残りを法13で解く。列の先頭の初期値は法13で0。
use std::io::{self, Read};
use std::time::{Duration, Instant};

const N: usize = 97;
const W: usize = 9;
const M: usize = 26;
const MAX: usize = 20;
type Form = [i16; MAX + 1];
fn red(x: i16) -> i16 {
    x.rem_euclid(13)
}
fn lift(x: i16, bit: usize) -> usize {
    let u = red(x) as usize;
    u + 13 * ((u ^ bit) & 1)
}
fn var(i: usize) -> Form {
    let mut z = [0; MAX + 1];
    z[i] = 1;
    z
}
fn sub(mut a: Form, b: &Form, k: i16) -> Form {
    for j in 0..=MAX {
        a[j] = red(a[j] - k * b[j]);
    }
    a
}
fn diff(a: Form, b: &Form) -> Form {
    sub(a, b, 1)
}

#[derive(Clone)]
struct System {
    bases: Vec<(usize, Form)>,
}
impl System {
    fn reduce(&self, mut f: Form) -> Form {
        for (j, row) in &self.bases {
            if f[*j] != 0 {
                f = sub(f, row, f[*j]);
            }
        }
        f
    }
    fn insert(&mut self, f: Form) -> bool {
        let mut r = self.reduce(f);
        let Some(j) = (0..MAX).find(|&h| r[h] != 0) else {
            return r[MAX] == 0;
        };
        let k = (1..13).find(|u| red(r[j] * u) == 1).unwrap();
        for x in &mut r {
            *x = red(*x * k);
        }
        for (_, b) in &mut self.bases {
            if b[j] != 0 {
                *b = sub(*b, &r, b[j]);
            }
        }
        self.bases.push((j, r));
        true
    }
}

struct Problem {
    c: [usize; N],
    q: [usize; N],
    names: [usize; N],
    bits: [usize; M],
    groups: Vec<(usize, Vec<usize>)>,
    early: bool,
    hold: Vec<usize>,
}
#[derive(Copy, Clone)]
struct Mode {
    mult: usize,
    swap: bool,
    x: usize,
    y: usize,
    bit: usize,
    mask: usize,
}
impl Mode {
    fn second(self, i: usize) -> bool {
        self.mask & (1 << (8 - (i % W))) != 0
    }
    fn factor(self, i: usize) -> usize {
        if self.second(i) {
            self.mult
        } else {
            1
        }
    }
    fn known(self, name: usize) -> bool {
        self.swap && (name == self.x || name == self.y)
    }
    fn letter(self, i: usize, name: usize) -> usize {
        18 + ((name == self.y) ^ self.second(i)) as usize
    }
}

struct Stats {
    start: Instant,
    attempts: u64,
    models: u64,
    linear: u64,
    ok: u64,
    cut: bool,
    early: u64,
    dims: [u64; MAX + 1],
}
struct Trial<'a> {
    p: &'a Problem,
    mode: Mode,
    forms: [Form; N],
    distinct: Vec<(usize, usize, Form)>,
}
impl<'a> Trial<'a> {
    fn new(p: &'a Problem, mode: Mode) -> Self {
        let mut forms = [[0; MAX + 1]; N];
        for i in 0..N {
            let inv = (1..13).find(|k| k * mode.factor(i) % 13 == 1).unwrap() as i16;
            forms[i][MAX] = red(inv * p.c[i] as i16);
            forms[i][i % W] = red(-inv);
            forms[i][W + i % W] = red(-inv * ((i / W) as i16));
        }
        Self {
            p,
            mode,
            forms,
            distinct: Vec::new(),
        }
    }
    fn run(&mut self, stats: &mut Stats) {
        stats.models += 1;
        let m = self.mode;
        let mut sys = System { bases: vec![] };
        sys.insert(var(0));
        let mut branches = Vec::new();
        if m.swap {
            self.distinct.push((m.x, m.bit, var(18)));
            self.distinct.push((m.y, m.bit, var(19)));
        }
        for (name, group) in &self.p.groups {
            let first = group[0];
            let bit = self.p.q[first];
            if m.known(*name) {
                for &i in group {
                    if !sys.insert(diff(self.forms[i], &var(m.letter(i, *name)))) {
                        return;
                    }
                }
            } else if *name == M && m.swap && bit == m.bit && group.len() > 1 {
                // 同じ表側の暗号化は必ず同じ生順位。2表にまたがるときは3通り。
                let mut rep = [N, N];
                for &i in group {
                    let side = m.second(i) as usize;
                    if rep[side] == N {
                        rep[side] = i;
                    } else if !sys.insert(diff(self.forms[i], &self.forms[rep[side]])) {
                        return;
                    }
                }
                if !rep.contains(&N) {
                    branches.push(rep);
                }
            } else {
                for &i in group.iter().skip(1) {
                    if !sys.insert(diff(self.forms[i], &self.forms[first])) {
                        return;
                    }
                }
                if *name != M {
                    self.distinct.push((*name, bit, self.forms[first]));
                }
            }
        }
        if self.p.early {
            self.forecast(&sys, stats);
            return;
        }
        self.walk(&sys, &branches, stats);
    }
    fn injective(&self, sys: &System) -> bool {
        let mut prev = Vec::new();
        for &(_, b, f) in &self.distinct {
            let reduced = sys.reduce(f);
            if prev.contains(&(b, reduced)) {
                return false;
            }
            prev.push((b, reduced));
        }
        true
    }
    fn forecast(&self, sys: &System, stats: &mut Stats) {
        // 交換文字かもしれない反復の異表間等式は保留予測では使わない。
        if !self.injective(sys) {
            return;
        }
        stats.early += 1;
        let m = self.mode;
        let mut predictions = String::new();
        let mut has = false;
        for &i in &self.p.hold {
            let r = sys.reduce(self.forms[i]);
            let mut letter = M;
            for &(x, b, f) in &self.distinct {
                if self.p.bits[x] == 2 || b != self.p.q[i] {
                    continue;
                }
                let test = if m.known(x) { var(m.letter(i, x)) } else { f };
                if sys.reduce(test) == r {
                    letter = x;
                    has = true;
                }
            }
            predictions.push(if letter == M {
                '.'
            } else {
                (b'A' + letter as u8) as char
            });
        }
        if has {
            println!(
                "F {} {} {} {} {} {}",
                m.mask, m.mult, m.x, m.y, m.bit, predictions
            );
        }
    }
    fn walk(&self, sys: &System, pending: &[[usize; 2]], stats: &mut Stats) {
        if stats.cut || !self.injective(sys) {
            return;
        }
        if pending.is_empty() {
            self.enumerate(sys, stats);
            return;
        }
        let [u, v] = pending[0];
        let mut same = sys.clone();
        if same.insert(diff(self.forms[u], &self.forms[v])) {
            self.walk(&same, &pending[1..], stats);
        }
        for side in 0..2 {
            let mut opposite = sys.clone();
            if opposite.insert(diff(self.forms[u], &var(18 + side)))
                && opposite.insert(diff(self.forms[v], &var(19 - side)))
            {
                self.walk(&opposite, &pending[1..], stats);
            }
        }
    }
    fn enumerate(&self, sys: &System, stats: &mut Stats) {
        let n = if self.mode.swap { 20 } else { 18 };
        let free: Vec<usize> = (0..n)
            .filter(|j| !sys.bases.iter().any(|(k, _)| j == k))
            .collect();
        stats.linear += 1;
        stats.dims[free.len()] += 1;
        let mut vals = [0i16; MAX];
        for mut z in 0..13u64.saturating_pow(free.len() as u32) {
            if stats.attempts >= 300_000_000
                || (stats.attempts % 32768 == 0 && stats.start.elapsed() > Duration::from_secs(180))
            {
                stats.cut = true;
                return;
            }
            stats.attempts += 1;
            for &j in &free {
                vals[j] = (z % 13) as i16;
                z /= 13;
            }
            for (j, b) in &sys.bases {
                let mut v = b[MAX];
                for &k in &free {
                    v += vals[k] * b[k];
                }
                vals[*j] = red(-v);
            }
            if self.accept(&vals) {
                stats.ok += 1;
                let m = self.mode;
                let s: String = vals[..n]
                    .iter()
                    .map(|&x| (b'A' + x as u8) as char)
                    .collect();
                println!("K {} {} {} {} {} {}", m.mask, m.mult, m.x, m.y, m.bit, s);
            }
        }
    }
    fn accept(&self, v: &[i16; MAX]) -> bool {
        let m = self.mode;
        let a = lift(v[18], m.bit);
        let b = lift(v[19], m.bit);
        let mut name = [M; M];
        let mut rank = [M; M];
        if m.swap {
            if a == b {
                return false;
            }
            name[a] = m.x;
            name[b] = m.y;
            rank[m.x] = a;
            rank[m.y] = b;
        }
        let mut token = [M; N];
        let mut enc = [M * M; M * M];
        for i in 0..N {
            let f = &self.forms[i];
            let j = i % W;
            let mut r = lift(f[MAX] + v[j] * f[j] + v[W + j] * f[W + j], self.p.q[i]);
            if m.swap && m.second(i) {
                r = if r == a {
                    b
                } else if r == b {
                    a
                } else {
                    r
                };
            }
            let x = self.p.names[i];
            if x < M {
                if (name[r] != M && name[r] != x) || (rank[x] != M && rank[x] != r) {
                    return false;
                }
                name[r] = x;
                rank[x] = r;
            }
            token[i] = r;
            if i % 2 == 1 {
                let pos = token[i - 1] * M + r;
                let pair = self.p.c[i - 1] * M + self.p.c[i];
                if enc[pos] != M * M && enc[pos] != pair {
                    return false;
                }
                enc[pos] = pair;
            }
        }
        self.p
            .groups
            .iter()
            .all(|(_, g)| g.iter().all(|&i| token[i] == token[g[0]]))
    }
}

fn main() {
    let mut input = String::new();
    io::stdin().read_to_string(&mut input).unwrap();
    let mut data = input
        .split_whitespace()
        .map(|s| s.parse::<usize>().unwrap());
    let mut read = || data.next().unwrap();
    let swap = read() != 0;
    let early = read() != 0;
    let hold = (0..read()).map(|_| read()).collect();
    let mut c = [0; N];
    let mut q = [0; N];
    let mut names = [M; N];
    let mut bits = [2; M];
    let mut ids: [usize; N] = std::array::from_fn(|i| i);
    let mut valid = true;
    let mut join = |i: usize, j: usize| {
        let (a, b) = (ids[i], ids[j]);
        for k in &mut ids {
            if *k == a {
                *k = b;
            }
        }
    };
    for i in 0..N {
        c[i] = read();
        q[i] = (i + 1 + c[i]) % 2;
        names[i] = read();
        let x = names[i];
        if x < M {
            if bits[x] != 2 && bits[x] != q[i] {
                valid = false;
            }
            bits[x] = q[i];
            if let Some(j) = names[..i].iter().position(|y| *y == x) {
                join(i, j);
            }
        }
        if i % 2 == 1 {
            for j in (1..i).step_by(2) {
                if c[j] == c[i] && c[j - 1] == c[i - 1] {
                    join(i, j);
                    join(i - 1, j - 1);
                }
            }
        }
    }
    let mut groups = Vec::new();
    for r in 0..N {
        let group: Vec<_> = (0..N).filter(|&i| ids[i] == r).collect();
        if group.is_empty() {
            continue;
        }
        let x = group.iter().map(|&i| names[i]).min().unwrap();
        if group
            .iter()
            .any(|&i| q[i] != q[r] || (names[i] != M && names[i] != x))
        {
            valid = false;
        }
        groups.push((x, group));
    }
    let p = Problem {
        c,
        q,
        names,
        bits,
        groups,
        early,
        hold,
    };
    let base = Mode {
        mult: 1,
        swap,
        x: M,
        y: M,
        bit: 0,
        mask: 0,
    };
    let mut modes = Vec::new();
    if swap {
        let spare: Vec<_> = (0..M).filter(|&x| bits[x] == 2).collect();
        for x in 0..M {
            if bits[x] == 2 {
                continue;
            }
            for y in x + 1..M {
                if bits[x] == bits[y] {
                    modes.push(Mode {
                        x,
                        y,
                        bit: bits[x],
                        ..base
                    });
                }
            }
            modes.push(Mode {
                x,
                y: spare[0],
                bit: bits[x],
                ..base
            });
        }
        for bit in 0..2 {
            modes.push(Mode {
                x: spare[0],
                y: spare[1],
                bit,
                ..base
            });
        }
    } else {
        for mult in (1..M).step_by(2) {
            if mult != 13 {
                modes.push(Mode { mult, ..base });
            }
        }
    }
    let mut stats = Stats {
        start: Instant::now(),
        attempts: 0,
        models: 0,
        linear: 0,
        ok: 0,
        cut: false,
        early: 0,
        dims: [0; MAX + 1],
    };
    if valid {
        for m in modes {
            for mask in 0..256 {
                if (swap || m.mult != 1) == (mask == 0) {
                    continue;
                }
                Trial::new(&p, Mode { mask, ..m }).run(&mut stats);
                if stats.cut {
                    break;
                }
            }
            if stats.cut {
                break;
            }
        }
    }
    println!(
        "S {} {} {} {} {} {} {}",
        stats.models,
        stats.early,
        stats.linear,
        stats.attempts,
        stats.ok,
        stats.cut as u8,
        valid as u8
    );
    println!(
        "D {}",
        stats
            .dims
            .iter()
            .map(u64::to_string)
            .collect::<Vec<_>>()
            .join(" ")
    );
}
