// 伏せた位置については暗号文の番号も入力しない。
use std::io::{self, Read};

const M: usize = 26;
const LENGTH: usize = 24_000;

struct Random(u64);
impl Random {
    fn next(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }
    fn pick(&mut self, limit: usize) -> usize { (self.next() % limit as u64) as usize }
}

#[derive(Clone, Copy)]
struct State {
    rank: [usize; M],
    shift: [usize; 48],
    tag: [usize; M],
}

struct Input {
    known: Vec<(usize,usize,usize)>,  // 位相、平文字、暗文字
    hidden: Vec<(usize,usize,usize)>, // 位相、暗文字、必要な偶奇
    tags: Vec<(usize,usize)>,
    unknown: Vec<usize>,
    odd: usize,
}

impl Input {
    fn cost(&self, s: &mut State) -> i32 {
        for &(phase,x,y) in &self.known {
            s.shift[phase] = (M+s.rank[y]-s.rank[x]) % M;
        }
        // q=0 の総違反数から、1にしたときの増減を加える。
        let mut diff = [0i32; M];
        let mut cost = 0;
        for &(phase,y,b) in &self.hidden {
            let r = (M+s.rank[y]-s.shift[phase]) % M;
            diff[r] += 1-2*b as i32;
            cost += b as i32;
        }
        for &(x,q) in &self.tags {
            if q == 1 { cost += diff[s.rank[x]]; }
            s.tag[x] = q;
        }
        let mut order = [0usize; M];
        for (j,&x) in self.unknown.iter().enumerate() {
            let mut i = j;
            let v = diff[s.rank[x]];
            while i > 0 && diff[s.rank[order[i-1]]] > v {
                order[i] = order[i-1];
                i -= 1;
            }
            order[i] = x;
            s.tag[x] = 0;
        }
        for &x in &order[..self.odd] {
            s.tag[x] = 1;
            cost += diff[s.rank[x]];
        }
        cost
    }
}

fn emit(s: State, cost: i32, p: usize) {
    print!("{}", cost);
    for &x in s.rank.iter().chain(s.shift[..p].iter()).chain(s.tag.iter()) {
        print!(" {}", x);
    }
    println!();
}

fn main() {
    let mut text = String::new();
    io::stdin().read_to_string(&mut text).unwrap();
    let mut data = text.split_whitespace().map(|s| s.parse::<usize>().unwrap());
    let mut read = || data.next().unwrap();
    let mut rng = Random(read() as u64);
    let budget = read();
    let keep = read();
    let p = read();
    let lower = read() as i32;
    let mut start = State { rank: [0; M], shift: [0; 48], tag: [0; M] };
    for x in &mut start.rank { *x = read(); }
    let mut known = Vec::new();
    let mut hidden = Vec::new();
    let mut used = vec![0;p];
    let mut labels = [2; M];
    for _ in 0..read() {
        let (i,x,y) = (read(), read(), read());
        let b = (i+y)%2;
        let phase = (i-1)%p;
        if x == M {
            hidden.push((phase,y,b));
        } else {
            assert!(labels[x] == 2 || labels[x] == b);
            labels[x] = b;
            used[phase] += 1;
            known.push((phase,x,y));
        }
    }
    let free: Vec<usize> = (0..p).filter(|&j|used[j] == 0).collect();
    // 公開対応が同位相で二つ以上あれば、関係する文字の順位を保つ。
    let movable: Vec<usize> = (0..M).filter(|&z|
        !known.iter().any(|&(j,x,y)|used[j]>1 && (z==x || z==y))).collect();
    let tags: Vec<_> = (0..M).filter(|&j|labels[j]<2).map(|j|(j,labels[j])).collect();
    let unknown = (0..M).filter(|&j|labels[j]==2).collect();
    let odd = M/2-tags.iter().filter(|&&(_,v)|v==1).count();
    let input = Input { known, hidden, tags, unknown, odd };
    let swap = |s: &mut State, rng: &mut Random| {
        let a = rng.pick(movable.len());
        let b = (a+1+rng.pick(movable.len()-1))%movable.len();
        s.rank.swap(movable[a], movable[b]);
    };
    let mut best = (100, start);
    let mut hits = 0;
    let mut trials = 0;
    let mut starts = 0;
    let acceptance: Vec<_> = (0..LENGTH).map(|step| {
        let t = 1.4*(0.065_f64).powf(step as f64/LENGTH as f64);
        (-1./t).exp()
    }).collect();
    while hits < keep && trials < budget {
        let mut cur = start;
        starts += 1;
        for _ in 0..100 { swap(&mut cur,&mut rng); }
        for &j in &free { cur.shift[j] = rng.pick(M); }
        let mut v = input.cost(&mut cur);
        for &prob in &acceptance {
            if trials == budget { break; }
            trials += 1;
            let mut s = cur;
            if rng.pick(movable.len()+free.len()) < free.len() {
                let j = free[rng.pick(free.len())];
                s.shift[j] = (s.shift[j]+1+rng.pick(M-1))%M;
            } else {
                swap(&mut s,&mut rng);
            }
            let w = input.cost(&mut s);
            if w <= v || (rng.next() as f64) < prob.powi(w-v)*(u64::MAX as f64) {
                cur = s;
                v = w;
            }
            assert!(v >= lower);
            if v < best.0 { best = (v,cur); }
            if v == lower {
                emit(cur,v,p);
                hits += 1;
                break;
            }
        }
    }
    if hits == 0 { emit(best.1,best.0,p); }
    println!("{} {}",trials,starts);
}
