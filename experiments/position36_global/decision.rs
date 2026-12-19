// 未割当の出現ごとに英字を自由に選べる上界から、同じ番号を順に固定する。
use std::fs::read;
use std::path::Path;

const N: usize = 97;
const M: usize = 26;
const K: usize = 13;
const G: usize = M + 1;
const FREE: usize = M;
const S: usize = 73;
const SCALE: [usize; 4] = [1, G, G*G, G*G*G];
const NEG: i32 = -1_800_000_000;

// 直前3字を状態とする最大値計算。未割当の番号は出現するたび別々に選んでもよいが、
// 連続した窓の中で同じ物理的な位置にある英字は常に共有する。
struct PathBound {
    start: Vec<usize>,
    data: Vec<i32>,
}

impl PathBound {
    fn build(weights: &[i32], unknown: &[usize]) -> Self {
        let mut start = vec![usize::MAX; weights.len()];
        let mut data = Vec::new();
        let mut dims: Vec<Vec<usize>> = (0..M).map(|v| vec![v]).collect();
        dims.push(unknown.to_vec());
        fn collect(base: usize, index: usize, n: u32, dims: &[Vec<usize>],
                   dest: &mut Vec<i32>, weights: &[i32]) {
            if n == 0 {dest.push(weights[base]);return;}
            let radix = G.pow(n-1);
            for &x in &dims[index/radix] {
                collect(base*G+x,index%radix,n-1,dims,dest,weights);
            }
        }
        let mut offset = 0;
        for n in 1..=4 {
            for index in 0..G.pow(n) {
                start[offset+index] = data.len();
                collect(0,index,n,&dims,&mut data,&weights[offset..]);
            }
            offset += G.pow(n);
        }
        Self {start,data}
    }

    fn bound(&self, model: &Model, indices: &[usize; S]) -> i32 {
        let k = model.unknown.len();
        let mut x = [0i32; K*K*K];
        let mut y = [0i32; K*K*K];
        let (mut prev,mut next) = (&mut x,&mut y);
        let mut sizes = [1usize; 3];
        let mut total = 0i32;
        for i in 0..S {
            let index = indices[i];
            let a = sizes[0];
            let bc = sizes[1]*sizes[2];
            let d = if (index-model.offsets[i])%G == FREE {k} else {1};
            let p = self.start[index];
            let w = &self.data[p..p+a*bc*d];
            if a == 1 {
                if d == 1 {
                    for (j,v) in next[..bc].iter_mut().enumerate() {*v=prev[j]+w[j];}
                } else {
                    for (j,row) in next[..bc*d].chunks_exact_mut(d).enumerate() {
                        let init = prev[j];
                        for (v,&c) in row.iter_mut().zip(&w[j*d..]) {*v=init+c;}
                    }
                }
            } else if d == 1 {
                let out = &mut next[..bc];
                out.fill(NEG);
                for (xs,ws) in prev[..a*bc].chunks_exact(bc).zip(w.chunks_exact(bc)) {
                    for ((v,&x),&y) in out.iter_mut().zip(xs).zip(ws) {*v=(*v).max(x+y);}
                }
            } else if d == K {
                for j in 0..bc {
                    let mut best = [NEG;K];
                    for h in 0..K {
                        let id = h*bc+j;
                        let x = prev[id];
                        let row = &w[id*K..(id+1)*K];
                        for r in 0..K {best[r]=best[r].max(x+row[r]);}
                    }
                    next[j*K..(j+1)*K].copy_from_slice(&best);
                }
            } else {
                for j in 0..bc*d {
                    next[j]=(0..a).map(|h| prev[h*bc+j/d]+w[h*bc*d+j]).max().unwrap();
                }
            }
            if i+1 == S || model.orders[i+1] == 1 {
                total += *next[..bc*d].iter().max().unwrap();
                sizes = [1;3];
                prev[0] = 0;
            } else {
                sizes = [sizes[1],sizes[2],d];
                std::mem::swap(&mut prev,&mut next);
            }
        }
        total
    }
}

struct Model {
    // 1,2,3,4文字の表を一つの配列に連結。添字26は未割当の最大値。
    values: Vec<i32>,
    offsets: [usize; S],
    positions: [usize; S],
    orders: [usize; S],
    unknown: Vec<usize>,
    target: i32,
}

struct Search<'a> {
    model: &'a Model,
    paths: &'a PathBound,
    indices: [usize; S],
    groups: [Vec<(usize,usize)>; K],
    order: [usize; K],
    solution: [usize; K],
    nodes: usize,
}

impl Search<'_> {
    // 最後に割り当てられた番号も含め、同一の変数を含む全窓を更新する。
    // 現在の値は残りを各出現ごとに自由に選んだ上限なので、各差は非正。
    fn search(&mut self, level: usize, available: usize, bound: i32) -> bool {
        self.nodes += 1;
        let m = self.model;
        if level > 0 && self.paths.bound(m, &self.indices) < m.target {return false;}
        if level == m.unknown.len() || self.groups[self.order[level]].is_empty() {
            let mut bits = available;
            for j in level..m.unknown.len() {
                self.solution[self.order[j]] = bits.trailing_zeros() as usize;
                bits &= bits-1;
            }
            return true;
        }
        let slot = self.order[level];
        let mut bits = available;
        while bits != 0 {
            let a = bits.trailing_zeros() as usize;
            bits &= bits-1;
            let sub = FREE-m.unknown[a];
            let mut new_bound = bound;
            for &(i, scale) in &self.groups[slot] {
                let j = self.indices[i];
                new_bound += m.values[j-scale*sub]-m.values[j];
                if new_bound < m.target {break;}
            }
            if new_bound < m.target {continue;}
            self.solution[slot] = a;
            for &(i, scale) in &self.groups[slot] {self.indices[i] -= scale*sub;}
            if self.search(level+1, available ^ (1<<a), new_bound) {return true;}
            for &(i, scale) in &self.groups[slot] {self.indices[i] += scale*sub;}
        }
        false
    }

    fn decide(&mut self, raw: &[usize; N], bound: i32) -> bool {
        for g in &mut self.groups {g.clear();}
        let m = self.model;
        for i in 0..S {
            for h in 0..m.orders[i] {
                let symbol = raw[m.positions[i]-h];
                if symbol < M {continue;}
                let group = &mut self.groups[symbol-M];
                if !group.is_empty() && group.last().unwrap().0 == i {
                    group.last_mut().unwrap().1 += SCALE[h];
                } else {
                    group.push((i, SCALE[h]));
                }
            }
        }
        let k = m.unknown.len();
        self.order = std::array::from_fn(|i| i);
        self.order[..k].sort_unstable_by_key(|&v| std::cmp::Reverse(self.groups[v].len()));
        self.search(0,(1<<k)-1,bound)
    }
}

fn main() {
    let root = std::env::args_os().nth(1).unwrap();
    let dir = Path::new(&root);
    let read_bytes = |name| read(dir.join(name)).unwrap();
    let target = std::env::args().nth(2).unwrap().parse::<i32>().unwrap();
    let values: Vec<i32> = read_bytes("upper.bin").chunks_exact(4)
        .map(|r| i32::from_le_bytes(r.try_into().unwrap())).collect();
    assert_eq!(values.len(), G+G*G+G*G*G+G*G*G*G);
    assert!(values.iter().all(|v| v.abs() < 20000000));
    let positions: [usize; S] = read_bytes("hidden.bin").into_iter()
        .map(|i| i as usize).collect::<Vec<_>>().try_into().unwrap();
    let mut orders = [1usize; S];
    for j in 1..S {
        if positions[j] == positions[j-1]+1 {orders[j] = (orders[j-1]+1).min(4);}
    }
    let offsets = orders.map(|n| [0, G, G+G*G, G+G*G+G*G*G][n-1]);
    let unknown: Vec<usize> = read_bytes("choices.bin").iter().map(|&x| x as usize).collect();
    assert!(unknown.len() <= K);
    let m = Model {values, offsets, positions, orders, unknown, target};
    let paths = PathBound::build(&m.values,&m.unknown);
    let mut engine = Search {model: &m, paths: &paths, indices: [0; S], groups: std::array::from_fn(|_| Vec::new()),
                            order: [0; K], solution: [0; K], nodes: 0};
    let keys = read_bytes("keys.bin");
    let tests = read_bytes("cipher.bin");
    assert_eq!(keys.len() % (M+N),0);
    assert_eq!(tests.len() % N,0);
    for ct in tests.chunks_exact(N) {
        let mut raw = [0usize; N];
        let (mut tested, mut passed, mut max_bound, mut via_paths) = (0,0,i32::MIN,0);
        let mut hit = false;
        engine.nodes = 0;
        for key in keys.chunks_exact(M+N) {
            tested += 1;
            let mut sum = 0;
            let mut code = 0;
            for j in 0..S {
                let i = m.positions[j];
                let x = key[(M+ct[i] as usize-key[M+i] as usize)%M] as usize;
                raw[i] = x;
                if m.orders[j] == 1 {code = 0;}
                code = (code % (G*G*G))*G + x.min(FREE);
                let index = m.offsets[j]+code;
                engine.indices[j] = index;
                sum += m.values[index];
            }
            max_bound = max_bound.max(sum);
            if sum < target {continue;}
            passed += 1;
            if paths.bound(&m,&engine.indices) < target {continue;}
            via_paths += 1;
            if engine.decide(&raw,sum) {
                hit = true;
                break;
            }
        }
        print!("{} {} {} {} {} {}",tested,passed,max_bound,engine.nodes,via_paths,hit as u8);
        if hit {
            for &x in &engine.solution[..m.unknown.len()] {print!(" {}", x);}
        }
        println!();
    }
}
