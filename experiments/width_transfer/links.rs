//! H239 位相の必要な結合からのみ直接の予測を作り、後で保留語と比較する。
use std::io::{self, Read, Write};
const N: usize = 97;
const A: usize = 26;
type Cells = [usize; N];

struct Sample {
    c: Cells,
    front: Vec<(usize, usize)>,
    common: Vec<(usize, usize)>,
    repeated: [Vec<(usize, usize)>; 2],
}

fn locate(p: &mut Cells, mut a: usize) -> usize {
    while a != p[a] {
        p[a] = p[p[a]];
        a = p[a];
    }
    a
}
fn join(p: &mut Cells, a: usize, b: usize) {
    let x = locate(p, a);
    let y = locate(p, b);
    p[x] = y;
}

impl Sample {
    fn new(code: &str, front: &[(usize, usize)]) -> Self {
        assert_eq!(code.len(), N);
        let c = std::array::from_fn(|i| (code.as_bytes()[i] - b'A') as usize);
        let mut repeated: [Vec<_>; 2] = [Vec::new(), Vec::new()];
        for (off, links) in repeated.iter_mut().enumerate() {
            let mut seen = [N; A * A];
            for i in (off..N - 1).step_by(2) {
                let entry = &mut seen[A * c[i] + c[i + 1]];
                if *entry == N {
                    *entry = i;
                } else {
                    links.extend([(*entry, i), (*entry + 1, i + 1)]);
                }
            }
        }
        let mut common = Vec::new();
        for &(i, x) in front {
            for &(j, y) in front {
                if i < j && x == y && c[i] == c[j] {
                    common.push((i, j));
                }
            }
        }
        Self {
            c,
            front: front.to_vec(),
            common,
            repeated,
        }
    }

    fn labels(&self, period: usize, mode: u8) -> Option<Cells> {
        let mut root: Cells = std::array::from_fn(|i| i);
        for &(i, j) in &self.common {
            join(&mut root, i % period, j % period);
        }
        for off in 0..2 {
            if mode & (1 << off) > 0 {
                for &(i, j) in &self.repeated[off] {
                    join(&mut root, i % period, j % period);
                }
            }
        }
        let mut row = [0; N];
        for i in 0..period {
            row[i] = locate(&mut root, i);
        }
        for i in period..N {
            row[i] = row[i - period];
        }
        let mut known = [[A as u8; A]; N];
        let mut targets = [[A as u8; A]; N];
        let mut parity = [2usize; A];
        for &(i, x) in &self.front {
            let y = self.c[i];
            let r = row[i];
            let entry = known[r][y] as usize;
            let prev = targets[r][x] as usize;
            let bit = (i + 1 + y) & 1;
            if (entry != A && x != entry)
                || (prev != A && y != prev)
                || (parity[x] != 2 && bit != parity[x])
            {
                return None;
            }
            known[r][y] = x as u8;
            targets[r][x] = y as u8;
            parity[x] = bit;
        }
        // 同じ刻字が同じ行に戻るとき、位置の偶奇が異なってはならない。
        let mut seen = [[0u32; 2]; N];
        let mut answer = [0; N];
        for i in 0..N {
            let r = row[i];
            let y = self.c[i];
            let bit = (i + 1 + y) & 1;
            let z = 1 << y;
            if seen[r][bit ^ 1] & z != 0 {
                return None;
            }
            seen[r][bit] |= z;
            if seen[r][bit].count_ones() > 13 {
                return None;
            }
            let x = known[r][y] as usize;
            answer[i] = if x == A { A + A * r + y } else { x };
        }
        for off in 0..2 {
            if mode & (1 << off) == 0 {
                continue;
            }
            let mut slots = [N; 128];
            for i in (off..N - 1).step_by(2) {
                let a = answer[i];
                let b = answer[i + 1];
                // 未知ラベルは刻字を含むので、両方未知なら衝突はない。
                if a >= A && b >= A {
                    continue;
                }
                let mut h = (a * 41 + b * 61) & 127;
                while slots[h] != N {
                    let j = slots[h];
                    if answer[j] == a && answer[j + 1] == b {
                        if self.c[i] != self.c[j] || self.c[i + 1] != self.c[j + 1] {
                            return None;
                        }
                        break;
                    }
                    h = (h + 1) & 127;
                }
                slots[h] = i;
            }
        }
        Some(answer)
    }

    fn score(&self, period: usize, held: &[(usize, usize)]) -> [u8; 2] {
        let Some(all) = self.labels(period, 3) else {
            return [255, 0];
        };
        let (mut correct, mut wrong) = (0u8, 0u8);
        for &(j, x) in held {
            if all[j] == x {
                correct += 1;
            } else if all[j] < A {
                wrong += 1;
            }
        }
        let mut extra = 0;
        if correct > 0 {
            let a = self.labels(period, 1).unwrap();
            let b = self.labels(period, 2).unwrap();
            for &(j, x) in held {
                if all[j] == x && a[j] != x && b[j] != x {
                    extra += 1;
                }
            }
        }
        [correct + 16 * wrong, extra]
    }
}
fn known(text: &str) -> Vec<(usize, usize)> {
    text.bytes()
        .enumerate()
        .filter(|&(_, x)| x != b'-')
        .map(|(i, x)| (i, (x - b'A') as usize))
        .collect()
}
fn main() {
    let mut data = String::new();
    io::stdin().read_to_string(&mut data).unwrap();
    let mut iter = data.split_whitespace();
    let front = known(iter.next().unwrap());
    let held = known(iter.next().unwrap());
    let mut out = io::BufWriter::new(io::stdout().lock());
    for code in iter {
        let sample = Sample::new(code, &front);
        for period in 1..N {
            out.write_all(&sample.score(period, &held)).unwrap();
        }
    }
}
