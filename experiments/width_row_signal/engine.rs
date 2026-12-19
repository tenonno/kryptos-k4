//! H233 1バイト1マス。段階0では公開・注目を全て欠測値として受け取る。
use std::io::{self, Read, Write};
const N: usize = 97;
const W: usize = 16;
const K: usize = 10;
type Positions = Vec<(usize, usize)>;
type Factors = [f64; K];

fn cell(ct: &[u8], (i, r): (usize, usize), d: usize) -> usize {
    (26 + ct[i] as usize - (r * d) % 26) % 26
}

// あるマスへの l 回目の訪問で l を掛けると、最終的に m! になる。
fn add(ct: &[u8], slots: &Positions, d: usize, visited: &mut [u8; 26]) -> f64 {
    let mut weight = 1.;
    for &slot in slots {
        let x = cell(ct, slot, d);
        visited[x] += 1;
        weight *= visited[x] as f64;
    }
    weight
}

struct Column {
    core: Positions,
    focus: Positions,
    left: Positions,
    right: Positions,
    choices: Vec<(usize, bool, bool, bool)>,
    terms: Factors,
}

impl Column {
    fn new(ct: &[u8], flags: &[u8], text: &[u8], width: usize, col: usize, opened: bool) -> Self {
        let slots = |flag| -> Positions {
            (col..N)
                .step_by(width)
                .filter(|&i| flags[i] == flag)
                .map(|i| (i, i / width))
                .collect()
        };
        let core = slots(0);
        let focus = slots(1);
        let left = slots(2);
        let right = slots(3);
        let mut choices = Vec::new();
        let mut active = [0usize; K];
        for d in ((width % 2)..26).step_by(2) {
            let mut forward = [255u8; 26];
            let mut inverse = [255u8; 26];
            let mut matches = |&(i, r): &(usize, usize)| {
                let x = text[i] as usize;
                let y = cell(ct, (i, r), d);
                let ok = (forward[x] == 255 || forward[x] == y as u8)
                    && (inverse[y] == 255 || inverse[y] == x as u8);
                forward[x] = y as u8;
                inverse[y] = x as u8;
                ok
            };
            let first = left.iter().all(&mut matches);
            let full = first && right.iter().all(matches);
            let small = d.min(26 - d) <= 3;
            choices.push((d, small, first, full));
            for (index, enabled) in [
                true, small, true, true, true, first, full, full, first, full,
            ]
            .into_iter()
            .enumerate()
            {
                active[index] += enabled as usize;
            }
        }
        let mut terms = active.map(|a| {
            if a > 0 {
                -(a as f64).ln()
            } else {
                f64::NEG_INFINITY
            }
        });
        // 群内一様の確率で割る。次数 k の事前観測は先に数えておく。
        let norm = |groups: &[&Positions], known: &[&Positions]| {
            let mut sizes = [13usize; 2];
            let mut labels = [0usize; 26];
            let mut factor = 0.;
            for &(i, _) in known.iter().flat_map(|p| p.iter()) {
                sizes[(ct[i] as usize + i + 1) % 2] += 1;
                let label = text[i] as usize;
                labels[label] += 1;
                factor -= (labels[label] as f64).ln();
            }
            for &(i, _) in groups.iter().flat_map(|p| p.iter()) {
                let g = (ct[i] as usize + i + 1) % 2;
                factor += (13. / sizes[g] as f64).ln();
                sizes[g] += 1;
            }
            factor
        };
        let u = norm(&[&core], &[]);
        terms[0] += u;
        terms[1] += u;
        if opened {
            terms[2] += norm(&[&core, &focus], &[]);
            terms[3] += norm(&[&core, &left, &right], &[]);
            terms[4] += norm(&[&core, &focus, &left, &right], &[]);
            terms[5] += norm(&[&core], &[&left]);
            terms[6] += norm(&[&core], &[&left, &right]);
            terms[7] += norm(&[&core, &focus], &[&left, &right]);
            terms[8] += (active[0] as f64).ln();
            if active[5] > 0 {
                terms[9] += (active[5] as f64).ln();
            }
        }
        Self {
            core,
            focus,
            left,
            right,
            choices,
            terms,
        }
    }

    fn evaluate(&self, ct: &[u8], output: &mut [f64], opened: bool) {
        let mut mix = [0.; K];
        for &(d, small, first, full) in &self.choices {
            let mut a = [0; 26];
            let u = add(ct, &self.core, d, &mut a);
            mix[0] += u;
            if small {
                mix[1] += u;
            }
            if !opened {
                continue;
            }
            let mut b = a;
            let uf = u * add(ct, &self.left, d, &mut a);
            let up = uf * add(ct, &self.right, d, &mut a);
            let ut = u * add(ct, &self.focus, d, &mut b);
            let all = ut * add(ct, &self.left, d, &mut b) * add(ct, &self.right, d, &mut b);
            mix[2] += ut;
            mix[3] += up;
            mix[4] += all;
            if first {
                mix[5] += uf;
                mix[8] += u;
            }
            if full {
                mix[6] += up;
                mix[7] += all;
                mix[9] += u;
            }
        }
        if opened {
            if mix[8] > 0. {
                mix[9] /= mix[8];
            }
            mix[8] /= mix[0];
        }
        for (k, acc) in output.iter_mut().enumerate() {
            *acc += self.terms[k] + mix[k].ln();
        }
    }
}

fn main() {
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes).unwrap();
    let opened = bytes[0] != 0;
    let views = if opened { K } else { 2 };
    let t = u32::from_le_bytes(bytes[1..5].try_into().unwrap()) as usize;
    let flags = &bytes[5..5 + N];
    let text = &bytes[5 + N..5 + 2 * N];
    if !opened {
        assert!(flags.iter().all(|&x| x == 0 || x == 255));
        assert!(text.iter().all(|&x| x == 255));
    }
    let data = &bytes[5 + 2 * N..];
    assert_eq!(data.len() % (N * t), 0);
    let mut output = io::BufWriter::new(io::stdout().lock());
    for rows in data.chunks_exact(N * t) {
        let reference = &rows[..N];
        for row in rows.chunks_exact(N) {
            for i in 0..N {
                if flags[i] == 255 {
                    assert_eq!(row[i], 255);
                } else {
                    assert!(row[i] < 26);
                    assert_eq!(row[i] % 2, reference[i] % 2);
                    if flags[i] >= 2 {
                        assert_eq!(row[i], reference[i]);
                    }
                }
            }
        }
        let mut scores = vec![0.; t * W * views];
        for w in 1..=W {
            for j in 0..w {
                let plan = Column::new(reference, flags, text, w, j, opened);
                for (ct, record) in rows.chunks_exact(N).zip(scores.chunks_exact_mut(W * views)) {
                    plan.evaluate(ct, &mut record[(w - 1) * views..w * views], opened);
                }
            }
        }
        for score in scores {
            assert!(!score.is_nan());
            output.write_all(&score.to_le_bytes()).unwrap();
        }
    }
}
