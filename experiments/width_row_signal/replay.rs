//! H233 検算。各マスの出現度数を4区間別に集計し、階乗から倍率を直接計算する。
use std::io::{self, Read, Write};

const N: usize = 97;
type Row = [f64; 10];
type Column = [[usize; 4]; 26];

fn assignments(c: &[u8], groups: &[u8], letters: &[u8], w: usize, j: usize) -> [[bool; 3]; 26] {
    // 同列2位置の刻字の差で送りを判定。公開位置を右端まで開いたときと前半までで別々に数える。
    let mut out = [[false; 3]; 26];
    let pins: Vec<_> = (j..N).step_by(w).filter(|&i| groups[i] >= 2).collect();
    for (s, valid) in out.iter_mut().enumerate() {
        if (s + w) % 2 != 0 {
            continue;
        }
        *valid = [s <= 3 || s >= 23, true, true];
        for &i in &pins {
            for &k in &pins {
                if i >= k {
                    continue;
                }
                let dy = (26 + c[k] as usize - c[i] as usize) % 26;
                let same = (s * ((k - i) / w)) % 26 == dy;
                if same != (letters[i] == letters[k]) {
                    valid[2] = false;
                    if groups[k] == 2 && groups[i] == 2 {
                        valid[1] = false;
                    }
                }
            }
        }
    }
    out
}

fn constants(
    c: &[u8],
    groups: &[u8],
    w: usize,
    j: usize,
    steps: &[[bool; 3]; 26],
    fact: &[f64],
) -> Row {
    // 13^n × 12! / (12+n)! を偶奇別に使う。
    let norm = |subset: usize| {
        let mut sizes = [0usize; 2];
        for i in (j..N).step_by(w) {
            if subset & (1 << groups[i]) != 0 {
                sizes[(c[i] as usize + i) % 2] += 1;
            }
        }
        sizes
            .into_iter()
            .map(|n| 13.0_f64.powi(n as i32) * fact[12] / fact[n + 12])
            .product::<f64>()
    };
    let single = norm(1);
    let with_pins = norm(13);
    let all = norm(15);
    let number = |k: usize| steps.iter().filter(|x| x[k]).count() as f64;
    let base = number(0);
    let left = number(1);
    let both = number(2);
    let mut result = [
        single / 13.,
        single / base,
        norm(3) / 13.,
        with_pins / 13.,
        all / 13.,
        0.,
        0.,
        0.,
        0.,
        0.,
    ];
    if left > 0. {
        result[5] = norm(5) / norm(4) / left;
        result[8] = 13. / left;
    }
    if both > 0. {
        result[6] = with_pins / norm(12) / both;
        result[7] = all / norm(12) / both;
        result[9] = left / both;
    }
    result
}

fn collect(summary: &mut Row, counts: &Column, valid: &[bool; 3], fact: &[f64]) {
    let (mut core, mut unknown, mut reserved, mut full) = (1., 1., 1., 1.);
    let (mut training, mut proper, mut late) = (1., 1., 1.);
    for &[u, t, f, h] in counts {
        if u + t + f + h < 2 {
            continue;
        }
        core *= fact[u];
        unknown *= fact[u + t];
        reserved *= fact[u + f + h];
        full *= fact[u + t + f + h];
        // 公開を指定した条件では、元から観測している分の階乗をマスごとに除く。
        training *= fact[u + f] / fact[f];
        proper *= fact[u + f + h] / fact[f + h];
        late *= fact[u + t + f + h] / fact[f + h];
    }
    summary[0] += core;
    if valid[0] {
        summary[1] += core;
    }
    summary[2] += unknown;
    summary[3] += reserved;
    summary[4] += full;
    if valid[1] {
        summary[5] += training;
        summary[8] += core;
    }
    if valid[2] {
        summary[6] += proper;
        summary[7] += late;
        summary[9] += core;
    }
}

fn main() {
    let mut data = vec![];
    io::stdin().read_to_end(&mut data).unwrap();
    let t = u32::from_le_bytes(data[..4].try_into().unwrap()) as usize;
    let letters = &data[4..4 + N];
    let groups = &data[4 + N..4 + 2 * N];
    let mut fac = [1.; N + 13];
    for i in 1..fac.len() {
        fac[i] = i as f64 * fac[i - 1];
    }
    let mut file = io::BufWriter::new(io::stdout().lock());
    for stream in data[4 + 2 * N..].chunks_exact(t * N) {
        // 幅、試料の順で出力。本計算とは異なる配列順で照合する。
        for w in 1..=16 {
            let choices: Vec<_> = (0..w)
                .map(|j| assignments(stream, groups, letters, w, j))
                .collect();
            let scale: Vec<_> = (0..w)
                .map(|j| constants(stream, groups, w, j, &choices[j], &fac))
                .collect();
            let locs: Vec<_> = (0..N).map(|i| (i % w, i / w, groups[i] as usize)).collect();
            for cipher in stream.chunks_exact(N) {
                let mut acc = [[0.; 10]; 16];
                for backwards in (0..26).filter(|x| (x + w) % 2 == 0) {
                    let mut cube = [[[0usize; 4]; 26]; 16];
                    for (&symbol, &(j, line, part)) in cipher.iter().zip(&locs) {
                        cube[j][(symbol as usize + line * backwards) % 26][part] += 1;
                    }
                    for j in 0..w {
                        collect(
                            &mut acc[j],
                            &cube[j],
                            &choices[j][(26 - backwards) % 26],
                            &fac,
                        );
                    }
                }
                let mut value = [1.; 10];
                for j in 0..w {
                    if acc[j][8] != 0. {
                        acc[j][9] /= acc[j][8];
                    }
                    acc[j][8] /= acc[j][0];
                    for (v, (raw, coeff)) in value.iter_mut().zip(acc[j].iter().zip(&scale[j])) {
                        *v *= raw * coeff;
                    }
                }
                for p in value {
                    assert!(p.is_finite() && p >= 0.);
                    file.write_all(&p.to_le_bytes()).unwrap();
                }
            }
        }
    }
}
