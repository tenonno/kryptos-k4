// 語の長さ12までは偶奇列の前に1を置けば一つの整数で表せる。
use std::{env, fs};
const SIZE: usize = 1 << 13;
const L: usize = 12;
type Letters = [f64; 8];

fn evaluate(
    bits: &[usize],
    at: usize,
    mass: &[f64],
    symbols: &[Letters],
    which: usize,
) -> [f64; 3] {
    let n = bits.len();
    let mut suffix = [0.; 32];
    suffix[n] = 1.;
    for i in (0..n).rev() {
        let mut k = 1;
        for j in i..(i + L).min(n) {
            k = k * 2 + bits[j];
            suffix[i] += mass[k] * suffix[j + 1];
        }
    }
    let mut prefix = [0.; 5];
    prefix[0] = 1.;
    let mut z = [suffix[0], 0., 0.];
    if at == 0 {
        return z;
    }
    // at は区間の中の1始まりの位置。対象を含む語の左右で確率を掛ける。
    for i in 0..at {
        let mut k = 1;
        let index = which + at - 1 - i;
        for j in i..(i + L).min(n) {
            k = k * 2 + bits[j];
            if j + 1 < at {
                prefix[j + 1] += prefix[i] * mass[k];
            } else {
                let q = prefix[i] * suffix[j + 1];
                z[1] += q * symbols[k][index];
                if which == 0 {
                    z[2] += q * symbols[k][index + 2];
                }
            }
        }
    }
    z
}

fn main() {
    let s = fs::read_to_string(env::args().nth(1).unwrap()).unwrap();
    let mut args = s.split_ascii_whitespace();
    let nw: usize = args.next().unwrap().parse().unwrap();
    let np: usize = args.next().unwrap().parse().unwrap();
    let nq: usize = args.next().unwrap().parse().unwrap();
    let words: Vec<_> = (0..nw)
        .map(|_| {
            let word = args.next().unwrap().as_bytes();
            let weight: f64 = args.next().unwrap().parse().unwrap();
            (word, weight)
        })
        .collect();
    let splits: Vec<Vec<usize>> = (0..np)
        .map(|_| {
            args.next()
                .unwrap()
                .bytes()
                .map(|x| (x - b'0') as usize)
                .collect()
        })
        .collect();
    let queries: Vec<Vec<usize>> = (0..nq)
        .map(|_| {
            args.next()
                .unwrap()
                .bytes()
                .map(|x| (x - b'0') as usize)
                .collect()
        })
        .collect();
    let mut totals = vec![[0.; 5]; nq + 1];
    let mut mass = vec![0.; SIZE];
    let mut symbols = vec![[0.; 8]; SIZE];
    for part in &splits {
        for pass in 0..2 {
            mass.fill(0.);
            symbols.fill([0.; 8]);
            for &(word, q) in &words {
                let mut k = 1;
                for &x in word {
                    k = k * 2
                        + if pass == 0 {
                            part[(x - b'A') as usize]
                        } else {
                            0
                        };
                }
                mass[k] += q;
                for (i, &x) in word.iter().take(4).enumerate() {
                    match x {
                        b'I' if i < 2 => symbols[k][i] += q,
                        b'O' if i < 2 => symbols[k][i + 2] += q,
                        b'N' => symbols[k][i + 4] += q,
                        _ => {}
                    }
                }
            }
            if pass == 1 {
                // 周辺の偶奇を隠した場合、長さと対象文字・対象の偶奇だけでよい。
                let mut observed = vec![[0.; 2]; SIZE];
                for &(word, q) in &words {
                    let k = 1 << word.len();
                    for (i, &x) in word.iter().take(4).enumerate() {
                        observed[k + i][part[(x - b'A') as usize]] += q;
                    }
                }
                let zeros = [0; 29];
                let p = evaluate(&zeros[0..21], 0, &mass, &symbols, 0);
                let mut q = evaluate(&zeros, 2, &mass, &symbols, 0);
                let mut r = evaluate(&zeros[0..23], 4, &mass, &symbols, 4);
                let mut blind = vec![[0.; 8]; SIZE];
                for length in 1..=L {
                    let k = 1 << length;
                    for j in 0..4.min(length) {
                        if j < 2 {
                            blind[k][j] = observed[k + j][1];
                        }
                        blind[k][j + 4] = observed[k + j][0];
                    }
                }
                q[0] = evaluate(&zeros, 2, &mass, &blind, 0)[1];
                r[0] = evaluate(&zeros[0..23], 4, &mass, &blind, 4)[1];
                add(&mut totals[nq], p, q, r);
            } else {
                for (a, bits) in totals.iter_mut().zip(&queries) {
                    let p = evaluate(&bits[..21], 0, &mass, &symbols, 0);
                    let q = evaluate(&bits[21..50], 2, &mass, &symbols, 0);
                    let r = evaluate(&bits[50..], 4, &mass, &symbols, 4);
                    add(a, p, q, r);
                }
            }
        }
    }
    for x in totals {
        println!(
            "{:.16e} {:.16e} {:.16e} {:.16e} {:.16e}",
            x[0] / np as f64,
            x[1] / x[0],
            x[2] / x[0],
            x[3] / x[0],
            x[4] / x[0]
        );
    }
}
fn add(row: &mut [f64; 5], p: [f64; 3], q: [f64; 3], r: [f64; 3]) {
    row[0] += p[0] * q[0] * r[0];
    row[1] += p[0] * q[1] * r[0];
    row[2] += p[0] * q[2] * r[0];
    row[3] += p[0] * q[0] * r[1];
    row[4] += p[0] * q[1] * r[1];
}
