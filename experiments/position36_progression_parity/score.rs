// 公開された13種類と残りをまとめた記号の全鍵採点。確定位置は読まない。
use std::fs::{read, write};
use std::convert::TryInto;
use std::path::Path;

const N: usize = 97;
const M: usize = 26;
const G: usize = 14;

fn main() {
    let root = std::env::args_os().nth(1).unwrap();
    let dir = Path::new(&root);
    let keys = read(dir.join("keys.bin")).unwrap();
    let tests = read(dir.join("tests.bin")).unwrap();
    let pos = read(dir.join("positions.bin")).unwrap();
    let weights: Vec<f64> = read(dir.join("weights.bin")).unwrap().chunks_exact(8)
        .map(|x| f64::from_le_bytes(x.try_into().unwrap())).collect();
    let cut: usize = std::env::args().nth(2).unwrap().parse().unwrap();
    let size = tests.len()/N;
    let count = keys.len()/(N+M);
    assert_eq!(size*N,tests.len());
    assert_eq!(count*(N+M),keys.len());
    assert_eq!(weights.len(),(G+1)*G);
    let mut best = vec![(f64::NEG_INFINITY,0u32,0u32); size];
    let mut bytes = Vec::new();
    // 一つの行を区間の先頭用にし、前区間からの隣接は採点しない。
    let positions: Vec<usize> = pos.iter().map(|&i| i as usize).collect();
    let start: Vec<bool> = positions.iter().enumerate()
        .map(|(i,&j)| i == 0 || positions[i-1]+1 != j).collect();
    let compact: Vec<usize> = tests.chunks_exact(N)
        .flat_map(|row| positions.iter().enumerate().map(move |(k,&i)| k*M+row[i] as usize)).collect();
    let mut lut = vec![0usize; positions.len()*M];
    for (idx, key) in keys.chunks_exact(N+M).enumerate() {
        for (k,&i) in positions.iter().enumerate() {
            let shift = key[M+i] as usize;
            for y in 0..M {
                lut[k*M+y] = key[(M+y-shift)%M] as usize;
            }
        }
        for (record, trial) in best.iter_mut().zip(compact.chunks_exact(positions.len())) {
            let mut score = 0.;
            let mut prev = G;
            for (&address, &first) in trial.iter().zip(&start) {
                let x = lut[address];
                let row = if first {G} else {prev};
                score += weights[row*G+x];
                prev = x;
            }
            if score > record.0 {
                *record = (score, idx as u32, 1);
            } else if score == record.0 {
                record.2 += 1;
            }
        }
        if idx+1 == cut || idx+1 == count {
            for &(score, which, ties) in &best {
                bytes.extend_from_slice(&score.to_le_bytes());
                bytes.extend_from_slice(&which.to_le_bytes());
                bytes.extend_from_slice(&ties.to_le_bytes());
            }
        }
    }
    write(dir.join("scores.bin"), bytes).unwrap();
}
