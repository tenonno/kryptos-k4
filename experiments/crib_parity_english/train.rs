use std::{env, fs, io::Write, thread};

const FEATURES: usize = 254;

fn fit(partition: &[u8], books: &[&[u8]]) -> [f64; FEATURES] {
    let mut counts = [0_u32; FEATURES];
    let mut seven = [0_u32; 128];
    for &book in books {
        let mut history = 0_usize;
        for (i, &letter) in book.iter().enumerate() {
            history = ((history << 1) | usize::from(partition[(letter - b'A') as usize])) & 127;
            if i >= 6 {
                seven[history] += 1;
            } else {
                // The marginal counts below start at the seventh character.
                // Restore the shorter contexts at the beginning of each book.
                for n in 1..=i + 1 {
                    counts[(1 << n) - 2 + (history & ((1 << n) - 1))] += 1;
                }
            }
        }
    }
    for (history, freq) in seven.into_iter().enumerate() {
        for n in 1..=7 {
            counts[(1 << n) - 2 + (history & ((1 << n) - 1))] += freq;
        }
    }
    let mut logs = [0.; FEATURES];
    for i in 0..FEATURES {
        logs[i] = ((counts[i] as f64 + 0.5) / ((counts[i] + counts[i ^ 1]) as f64 + 1.)).ln();
    }
    logs
}

fn main() {
    let args: Vec<_> = env::args().collect();
    let corpus = fs::read(&args[1]).unwrap();
    let books: Vec<_> = corpus.split(|&b| b == b'\n').filter(|b| !b.is_empty()).collect();
    assert!(books.iter().all(|b| b.iter().all(u8::is_ascii_uppercase)));
    let partitions = fs::read(&args[2]).unwrap();
    assert_eq!(partitions.len() % 26, 0);
    let mut models = vec![[0.; FEATURES]; partitions.len() / 26];
    let chunk = models.len().div_ceil(2);
    thread::scope(|scope| {
        for (m, p) in models.chunks_mut(chunk).zip(partitions.chunks(chunk * 26)) {
            let books = &books;
            scope.spawn(move || {
                for (out, partition) in m.iter_mut().zip(p.chunks_exact(26)) {
                    *out = fit(partition, books);
                }
            });
        }
    });
    let mut out = std::io::BufWriter::new(fs::File::create(&args[3]).unwrap());
    for model in models {
        for value in model {
            out.write_all(&value.to_le_bytes()).unwrap();
        }
    }
}
