use std::io::{self, BufRead};

#[allow(dead_code)]
mod symbolic {
    include!("../running_key_followup/symbolic_routes/solver_rs/src/main.rs");

    fn verdict(eqs: &[EqTriple], mode: SignMode) -> String {
        for limit in [2_000_000, 20_000_000] {
            let result = solve_exact(eqs, mode, 13, limit, 1, 0);
            match result.status {
                Status::Sat => return r_to_alphabet_str(&result.witness_r.unwrap()),
                Status::Unsat => return "-".into(),
                Status::Unknown => continue,
            }
        }
        "?".into()
    }

    pub fn check(line: &str) -> String {
        let fields: Vec<_> = line.split_whitespace().collect();
        let mode = SignMode::from_str(fields[0]);
        let mut eqs: Vec<_> = fields[1].as_bytes().chunks_exact(3)
            .map(|v| EqTriple { c: v[0]-b'A', p: v[1]-b'A', k: v[2]-b'A' }).collect();
        let base = verdict(&eqs, mode);
        if base == "-" {
            return base;
        }
        let probe = fields[2].as_bytes();
        let mut results = vec![base];
        for letter in 0..26 {
            eqs.push(EqTriple { c: probe[0]-b'A', p: letter, k: probe[1]-b'A' });
            results.push(verdict(&eqs, mode));
            eqs.pop();
        }
        results.join(" ")
    }
}

fn main() {
    for line in io::stdin().lock().lines() {
        println!("{}", symbolic::check(&line.unwrap()));
    }
}
