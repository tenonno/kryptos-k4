mod common;
mod track1_rk;
mod track2_strip_sandwich;
mod track3_nulls_trans;
mod track4_audit_ctnulls;

use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    let track = args.get(1).map(|s| s.as_str()).unwrap_or("all");
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);

    println!("k4_lit_goal starting: track='{}', threads={}", track, threads);
    match track {
        "1" => track1_rk::run_track1(threads),
        "2" => track2_strip_sandwich::run_track2(threads),
        "3" => track3_nulls_trans::run_track3(threads),
        "4" => track4_audit_ctnulls::run_track4(threads),
        "all" => {
            track1_rk::run_track1(threads);
            track2_strip_sandwich::run_track2(threads);
            track3_nulls_trans::run_track3(threads);
            track4_audit_ctnulls::run_track4(threads);
        }
        other => eprintln!("Unknown track '{}'. Use 1, 2, 3, 4, or all.", other),
    }
}
