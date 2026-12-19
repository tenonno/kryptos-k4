mod common;
mod double_col;
mod english_guided_sa;
mod fleissner;
mod fleissner_7x7x2;
mod foursquare_sa;
mod hill_trans;
mod quag3_trans_exhaustive;
mod quag_autokey;
mod sandwich_autokey;
mod sandwich_poly;
mod stage6b_rotor_and_joint_sa;
mod stage7_hill3_and_periodic_null;
mod stage8_final_frontiers;
mod stage9_ultra_deep;
mod weltzeituhr_24col_sa;
mod weltzeituhr_4ring;

use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("stage9");
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);

    match mode {
        "fleissner" => fleissner::run_fleissner_sa(threads, 40_000, 120, 12),
        "double_col" => double_col::run_double_col_sa(threads, 40_000, 140, 12),
        "quag_autokey" => quag_autokey::run_quag_autokey_sa(threads, 80_000, 200),
        "hill_trans" => hill_trans::run_hill_trans_sa(threads, 50_000, 160),
        "weltzeituhr_4ring" => weltzeituhr_4ring::run_weltzeituhr_4ring(threads, 12),
        "sandwich_autokey" => sandwich_autokey::run_sandwich_autokey(threads),
        "sandwich_poly" => sandwich_poly::run_sandwich_poly(threads, 12),
        "fleissner_7x7x2" => fleissner_7x7x2::run_fleissner_7x7x2_sa(threads, 35_000, 100, 12),
        "weltzeituhr_24col" => weltzeituhr_24col_sa::run_weltzeituhr_24col_sa(threads, 35_000, 100, 12),
        "guided" => english_guided_sa::run_english_guided_sa(threads, 100_000, 240),
        "foursquare" => foursquare_sa::run_foursquare_sa(threads, 100_000, 200, 60_000),
        "quag3_null96" => quag3_trans_exhaustive::run_quag3_and_null96(threads),
        "stage6b" => stage6b_rotor_and_joint_sa::run_rotor_and_joint_sa(threads, 100_000, 200),
        "stage7" => stage7_hill3_and_periodic_null::run_stage7_hill3_and_nulls(threads),
        "stage8" => stage8_final_frontiers::run_stage8(threads),
        "stage9" => stage9_ultra_deep::run_stage9(threads),
        _ => {
            eprintln!("Usage: k4_rust_lab [stage9|stage8|stage7|...] [threads]");
        }
    }
}
