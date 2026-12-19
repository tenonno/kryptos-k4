mod common;
mod cycle2_feistel;
mod cycle3_global_frac;
mod cycle4_quag_autokey_trans;
mod cycle5_sculpture_rk_k3rot;
mod cycle6_dynamic_table;
mod cycle7_sculpture_rk_exact;
mod cycle8_unknown_3stage;
mod cycle9_split_and_selfkeyed;
mod cycle10_w8_exhaustive;
mod cycle11_w9_exhaustive;
mod cycle12_deep_3stage_sa;
mod cycle13_unk_alpha_and_null_dblcol;
mod cycle14_2rotor_and_nonlin;
mod cycle15_w10_exhaustive;
mod cycle16_lfsr_and_weltzeituhr_2stage;
mod cycle17_w11_exhaustive;
mod cycle18_w12_exhaustive;
mod cycle19_long_period_exact;
mod cycle20_wide_w13_16_sa;
mod cycle21_exact_gromark_prog;

use std::env;

fn main() {
    let args: Vec<String> = env::args().collect();
    let cycle = args.get(1).map(|s| s.as_str()).unwrap_or("19");
    let threads: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(16);

    println!("k4_sc2h starting: cycle='{}', threads={}", cycle, threads);
    match cycle {
        "2" => cycle2_feistel::run_cycle2(threads),
        "3" => cycle3_global_frac::run_cycle3(threads),
        "4" => cycle4_quag_autokey_trans::run_cycle4(threads),
        "5" => cycle5_sculpture_rk_k3rot::run_cycle5(threads),
        "6" => cycle6_dynamic_table::run_cycle6(threads),
        "7" => cycle7_sculpture_rk_exact::run_cycle7(threads),
        "8" => cycle8_unknown_3stage::run_cycle8(threads),
        "9" => cycle9_split_and_selfkeyed::run_cycle9(threads),
        "10" => cycle10_w8_exhaustive::run_cycle10(threads),
        "11" => cycle11_w9_exhaustive::run_cycle11(threads),
        "12" => cycle12_deep_3stage_sa::run_cycle12(threads),
        "13" => cycle13_unk_alpha_and_null_dblcol::run_cycle13(threads),
        "14" => cycle14_2rotor_and_nonlin::run_cycle14(threads),
        "15" => cycle15_w10_exhaustive::run_cycle15(threads),
        "16" => cycle16_lfsr_and_weltzeituhr_2stage::run_cycle16(threads),
        "17" => cycle17_w11_exhaustive::run_cycle17(threads),
        "18" => cycle18_w12_exhaustive::run_cycle18(threads),
        "19" => cycle19_long_period_exact::run_cycle19(threads),
        "20" => cycle20_wide_w13_16_sa::run_cycle20(threads),
        "21" => cycle21_exact_gromark_prog::run_cycle21(threads),
        other => eprintln!("Unknown cycle '{}'", other),
    }
}
