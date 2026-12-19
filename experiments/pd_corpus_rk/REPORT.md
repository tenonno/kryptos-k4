# Public-Domain Mega-Corpus Running Key Audit for Kryptos K4 (`pd_corpus_rk`)

## Executive Summary

- **Acquired Corpus**: **98 public-domain books** (Project Gutenberg, 0 failed), totaling **52,612,098 cleaned A–Z characters** (**52,602,690** 97-char windows).
- **Direct Running Key (12 modes: STD/KRY × Vig/Beau/Var × fwd/rev, all 98 books)**: **631,232,280** evaluations. **0** exact `BERLINCLOCK` (11/11), **0** exact `EASTNORTHEAST` (13/13), **0** exact 24/24. Max observed scores: `BC = 7/11`, `ENE = 7/13`, `tot24 = 10/24` (`BC >= 8`: 0; `tot24 >= 12`: 0).
- **Fuzzy Indel-Tolerant Scan (gap `42 ± 3`, `BC >= 7/11` anchors, all 98 books × 12 modes)**: **46** anchors evaluated across `delta ∈ [-3, +3]`. Max observed `fuzzy_tot24 = 10/24`.
- **Major Route + Running Key (552 models = 92 unique physical 4×31 & K3 routes × 6 cipher variants, 60 Tier-1 books)**: **22,879,637** chars (**12,626,380,104** model-window evaluations) searched via Rust posting lists in **36 ms** (37,327,062 probes). **0** exact `BERLINCLOCK` (11/11) and **0** exact 24/24.
- **Synthetic Positive Verification**: **6/6 PASS (100%)** in 504 ms — 2 direct (fwd/rev), 2 route-combined (ragged 4×31 + K3), and 2 indel-shifted fuzzy (`delta = -2`, `delta = +3`) embedded in real downloaded books (Poe Vol. 1, Poe Vol. 2, King James Bible).
- **Shuffle Negative Control (50 multiplicity-preserving K4 shuffles across all 98 books × 12 modes)**: Empirical p-values show K4 is completely indistinguishable from random ciphertext noise: `p(max_bc >= 7) = 0.8235`, `p(max_ene >= 7) = 1.0000`, `p(max_tot24 >= 10) = 0.8431`, `p(max_fuzzy_tot24 >= 10) = 0.4510`.
- **Verdict**: **Definitive Negative (Null)**. None of the 98 public-domain classics tested (52.6M chars) is the running-key source for K4 under direct, indel-shifted (`±3`), or 552 physical/K3 route-combined running-key models.

## 1. Corpus Breakdown by Category

All raw texts, cleaned `.alpha` streams, and the compiled Rust binary are stored strictly outside the git repository in `%TEMP%/pd_corpus_rk_cache`. German-language texts (`lang=de`) have umlauts/eszett expanded (`ä→AE`, `ö→OE`, `ü→UE`, `ß→SS`) prior to NFKD ASCII A–Z normalization.

| Category | Books | Cleaned A–Z Chars | Tier-1 Route Books | Tier-1 Chars |
|---|---:|---:|---:|---:|
| `crypto_mystery` | 25 | 10,812,358 | 25 | 10,812,358 |
| `egypt_archaeology` | 16 | 5,825,761 | 16 | 5,825,761 |
| `german_berlin` | 14 | 6,248,697 | 1 | 1,344,945 |
| `spy_military` | 12 | 3,704,096 | 12 | 3,704,096 |
| `founding_classics` | 31 | 26,021,186 | 6 | 1,192,477 |
| **Total** | **98** | **52,612,098** | **60** | **22,879,637** |

## 2. Scan Stages & Performance (`rk_mega_scan.rs`, 4 threads)

| Stage | Scope | Evaluations / Probes | Runtime | Result |
|---|---|---:|---:|---|
| Synthetic Positive Suite | 6 cases (2 direct, 2 route, 2 fuzzy indel) | 6 real-book embeddings | 504 ms | **6/6 PASS (100%)** |
| Direct Exact Posting-List | 98 books × 12 modes | 3,178,404 probes | 59 ms | `BC 11/11 = 0`, `ENE 13/13 = 0`, `24/24 = 0` |
| Direct Full + Fuzzy (`42±3`) | 98 books × 12 modes | 631,232,280 evals | 2,840 ms | `max_bc = 7/11`, `max_ene = 7/13`, `max_tot24 = 10/24`, `max_fuzzy = 10/24` |
| 552-Model Route Posting-List | 60 Tier-1 books × 552 models | 12,626,380,104 evals (37,327,062 probes) | 36 ms | `BC 11/11 = 0`, `24/24 = 0` |
| Shuffle Negative Control | 50 K4 shuffles × 98 books × 12 modes | 31,561,614,000 evals | 105,243 ms | All empirical `p >= 0.45` (pure null) |
| **Total Wall Time (Rust)** | All 5 stages | — | **109,810 ms** (~109.8 s) | Full exact/full-scan agreement asserted |

## 3. Observed Score Distributions vs. 50-Shuffle Negative Control

### Real K4 Direct Scan Histograms (631,232,280 evaluations)
- `BERLINCLOCK` (0..11): `[395383405, 189733464, 40713069, 5000900, 381717, 19060, 619, 46, 0, 0, 0, 0]`
- `EASTNORTHEAST` (0..13): `[421358338, 173203444, 32657295, 3725952, 273427, 13353, 461, 10, 0, 0, 0, 0, 0, 0]`
- `Total 24` (0..24): `[265159147, 233536461, 99493458, 26995473, 5202254, 752943, 84280, 7654, 572, 36, 2, 0, 0]` (all zeros for 11..24)

### Empirical p-Values vs. 50 Multiplicity-Preserving K4 Shuffles (`seed = 0x4b34202650440001`)

| Metric | Real K4 Max | Shuffles >= K4 | Empirical `p = (ge+1)/(N+1)` | Shuffle Max Distribution |
|---|---:|---:|---:|---|
| `max_bc` (/11) | **7** | 41/50 | **0.8235** | 6:9, 7:31, 8:10 |
| `max_ene` (/13) | **7** | 50/50 | **1.0000** | 7:21, 8:28, 9:1 |
| `max_tot24` (/24) | **10** | 42/50 | **0.8431** | 9:8, 10:35, 11:6, 12:1 |
| `max_fuzzy_tot24` (/24) | **10** | 22/50 | **0.4510** | 0:9, 8:6, 9:13, 10:16, 11:6 |

## 4. Synthetic Positive Verification Cases

| Case | Kind | Embedded In | Expected Map / Variant / Offset / Delta | Verified |
|---:|---|---|---|---|
| 0 | `direct` | PG #2147 (book 0) | `direct STD/vigenere/fwd in PG#2147@12345` (delta=0) | **PASS (100%)** |
| 1 | `direct` | PG #10 (book 73) | `direct KRYPTOS/beaufort/rev in PG#10@234567` (delta=0) | **PASS (100%)** |
| 2 | `route` | PG #2147 (book 0) | `route ragged_4_31x3/col_snake_lr/fwd|trans_then_rk|fwd KRYPTOS/vigenere in PG#2147@31415` (delta=0) | **PASS (100%)** |
| 3 | `route` | PG #2148 (book 1) | `route k3_plain_window/last97/inv|rk_then_trans|rev STD/variant in PG#2148@42424` (delta=0) | **PASS (100%)** |
| 4 | `fuzzy` | PG #2147 (book 0) | `fuzzy fwd indel(delta=-2) KRYPTOS/variant in PG#2147@20002` (delta=-2) | **PASS (100%)** |
| 5 | `fuzzy` | PG #10 (book 73) | `fuzzy fwd indel(delta=+3) STD/beaufort in PG#10@149997` (delta=3) | **PASS (100%)** |

## 5. Complete Acquired Corpus Manifest (98 Books)

Full SHA-256 hashes and source URLs are recorded in `results.json`.

| # | PG ID | Category | T1 | Lang | Cleaned Chars | SHA-256 (prefix) | Title |
|---:|---:|---|---:|---|---:|---|---|
| 0 | 2147 | `crypto_mystery` | 1 | `en` | 410,019 | `07d13d4d3a2f` | The Works of Edgar Allan Poe — Volume 1 |
| 1 | 2148 | `crypto_mystery` | 1 | `en` | 433,277 | `c8cf5848c434` | The Works of Edgar Allan Poe — Volume 2 |
| 2 | 2149 | `crypto_mystery` | 1 | `en` | 449,797 | `b192e32105ee` | The Works of Edgar Allan Poe — Volume 3 |
| 3 | 2150 | `crypto_mystery` | 1 | `en` | 394,636 | `ffe43715320e` | The Works of Edgar Allan Poe — Volume 4 |
| 4 | 2151 | `crypto_mystery` | 1 | `en` | 323,812 | `5cc07bc5a694` | The Works of Edgar Allan Poe — Volume 5 |
| 5 | 108 | `crypto_mystery` | 1 | `en` | 469,887 | `7746db9d242b` | The Return of Sherlock Holmes |
| 6 | 1661 | `crypto_mystery` | 1 | `en` | 431,493 | `fee74d4bb700` | The Adventures of Sherlock Holmes |
| 7 | 244 | `crypto_mystery` | 1 | `en` | 186,354 | `533963df4b04` | A Study in Scarlet |
| 8 | 2852 | `crypto_mystery` | 1 | `en` | 246,193 | `11b8c9506145` | The Hound of the Baskervilles |
| 9 | 2097 | `crypto_mystery` | 1 | `en` | 178,824 | `e40d8bffd7be` | The Sign of the Four |
| 10 | 834 | `crypto_mystery` | 1 | `en` | 397,068 | `2643de739ed0` | The Memoirs of Sherlock Holmes |
| 11 | 3289 | `crypto_mystery` | 1 | `en` | 240,875 | `b0f793282da2` | The Valley of Fear |
| 12 | 18857 | `crypto_mystery` | 1 | `en` | 380,701 | `c66ea3130fd1` | A Journey to the Centre of the Earth |
| 13 | 3091 | `crypto_mystery` | 1 | `en` | 415,290 | `844da781690c` | The Giant Raft |
| 14 | 164 | `crypto_mystery` | 1 | `en` | 466,260 | `8c8db9ce1d75` | Twenty Thousand Leagues under the Sea |
| 15 | 1268 | `crypto_mystery` | 1 | `en` | 873,510 | `0c164171d182` | The Mysterious Island |
| 16 | 103 | `crypto_mystery` | 1 | `en` | 288,875 | `05b5c3493fe0` | Around the World in Eighty Days |
| 17 | 59607 | `crypto_mystery` | 1 | `en` | 865,212 | `695b7ce89771` | The Golden Bough: A Study in Magic and Religion (Third Edition, Vol. 01 of 12) |
| 18 | 204 | `crypto_mystery` | 1 | `en` | 343,198 | `8bce8bfbb624` | The innocence of Father Brown |
| 19 | 223 | `crypto_mystery` | 1 | `en` | 311,837 | `70356be9e651` | The wisdom of Father Brown |
| 20 | 1695 | `crypto_mystery` | 1 | `en` | 250,435 | `c837d54894ad` | The Man Who Was Thursday: A Nightmare |
| 21 | 155 | `crypto_mystery` | 1 | `en` | 831,456 | `fb6586a116af` | The Moonstone |
| 22 | 583 | `crypto_mystery` | 1 | `en` | 1,055,255 | `dd3d108b4d1d` | The Woman in White |
| 23 | 863 | `crypto_mystery` | 1 | `en` | 244,381 | `4a45ac1c63c4` | The Mysterious Affair at Styles |
| 24 | 1155 | `crypto_mystery` | 1 | `en` | 323,713 | `a78eeb25a622` | The Secret Adversary |
| 25 | 7145 | `egypt_archaeology` | 1 | `en` | 54,504 | `32724d8e2b9d` | The Book of the Dead |
| 26 | 15932 | `egypt_archaeology` | 1 | `en` | 418,370 | `15da0b9ffb43` | The Literature of the Ancient Egyptians |
| 27 | 59783 | `egypt_archaeology` | 1 | `en` | 102,002 | `314e581babfe` | Tutankhamen and the Discovery of His Tomb by the Late Earl of Carnarvon and Mr. Howard Carter |
| 28 | 17325 | `egypt_archaeology` | 1 | `en` | 411,783 | `d40396846b12` | History of Egypt, Chaldæa, Syria, Babylonia, and Assyria, Volume 5 (of 12) |
| 29 | 14400 | `egypt_archaeology` | 1 | `en` | 386,048 | `8c8955dbad41` | Manual of Egyptian Archaeology and Guide to the Study of Antiquities in Egypt |
| 30 | 17321 | `egypt_archaeology` | 1 | `en` | 528,570 | `c87de046596c` | History of Egypt, Chaldea, Syria, Babylonia, and Assyria in the Light of Recent Discovery |
| 31 | 2707 | `egypt_archaeology` | 1 | `en` | 685,735 | `ee8fcd14e257` | The History of Herodotus — Volume 1 |
| 32 | 2456 | `egypt_archaeology` | 1 | `en` | 643,056 | `c108821487e9` | The History of Herodotus — Volume 2 |
| 33 | 19474 | `egypt_archaeology` | 1 | `en` | 247,333 | `c2ac72c5ed42` | Uller Uprising |
| 34 | 32620 | `egypt_archaeology` | 1 | `en` | 302,265 | `4280905c9a3c` | The Three Mulla-mulgars |
| 35 | 16653 | `egypt_archaeology` | 1 | `en` | 722,725 | `19c5166d0706` | Myths of Babylonia and Assyria |
| 36 | 14969 | `egypt_archaeology` | 1 | `en` | 212,010 | `4e4181f07834` | Three Contributions to the Theory of Sex |
| 37 | 11049 | `egypt_archaeology` | 1 | `en` | 295,033 | `f8f4e8368b40` | Eugénie Grandet |
| 38 | 17104 | `egypt_archaeology` | 1 | `en` | 5,395 | `8290cbe9b9a3` | The Rocket Book |
| 39 | 2166 | `egypt_archaeology` | 1 | `en` | 343,394 | `89181f2f0fdd` | King Solomon's Mines |
| 40 | 3155 | `egypt_archaeology` | 1 | `en` | 467,538 | `1c05a735a0f6` | She |
| 41 | 2229 | `german_berlin` | 0 | `de` | 150,796 | `d92c0b35e48b` | Faust: Der Tragödie erster Teil |
| 42 | 2230 | `german_berlin` | 0 | `de` | 237,464 | `e8b477abfca1` | Faust: Der Tragödie zweiter Teil |
| 43 | 22367 | `german_berlin` | 0 | `de` | 100,976 | `76fff2217254` | Die Verwandlung |
| 44 | 7849 | `german_berlin` | 0 | `en` | 348,703 | `d81d0d9feb84` | The Trial |
| 45 | 7205 | `german_berlin` | 0 | `de` | 417,076 | `db804a3dd580` | Also sprach Zarathustra: Ein Buch für Alle und Keinen |
| 46 | 1998 | `german_berlin` | 0 | `en` | 493,681 | `87392adcc7d6` | Thus Spake Zarathustra: A Book for All and None |
| 47 | 4363 | `german_berlin` | 0 | `en` | 303,727 | `140165727814` | Beyond Good and Evil |
| 48 | 2591 | `german_berlin` | 0 | `en` | 396,432 | `481780ffc343` | Grimms' Fairy Tales |
| 49 | 6527 | `german_berlin` | 0 | `de` | 236,037 | `e64819c9cf0e` | Debian GNU/Linux : Guide to Installation and Usage |
| 50 | 6343 | `german_berlin` | 0 | `de` | 1,074,627 | `dde90042f110` | Kritik der reinen Vernunft |
| 51 | 4280 | `german_berlin` | 0 | `en` | 1,025,463 | `44b79a6f5792` | The Critique of Pure Reason |
| 52 | 1946 | `german_berlin` | 1 | `en` | 1,344,945 | `dbfea26d5222` | On War |
| 53 | 2407 | `german_berlin` | 0 | `de` | 88,463 | `a5a38cc0c311` | Die Leiden des jungen Werther — Band 1 |
| 54 | 23532 | `german_berlin` | 0 | `de` | 30,307 | `bd34c0a710cd` | Betrachtung |
| 55 | 132 | `spy_military` | 1 | `en` | 240,580 | `28965e6dd292` | The Art of War |
| 56 | 1232 | `spy_military` | 1 | `en` | 224,315 | `befdf47b45e0` | The Prince |
| 57 | 2226 | `spy_military` | 1 | `en` | 442,609 | `b27589db72d5` | Kim |
| 58 | 974 | `spy_military` | 1 | `en` | 408,099 | `a3d656c0143c` | The Secret Agent: A Simple Tale |
| 59 | 219 | `spy_military` | 1 | `en` | 163,579 | `feb096a1296d` | Heart of Darkness |
| 60 | 558 | `spy_military` | 1 | `en` | 165,541 | `48906552e34d` | The Thirty-Nine Steps |
| 61 | 560 | `spy_military` | 1 | `en` | 524,890 | `545670fe6ac1` | Mr. Standfast |
| 62 | 2360 | `spy_military` | 1 | `en` | 467,903 | `ff5df1ede5ff` | The Riddle of the Sands |
| 63 | 222 | `spy_military` | 1 | `en` | 313,854 | `63d2a1ea7c4a` | The Moon and Sixpence |
| 64 | 36 | `spy_military` | 1 | `en` | 266,356 | `7709acdb6fb7` | The war of the worlds |
| 65 | 5230 | `spy_military` | 1 | `en` | 210,446 | `597201bc0c1e` | The Invisible Man: A Grotesque Romance |
| 66 | 120 | `spy_military` | 1 | `en` | 275,924 | `689ff853eba0` | Treasure Island |
| 67 | 1 | `founding_classics` | 1 | `en` | 8,448 | `6cb6c0a224a7` | The Declaration of Independence of the United States of America |
| 68 | 5 | `founding_classics` | 1 | `en` | 22,328 | `a392b34ff2b7` | The United States Constitution |
| 69 | 2 | `founding_classics` | 1 | `en` | 2,276 | `d17d60dfa497` | The United States Bill of Rights |
| 70 | 1404 | `founding_classics` | 1 | `en` | 929,823 | `b7373285268e` | The Federalist Papers |
| 71 | 11 | `founding_classics` | 1 | `en` | 108,083 | `f9c04202e5fc` | Alice's Adventures in Wonderland |
| 72 | 12 | `founding_classics` | 1 | `en` | 121,519 | `8321cd143f3d` | Through the Looking-Glass |
| 73 | 10 | `founding_classics` | 0 | `en` | 3,225,906 | `b6c30fd38555` | The King James Version of the Bible |
| 74 | 100 | `founding_classics` | 0 | `en` | 4,057,397 | `7e306863c641` | The Complete Works of William Shakespeare |
| 75 | 2701 | `founding_classics` | 0 | `en` | 955,234 | `553b9bb98cef` | Moby Dick; Or, The Whale |
| 76 | 35 | `founding_classics` | 0 | `en` | 141,343 | `8616ad983f53` | The Time Machine |
| 77 | 26 | `founding_classics` | 0 | `en` | 362,445 | `850746d9c3f7` | Paradise Lost |
| 78 | 8800 | `founding_classics` | 0 | `en` | 466,272 | `1136aac0ee87` | The divine comedy |
| 79 | 6130 | `founding_classics` | 0 | `en` | 853,690 | `9b6c895f1fc9` | The Iliad |
| 80 | 1727 | `founding_classics` | 0 | `en` | 525,562 | `bc05bfa8019f` | The Odyssey |
| 81 | 1497 | `founding_classics` | 0 | `en` | 940,996 | `9b55184118f6` | The Republic |
| 82 | 1228 | `founding_classics` | 0 | `en` | 750,036 | `a952c6151c36` | On the Origin of Species By Means of Natural Selection |
| 83 | 205 | `founding_classics` | 0 | `en` | 496,807 | `3f9d9549529b` | Walden, and On The Duty Of Civil Disobedience |
| 84 | 1322 | `founding_classics` | 0 | `en` | 542,387 | `f13a9898c274` | Leaves of Grass |
| 85 | 16643 | `founding_classics` | 0 | `en` | 415,273 | `2827dc9d6dcc` | Essays by Ralph Waldo Emerson |
| 86 | 84 | `founding_classics` | 0 | `en` | 332,444 | `c18c86b173b0` | Frankenstein; or, The modern Prometheus |
| 87 | 345 | `founding_classics` | 0 | `en` | 643,295 | `4753d1d64033` | Dracula |
| 88 | 1342 | `founding_classics` | 0 | `en` | 563,941 | `59ac67874a48` | Pride and Prejudice |
| 89 | 2600 | `founding_classics` | 0 | `en` | 2,516,921 | `bfb1e4c25ccc` | War and Peace |
| 90 | 2554 | `founding_classics` | 0 | `en` | 874,687 | `014e3d5ff05a` | Crime and Punishment |
| 91 | 996 | `founding_classics` | 0 | `en` | 1,791,553 | `01b29673967a` | Don Quixote |
| 92 | 4300 | `founding_classics` | 0 | `en` | 1,182,235 | `afd0726fe4d5` | Ulysses |
| 93 | 174 | `founding_classics` | 0 | `en` | 331,523 | `1f383ad7cf92` | The Picture of Dorian Gray |
| 94 | 43 | `founding_classics` | 0 | `en` | 107,464 | `7851591f7158` | The strange case of Dr. Jekyll and Mr. Hyde |
| 95 | 74 | `founding_classics` | 0 | `en` | 301,098 | `8d3251e9dbf5` | The Adventures of Tom Sawyer, Complete |
| 96 | 76 | `founding_classics` | 0 | `en` | 427,815 | `1826a639a66c` | Adventures of Huckleberry Finn |
| 97 | 1184 | `founding_classics` | 0 | `en` | 2,022,385 | `543d6889f1da` | The Count of Monte Cristo |
