# Quagmire III CT-Autokey × 転置 全 199 `SAT` 設定の未知 73 位置文字候補レポート（`q3_199_letter_domains`）

- **26字すべて可能と検算できた位置数**: **`73 / 73` 位置**（全 `73 × 26 = 1,898 / 1,898` ペアを独立 97/97 再暗号化で実証）
- **1字以上排除できた位置数**: **`0 / 73` 位置**
- **未判定が残る位置数**: **`0 / 73` 位置**
- **結論**: **全 73 未知位置 × 全 26 文字（`A`〜`Z`）がすべて可能**と厳密に検算されたため、この 199 設定の和集合には**個別位置の未知文字を 1 文字たりともふるいにかける力がない**。なお、同一位置で複数文字（全 26 文字）がそれぞれ可能であっても、**異なる位置の文字同士の組合せが同じ鍵・文字表・設定で同時に実現できるとは限らない**（本結果は位置ごとの周辺和集合であり、同時実現可能性は各設定・鍵ごとに制約される）。

---

## 1. 全 199 `SAT` 設定の再構築・重複監査・出典一覧

全体 `3,003,840` 設定（`Quagmire III CT-Autokey` × `20,860` 転置）から得られた `SAT` 設定 3 群を再構築し、重複と不一致を厳密照合した（全件一覧: [settings_199.tsv](settings_199.tsv)）。

| 群 | 出典ファイル・再出力手順 | 件数 | 他群との重複 | 備考 |
|---|---|---:|---:|---|
| **Group A（初回探索 `d ≤ 5`）** | [q3_trans_exact_results.json](../quagmire_autokey_trans/q3_trans_exact_results.json) (`real_k4.top_candidates`) | `64` | `0` | 全 64 件が `Trans->Sub` |
| **Group B（上限再監査 `d > 5`）** | [extract_b_rs/src/main.rs](extract_b_rs/src/main.rs) → [group_b_100_ids.tsv](group_b_100_ids.tsv) | `100` | `0` | 同時に出力した未判定 47 件が既存 [q3_undetermined_ids.tsv](../undetermined_audit_20261207/q3_undetermined_ids.tsv) と **47/47 完全一致** |
| **Group C（残余 47 件 CP-SAT）** | [q3_residual_results.json](../q3_residual_forced_letters/q3_residual_results.json) (`status == "SAT"`) | `35` | `0` | 残り 12 件は `UNSAT`・未判定 `0` |
| **合計（和集合）** | [settings_199.tsv](settings_199.tsv) | **`199`** | **`0`** | 不一致 `0` 件・全 199 件が `Trans->Sub` |

---

## 2. 実 K4 73 位置 × 26 文字の和集合検証と独立再暗号化

[compute_199_domains.py](compute_199_domains.py) により、199 設定から得た基礎証人およびプライマー窓補完（2 位置）を用いて計 **`198` 個の独立証人**（[witness_pool.jsonl](witness_pool.jsonl)）を構築し、全 `73 × 26 = 1,898` ペアの証拠対応表（[evidence_map.json](evidence_map.json)）および 73 行結果表（[domains_73.tsv](domains_73.tsv)）を保存した（追加の標的 CP-SAT 問い合わせ `0` 回）。

さらに、CP-SAT・暗号構築部と一切コードを共有しない標準ライブラリのみの独立検算スクリプト [verify_evidence.py](verify_evidence.py) を実行し、以下を全件確認した：

- **`198 / 198` 証人**: 26 文字全単射文字表・公開 24 文字一致（`EASTNORTHEAST` `[22..34]`・`BERLINCLOCK` `[64..74]`）・**97/97 順方向再暗号化が実 `K4_CIPHERTEXT` と完全一致**。
- **`1,898 / 1,898` ペア**: 全 73 未知位置（1 始まり）× `A`〜`Z` のすべてが対応する証人の復号文字と一致（**全 73 位置で `n_possible = 26, n_excluded = 0, n_unknown = 0`**）。

---

## 3. 小文字集合総当たり・合成英文・文字度数保存シャッフル対照

| 検証・対照 | 手順・試行数・打ち切り | 選択 `Trans->Sub` 設定数 | 26字全可能位置 | 1字以上排除位置 | 真の未知文字保持 |
|---|---|---:|---:|---:|---|
| **小文字集合総当たり (`M=6`)** | 3 設定和集合 × 全 `6! = 720` 表 × `6` プライマー総当たり照合 | `3`（うち `SAT=1`） | `0/4`（総当たりと **4/4 位置完全一致**） | `4/4`（各 5 字排除完全一致） | **`4/4`** |
| **合成英文陽性（97字・既知鍵）** | `amsco_w6_s2_chk_415032/fwd/L=7/Beau` で暗号化 → 実 K4 と同一の Rust 選抜（`d≤5` + `d>5`, 上限 `10^6` ノード；未判定 `19` 件打切） | `252`（A:`102` + B:`150`） | **`73 / 73`** | **`0 / 73`** | **`73 / 73`（100% 保持）** |
| **文字度数保存シャッフル対照** | `K4_CIPHERTEXT` の度数保存置換 → 同一 Rust 選抜（未判定 `8` 件打切） | `214`（A:`116` + B:`98`） | **`73 / 73`** | **`0 / 73`** | — |
| **実 K4（本実験）** | 同一選抜 + 残余 47 件 CP-SAT 完全決着（未判定 `0`） | `199`（A:`64` + B:`100` + C:`35`） | **`73 / 73`** | **`0 / 73`** | — |

合成英文陽性でも真の未知 73 文字は 100% 保持されたうえで、合成英文・シャッフル対照・実 K4 のいずれでもプライマー脱落を伴う ~200 件の `Trans->Sub` 設定の和集合が全 73 位置×26 文字を完全に飽和させることが確認された。

---

## 4. 保存ファイルと再現コマンド

- **設定一覧（199 行）**: [settings_199.tsv](settings_199.tsv)
- **73 行結果表**: [domains_73.tsv](domains_73.tsv)
- **証拠証人一覧（198 件）**: [witness_pool.jsonl](witness_pool.jsonl)
- **証拠対応表（73 × 26）**: [evidence_map.json](evidence_map.json)
- **統合サマリ JSON**（SHA-256 先頭 `27f1a6f1eb6a0367`）: [q3_199_domains_summary.json](q3_199_domains_summary.json)
- **独立検算スクリプト**: [verify_evidence.py](verify_evidence.py)

```powershell
# 1. Group B (100件) の再出力
cargo build --release --manifest-path experiments/q3_199_letter_domains/extract_b_rs/Cargo.toml
.\experiments\q3_199_letter_domains\extract_b_rs\target\release\audit_rs.exe --node-cap 1000000 --threads 4

# 2. 199 設定和集合の構築・対照試験の実行
python experiments/q3_199_letter_domains/compute_199_domains.py --recompute-k4

# 3. 独立再暗号化検算（標準ライブラリ + k4.data のみ）
python experiments/q3_199_letter_domains/verify_evidence.py
```
