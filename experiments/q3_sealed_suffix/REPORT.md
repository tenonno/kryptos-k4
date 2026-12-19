# Quagmire III CT-Autokey × 転置：伏せた末尾 23 文字の予測試験レポート（`q3_sealed_suffix`）

- **12 件の合成英文校正ゲート（目安：6/12 以上で末尾 12/23 文字以上一致）**: **`9 / 12` 達成（通過）**（末尾正解数: `23, 23, 23, 21, 18, 16, 14, 13, 12, 3, 2, 2` / 23；全 12 件で真の設定が `SAT` 候補群に残存）。
- **実 K4 首位を同等以上に上回る文字度数保存シャッフル対照件数（分母付き）**: **`31 / 50`**（経験 $p = (31+1)/51 = \mathbf{0.6275}$；実 K4 末尾 23 文字バイグラムスコア **`-9.09783`** はシャッフル 50 件の中央値 `-8.90961` より下、範囲 `-10.40721 .. -6.78722`）。
- **独立再暗号化**: 合成 12 件・実 K4・シャッフル 50 件の**全 63 件の凍結首位鍵**について、独立 Python 実装による 97/97 順方向再暗号化および公開 24 文字一致を全件検証済み。
- **結論区分**: **対照と区別できなかった（末尾予測能力なし）**。よって、**Quagmire III CT-Autokey × 転置系列の語当て・言語モデル調整は本実験をもって終了**する（根拠のない新しい推測語は追加しない）。

---

## 1. 漏洩防止設計と既存 199 設定の選別監査

1. **既存 199 設定の監査**: 既存の 199 設定（[settings_199.tsv](../q3_199_letter_domains/settings_199.tsv)）自体は公開 24 文字の代数整合性（`SAT`）のみで選ばれていたが、以前の可視化用平文・文字表は未知 73 文字全体（末尾 23 文字を含む）の英文スコアで選ばれていた。そのため本実験では過去の文字表・プライマーを一切流用せず、**全入力（合成 12 件・実 K4・シャッフル 50 件）について同一の Rust ソルバー [sealed_rs/src/main.rs](sealed_rs/src/main.rs)（上限 `node_cap = 250,000`）で全 `3,003,840` 設定から公開 24 文字のみで再選抜**した。
2. **学習区間と封印末尾の厳密分離**:
   - **分離言語モデル**: `data/enable1_4_16.txt` のみから固定バイグラム対数確率表 [bigram_table.txt](bigram_table.txt)（SHA-256 先頭 `f7f78176dacdcaca`）を構築（12 件の合成散文とは完全分離）。
   - **学習側 50 文字**: 1 始まり `1..21`（`[0:21]`、内部バイグラム 20 個）と `35..63`（`[34:63]`、内部バイグラム 28 個）の計 48 内部バイグラムのみで一様分布比対数尤度比（LLR）を算出し、公開語をまたぐ n-gram および末尾 `75..97` を完全に遮断。
   - **自由パラメータの固定同点規則**: 公開式に現れない未使用文字はアルファベット昇順で空き順位へ補完し、非公開プライマー位置は順位 `0`（インジケータ文字）に固定。完全な首位鍵を SHA-256 凍結してから初めて末尾 23 文字（`75..97`、内部バイグラム 22 個）を開封・採点した。

---

## 2. 合成英文 12 件の校正ゲート結果（`9 / 12` 通過）

全件表: [synthetics_12.tsv](synthetics_12.tsv)（`node_cap = 250,000`）。

| # | 真の構成（未知ランダム $26!$ 表） | 真の設定 `SAT` | 首位一致 | 末尾正解/23 | 代数確定 `D`/23 | 末尾 `bg` | 12/23 達成 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `col_w7_3051624\|Sub->Trans\|fwd\|L=5\|Vig` | ○ | ○ | **`18/23`** | 17 | `-6.7948` | **PASS** |
| 2 | `amsco_w6_s2_chk_415032\|Trans->Sub\|fwd\|L=7\|Beau` | ○ | ○ | **`23/23`** | 20 | `-5.7162` | **PASS** |
| 3 | `mysz_w6_000001\|Sub->Trans\|rev\|L=9\|VarBeau` | ○ | ○ | **`14/23`** | 12 | `-6.5261` | **PASS** |
| 4 | `dbl_rotCW10_rotCCW11\|Trans->Sub\|rev\|L=4\|Vig` | ○ | × | `3/23` | 8 | `-8.2809` | fail |
| 5 | `col_w6_415023\|Sub->Trans\|rev\|L=6\|Beau` | ○ | ○ | **`16/23`** | 13 | `-6.5598` | **PASS** |
| 6 | `rail_r5_o2\|Trans->Sub\|fwd\|L=8\|VarBeau` | ○ | ○ | **`21/23`** | 21 | `-5.7877` | **PASS** |
| 7 | `amsco_w5_s1_seq_20413\|Sub->Trans\|fwd\|L=4\|VarBeau` | ○ | ○ | **`23/23`** | 17 | `-5.4676` | **PASS** |
| 8 | `spiral_cw_w8\|Trans->Sub\|rev\|L=6\|Beau` | ○ | × | `2/23` | 11 | `-9.1009` | fail |
| 9 | `row_boust_w9_s0\|Sub->Trans\|rev\|L=7\|Vig` | ○ | ○ | **`13/23`** | 12 | `-7.3408` | **PASS** |
| 10 | `col_w5_24031_inv\|Trans->Sub\|fwd\|L=5\|Vig` | ○ | × | `2/23` | 10 | `-8.0520` | fail |
| 11 | `rail_r7_o3_inv\|Sub->Trans\|fwd\|L=8\|Beau` | ○ | ○ | **`23/23`** | 22 | `-5.4497` | **PASS** |
| 12 | `amsco_w4_s2_chk_3021\|Trans->Sub\|rev\|L=3\|VarBeau` | ○ | × | **`12/23`** | 10 | `-7.1023` | **PASS** |

---

## 3. 実 K4 凍結首位候補と 50 件シャッフル対照との比較

- **実 K4 凍結首位候補**（[k4_frozen_top1.json](k4_frozen_top1.json)、凍結 SHA-256 先頭 `931cab5e737ec26e`、独立 97/97 再暗号化一致、`SAT = 146`、上限未判定 `90` 件）:
  - 設定: `rail_r20_o29|Trans->Sub|rev|L=11|Vig`（`num_eqs = 13, k = 20, d = 7`）
  - 学習側 50 文字 LLR: `15.08581`（代数確定 31 文字・内部バイグラム 17 個）
  - 文字表（順位 `0..25`）: `HXMAWDIUOEPGNQRZVSYCKJFBTL`
  - プライマー: `XLSTSCEIQDZ`
  - 全文 97 文字: `TRCOBDNFIEOGFOBRHNODAEASTNORTHEASTDBOMUGCESIOHMHDEGYTZYTBSUWRKNBERLINCLOCKDVZSPKAENXGARJPZHPWMONF`
  - **封印末尾 23 文字（1 始まり `75..97`）**: **`DVZSPKAENXGARJPZHPWMONF`**
  - **末尾の自由パラメータ依存位置マスク（`75..97`）**: `UUUDUDDUDUDDDUUUUUDUDUU`（`D` = 代数確定 `9` 箇所 [`78, 80, 81, 83, 85, 86, 87, 93, 95`]、`U` = 未使用文字の固定同点補完 `14` 箇所、`P` = 自由プライマー `0` 箇所）
  - **末尾 23 文字バイグラムスコア**: **`-9.09783`**（非英文ノイズ）
- **50 件の文字度数保存シャッフル対照**（[shuffles_50.tsv](shuffles_50.tsv)、同一 `node_cap = 250,000`・同一探索）:
  - シャッフル末尾バイグラムスコア分布: 最小 `-10.40721` / **中央値 `-8.90961`** / 最大 `-6.78722`
  - **実 K4（`-9.09783`）以上のスコアを出したシャッフル**: **`31 / 50`（経験 $p = 0.6275$）**。

---

## 4. 再現コマンドと保存ファイル

- Rust 封印ソルバー: [sealed_rs/src/main.rs](sealed_rs/src/main.rs)
- 実行・独立再暗号化スクリプト: [run_sealed_suffix.py](run_sealed_suffix.py)
- 統合結果 JSON（SHA-256 先頭 `7f3f999e5e2617ff`）: [sealed_suffix_results.json](sealed_suffix_results.json)
- 詳細表: [synthetics_12.tsv](synthetics_12.tsv), [shuffles_50.tsv](shuffles_50.tsv), [k4_frozen_top1.json](k4_frozen_top1.json)

```powershell
cargo build --release --manifest-path experiments/q3_sealed_suffix/sealed_rs/Cargo.toml
python experiments/q3_sealed_suffix/run_sealed_suffix.py
```
