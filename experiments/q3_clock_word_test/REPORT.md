# K4 61〜63 文字目 `THE`（および同一頻度 5 並び）同時整合検証レポート（`q3_clock_word_test`）

- **`THE` の可否（1 始まり 61〜63 文字目、Python `[60:63]`）**: **可能**（`SAT = 29 / 199`, `UNSAT = 170 / 199`, `UNKNOWN = 0 / 199`）
- **比較 5 通り（`EHT`, `ETH`, `HET`, `HTE`, `TEH`）の可否**: **5 通りすべて可能**（`EHT`: `24/199`, `ETH`: `25/199`, `HET`: `25/199`, `HTE`: `24/199`, `TEH`: `25/199`）
- **未判定件数**: **`0 / 1,194`**（全 6 並び × 全 199 設定で上限到達 `0` 件）
- **追加の未知文字（事前指定の 60・75・76 文字目）が確定したか**: **確定 `0 / 3`（すべて非一意）**（`THE` に適合した 29 件の独立検証済み証人だけで、60 文字目に `18` 種、75 文字目に `19` 種、76 文字目に `19` 種の異なる文字が出現）
- **結論**: 比較対象 5 通りを含めて全 6 通りが可能であったため、**「6通りを判別できなかった」**。なお `THE` は `BERLINCLOCK`（64〜74 文字目）の直前に対する事前指定の文法上の仮説であり、新しい公開平文や作者の証言ではない。また、整合する設定数（`24〜29/199`）は単語の確率には換算しない。

---

## 1. 事前固定条件と独立検算（実 K4 実行前）

実 K4 を見る前に、位置を 1 始まり `61..63`（`[60:63]`）、主仮説を `THE`、同一位置・同一文字頻度の比較対象を `EHT`・`ETH`・`HET`・`HTE`・`TEH` の 5 通り、条件付き隣接検査位置を 1 始まり `60, 75, 76`（`[59], [74], [75]`）に固定した。全 199 設定は [settings_199.tsv](../q3_199_letter_domains/settings_199.tsv) をそのまま使用し、過去の結果は一切変更していない。

実 K4 実行前の検算（[run_clock_word_test.py](run_clock_word_test.py)）：
1. **小文字集合全数オラクル（$M = 6$, 全 $6! = 720$ 文字表 × $6^2 = 36$ プライマー）**: 3 文字同時整合の 6 並び（`DFA` ほか 5 並び）および隣接位置の一意性について、総当たりオラクルと CP-SAT が **6/6 通り完全一致**（真の並び `DFA` のみ `SAT`・隣接 `B` 一意、残り 5 並びはすべて `UNSAT`）。
2. **別コード暗号化による 97 文字合成陽性（公開 24 字＋`THE`）**: 独立暗号化関数（[verify_evidence.py](../q3_199_letter_domains/verify_evidence.py) の `independent_forward_encrypt`）で `rail_r18_o20|Trans->Sub|rev|L=11|Vig` により暗号化した 97 文字から、`0.11 s` で `THEBERLINCLOCK` を復元し、97/97 独立再暗号化一致を確認。

---

## 2. 全 6 並びの 199 設定検査結果と検算可能な完全証人

全 `6 × 199 = 1,194` 検査の設定別内訳は [per_setting_199x6.tsv](per_setting_199x6.tsv) に保存した。各並びの代表証人（全 97 文字平文は [verified_witnesses.jsonl](verified_witnesses.jsonl) および [clock_word_results.json](clock_word_results.json) に収録）はすべて `independent_forward_encrypt` により **暗号文 97/97 文字・公開 24 文字・追加 3 文字の完全一致**を検証済みである。

| 並び（61〜63） | 区分 | 全体判定 | `SAT` | `UNSAT` | `UNKNOWN` | 代表証人設定（`Trans->Sub`） | 文字表（順位 `0..25`） | プライマー | 復号抜粋 `59..78`（1始まり） |
|---|---|---|---:|---:|---:|---|---|---|---|
| **`THE`** | 主仮説 | **可能** | `29` | `170` | `0` | `rail_r20_o31\|rev\|L=9\|VarBeau` | `OMRSLKZPFJWBAYEDXINUQTHGVC` | `CTNCEZSEA` | `XWTHEBERLINCLOCKDHFM` |
| `EHT` | 比較対象 | **可能** | `24` | `175` | `0` | `spiral_cw_w30\|rev\|L=12\|Beau` | `OVPMNZLRHSYKQXECTWUGAFIJBD` | `HKBJITBFDXYC` | `OTEHTBERLINCLOCKFOEB` |
| `ETH` | 比較対象 | **可能** | `25` | `174` | `0` | `spiral_cw_w30\|rev\|L=12\|Beau` | `OSUKIAZRTDXVCFEJQYNWPLBMHG` | `VKMXPDMLYTKJ` | `OUETHBERLINCLOCKBOEZ` |
| `HET` | 比較対象 | **可能** | `25` | `174` | `0` | `spiral_cw_w30\|rev\|L=12\|Beau` | `OSUMHJNXAYQWPFERTDLKZVIBCG` | `BKZUAHZMXVCM` | `OUHETBERLINCLOCKDOEC` |
| `HTE` | 比較対象 | **可能** | `24` | `175` | `0` | `spiral_cw_w30\|rev\|L=12\|Beau` | `OVZXHSBANJUGQCERPFILTWMKYD` | `YKXFIDXXGLWJ` | `OTHTEBERLINCLOCKNOET` |
| `TEH` | 比較対象 | **可能** | `25` | `174` | `0` | `rail_r18_o20\|rev\|L=9\|VarBeau` | `WXITPUDQZONSGEAYFBRLMKVHCJ` | `DGAZCRKWW` | `PZTEHBERLINCLOCKADSM` |

---

## 3. `THE` 仮定下での隣接未知位置（60・75・76 文字目）の一意性検証

`THE` が可能であった 29 設定の独立検証済み証人（すべて 97/97 再暗号化一致・公開 24 文字＋`61..63=THE` 一致）を横断した結果、3 位置とも異なる 2 例以上が即座に得られ、**すべて非一意**と確定した。

| 位置（1始まり） | 判定（`THE` 仮定下） | 29 証人中の出現文字種数 | 異なる検証済み例 1（文字・設定・プライマー） | 異なる検証済み例 2（文字・設定・プライマー） |
|---:|---|---:|---|---|
| **60** | **非一意** | `18` 種 (`BCDEFIJKOPQRSTUVWX`) | `B`: `spiral_cw_w20_inv\|rev\|L=12\|VarBeau`, `QPHMTOWOXOIV` | `C`: `rail_r19_o24\|rev\|L=12\|Vig`, `YGMKQQRJNBTR` |
| **75** | **非一意** | `19` 種 (`ABDFJKLMOPQRSTUWXYZ`) | `A`: `rail_r19_o24\|rev\|L=12\|Beau`, `FGWYOVLMCNMR` | `B`: `amsco_w3_s2_seq_012_inv\|rev\|L=11\|Beau`, `UHIUPAYUUZD` |
| **76** | **非一意** | `19` 種 (`ABDFGHIJLMNOPRTVWXZ`) | `A`: `spiral_cw_w17_inv\|rev\|L=11\|Beau`, `KQSGRTHHQAZ` | `B`: `rail_r19_o24\|rev\|L=12\|Beau`, `FGWYOVLMCNMR` |

---

## 4. 再現コマンドと保存ファイル

- 実行・検証スクリプト: [run_clock_word_test.py](run_clock_word_test.py)
- 結果 JSON（SHA-256 先頭 `8558545491a9d426`）: [clock_word_results.json](clock_word_results.json)
- 199 設定 × 6 並び結果表: [per_setting_199x6.tsv](per_setting_199x6.tsv)
- 完全検証済み証人一覧（97 文字平文・文字表・プライマー）: [verified_witnesses.jsonl](verified_witnesses.jsonl)

```powershell
python experiments/q3_clock_word_test/run_clock_word_test.py
```
