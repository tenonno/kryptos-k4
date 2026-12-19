# 平文トリガー不規則鍵歩進（周期 2〜8・任意未知鍵・転置なし）検証レポート

- **作業ディレクトリ**: `experiments/pt_triggered_key_step/`
- **生成物**:
  - 事前仕様書・既存照合表: [SPEC.md](SPEC.md)
  - 独立ベンチマーク生成: [generate_benchmarks.py](generate_benchmarks.py) → `benchmarks_public.json` / `benchmarks_secret.json` / `shuffles_public.json`
  - 厳密ソルバー・保留採点: [solve_pt_step.py](solve_pt_step.py)
  - K4 採点前予測保存: [k4_berlinclock_predictions.json](k4_berlinclock_predictions.json)
  - 全結果 JSON: [pt_step_results.json](pt_step_results.json)
- **新しく読めた未知文字**: **0 文字**
- **結論区分**: **証明した範囲で解なし**（転置なし、`{STD, KRYPTOS}` × `{Vigenère/Variant Beaufort, Beaufort}` × 周期 `p = 2..8` × `{Reset, Hold, DoubleStep}` × 27 トリガー集合 `{A..Z, AEIOU}` ＝ 全 `2,268` 設定 × 全 $26^p$ 任意鍵 × 全初期状態 $s_0$ において、**`BERLINCLOCK` 単独整合すら 0 件**、両公開語 24 文字整合も **0 件**、未判定 **0 件**）。

---

## 1. 予測能力の事前検証（盲検合成 24 件・シャッフル対照 20 件）

独立スクリプト [generate_benchmarks.py](generate_benchmarks.py) で鍵・設定を伏せて作成した 97 文字英文暗号 24 件（`p = 2..8`、3 歩進則、単独文字＋`AEIOU`、非ゼロ初期状態 $s_0$ を網羅）に対し、`BERLINCLOCK`（`63..73`）のみで候補を選び未知 73 文字の英文スコアで順位付けした後、保留語 `EASTNORTHEAST`（13 文字）と未知 73 文字の復元率を採点した（実行時間 `30.88 s`）。

| 評価項目 | 結果 |
|---|---|
| 盲検合成 24 件：モード A 1 位の保留語 `EASTNORTHEAST` 一致 | **23/24 件で `13/13`（100%）**、残り 1 件（`SYN_15`）は `11/13` |
| 盲検合成 24 件：モード A 1 位の未知 73 文字復元 | **20/24 件で `73/73`（100%）**、平均 **`72.4 / 73`（99.2%）** |
| 盲検合成 24 件：モード B（24 文字整合）1 位の未知 73 文字復元 | **21/24 件で `73/73`（100%）** |
| 文字度数保存シャッフル対照 20 件（モード A / モード B） | 全 20 件とも **モード A 候補 `0` 件・モード B 生存 `0` 件** |

- **部分復元にとどまった 4 件の識別不能要因**:
  - `SYN_04`（`p=4/reset/AEIOU`, `72/73`）・`SYN_22`（`p=8/reset/AEIOU`, `72/73`）: 母音ごとに位置 0 へ戻るため、最初の母音より前の先頭 1 文字を未訪問スロット（`p=6, s0=5`）に吸収でき、先頭 1 文字のみ高頻度文字へ置き換わった。
  - `SYN_08`（`p=5/hold/AEIOU`, `71/73`）: 最初の母音以前の未訪問スロット自由度により 2 文字が不一致。
  - `SYN_15`（`p=7/double/I`, モード A `63/73` → モード B `73/73`）: `BERLINCLOCK` 内の `I` で 2 歩進んだため 7 スロット中 1 スロットが未訪問となり、単一文字頻度では 1 スロットが別値に選ばれた（`EASTNORTHEAST` を加えたモード B では `73/73` 完全復元）。

---

## 2. 実 K4 の結果と鳩の巣原理による厳密不成立の根拠

- **モード A（`BERLINCLOCK` 単独）**: `bc_slot_consistent = 0`、`bc_free_ge3_unexpanded = 0`、`fulltext_consistent_candidates = 0`（候補 0 件のため `EASTNORTHEAST` 予測対象なし）。
- **モード B（両公開語 24 文字＋全文検算）**: `joint24_slot_consistent = 0`、`joint24_free_ge4 = 0`、`fulltext_24_exact_survivors = 0`。

### `BERLINCLOCK` 単独で全件が排除される初等的根拠

K4 の `BERLINCLOCK`（1始まり 64〜74、`NYPVTTMZFPK`）が要求する 11 個の鍵値は以下の通り。

| 文字表 | モード | `BERLINCLOCK` の要求鍵値（11 文字） | 相異なる鍵値数 | 鳩の巣原理による下限 |
|---|---|---|---:|---|
| `STD` | `Vigenère / Variant` | `[12, 20, 24, 10, 11, 6, 10, 14, 17, 13, 0]` | **10 / 11** | **任意の歩進則でも $p \le 9$ は厳密に不可能** |
| `KRYPTOS` | `Vigenère / Variant` | `[11, 17, 2, 5, 15, 11, 9, 8, 7, 20, 0]` | **10 / 11** | **任意の歩進則でも $p \le 9$ は厳密に不可能** |
| `KRYPTOS` | `Beaufort` | `[1, 13, 4, 13, 19, 23, 1, 16, 17, 12, 0]` | **9 / 11** | **任意の歩進則でも $p \le 8$ は厳密に不可能** |
| `STD` | `Beaufort` | `[14, 2, 6, 6, 1, 6, 14, 10, 19, 17, 20]` | **8 / 11** | 任意の歩進則でも $p \le 7$ は不可能。$p = 8$ も `s[2]=s[3]=s[5]` かつ `s[0]=s[6]` が `{Reset, Hold, DoubleStep}` のいずれでも矛盾 |

したがって、転置なしの平文トリガー不規則鍵歩進（周期 2〜8）は、本実験の 3 歩進則・27 トリガー集合にとどまらず、`STD/Vig`, `KRYPTOS/Vig`, `KRYPTOS/Beau` では**いかなる鍵ポインタ歩進則でも**（さらに `STD/Beau` でも $p \le 7$ で任意の歩進則、$p = 8$ で全 3 歩進則×27 集合）厳密に不成立である。

## 3. 再現コマンド

```powershell
python experiments/pt_triggered_key_step/generate_benchmarks.py
python experiments/pt_triggered_key_step/solve_pt_step.py
```
