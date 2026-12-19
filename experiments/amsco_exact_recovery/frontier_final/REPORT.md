# K4 AMSCO 最終前方検査パス＆重複なし統合（Read-Only Union）レポート

- **関連レポート（すべて不変保持）**:
  - Stage 0（`w = 8..11, p = 2..12`）: [experiments/amsco_exact_recovery/REPORT.md](../REPORT.md)
  - Stage 1（`w = 12..16, p = 2..16`）: [experiments/amsco_exact_recovery/frontier/REPORT.md](../frontier/REPORT.md)
  - Stage 2（前方検査較正＋176 件）: [experiments/amsco_exact_recovery/frontier_fc/REPORT.md](../frontier_fc/REPORT.md)

## 1. 最終パス（Stage 3）の結果
検証済みの厳密前方検査（アーク整合性伝播）ソルバーを用い、`inv` および Stage 2 完了済みの 176 件を一切再実行せず、**残余の未解決 `fwd` 457 タプルのみ**を対象に全体 180 秒上限（実設定 165 秒、タプル毎上限 `40M nodes / 1,200 ms`、2 スレッド、1 タプル毎 JSONL チェックポイント）で最終実行した。

- **実行時間**: **148.07 秒**（180 秒上限内に全 457 件を実行完了、未着手 0 件）。
- **結果**: **`SAT = 0`, 新規厳密 `UNSAT = 300`, 残余 `UNKNOWN = 157`**（上限理由: `max_ms = 142`, `max_nodes = 15`、訪問ノード `5,884,214,305`、前方枝刈り `1,056,615,997`）。
- **今回新たに 100% 完全 `UNSAT` 確定した `fwd` 範囲**:
  - **`w = 14, fwd`**: `p = 2..14` 全件完全 `UNSAT`（`p = 13`: 32/32, `p = 14`: 16/16 解消）
  - **`w = 15, fwd`**: `p = 2..13` 全件完全 `UNSAT`（`p = 11`: 16/16, `p = 12`: 16/16, `p = 13`: 16/16 解消）
  - **`w = 16, fwd`**: `p = 2..11` 全件完全 `UNSAT`（`p = 9`: 32/32, `p = 10`: 32/32, `p = 11`: 32/32 解消）

### Stage 3 の `(w, p)` 別内訳（全 457 件）
| `(w, p)` | 対象数 | `SAT` | 新規 `UNSAT` | 残余 `UNKNOWN` |
|---|---:|---:|---:|---:|
| `w14_p13` | 32 | 0 | **32** | 0 |
| `w14_p14` | 16 | 0 | **16** | 0 |
| `w14_p15` | 32 | 0 | 25 | 7 |
| `w14_p16` | 32 | 0 | 20 | 12 |
| `w15_p11` | 16 | 0 | **16** | 0 |
| `w15_p12` | 16 | 0 | **16** | 0 |
| `w15_p13` | 16 | 0 | **16** | 0 |
| `w15_p14` | 16 | 0 | 8 | 8 |
| `w15_p15` | 12 | 0 | 4 | 8 |
| `w15_p16` | 16 | 0 | 5 | 11 |
| `w16_p9` | 32 | 0 | **32** | 0 |
| `w16_p10` | 32 | 0 | **32** | 0 |
| `w16_p11` | 32 | 0 | **32** | 0 |
| `w16_p12` | 29 | 0 | 21 | 8 |
| `w16_p13` | 32 | 0 | 13 | 19 |
| `w16_p14` | 32 | 0 | 11 | 21 |
| `w16_p15` | 32 | 0 | 0 | 32 |
| `w16_p16` | 32 | 0 | 1 | 31 |
| **合計** | **457** | **0** | **300** | **157** |

---

## 2. 全 AMSCO 探索の重複なし統合（Read-Only Union）
Stage 0 (`2,112` 件) ＋ Stage 1..3 (`3,840` 件) ＝ **重複なし一意タプル総数 5,952 件**（`build_readonly_union.py` によりキー一意性と非重複を厳密検証済み）。

| 区分 | 一意タプル数 | `SAT` | 厳密 `UNSAT` | 明示的 `UNKNOWN` | 確定済み `fwd` / `inv` 範囲 |
|---|---:|---:|---:|---:|---|
| `w = 8..11` (`p = 2..12`) | 2,112 | **0** | **2,112** | **0** | `fwd`/`inv` とも 100% 完全 `UNSAT` |
| `w = 12` (`p = 2..16`) | 960 | **0** | **928** | 32 (`inv` のみ) | `fwd` 全 `p=2..16` 確定、`inv` `p=2..12` 確定 |
| `w = 13` (`p = 2..16`) | 480 | **0** | **448** | 32 (`inv` のみ) | `fwd` 全 `p=2..16` 確定、`inv` `p=2..12` 確定 |
| `w = 14` (`p = 2..16`) | 960 | **0** | **810** | 150 (`19 fwd + 131 inv`) | `fwd` `p=2..14` 確定 |
| `w = 15` (`p = 2..16`) | 480 | **0** | **376** | 104 (`27 fwd + 77 inv`) | `fwd` `p=2..13` 確定 |
| `w = 16` (`p = 2..16`) | 960 | **0** | **699** | 261 (`111 fwd + 150 inv`) | `fwd` `p=2..11` 確定 |
| **総合計（重複なし）** | **5,952** | **0** | **5,373 (90.3%)** | **579 (`157 fwd + 422 inv`)** | `fwd` 全体では **2,819 / 2,976 (94.7%)** 厳密 `UNSAT` |

- **K4 平文候補**: 全 5,952 タプルを通じて 24/24 クリブ整合解は **0 件**。
- **残余 579 件の明示管理**: すべての未解決エントリ（`157 fwd` + `422 inv`）は `unresolved_explicit.json` に `(w, start_size, grid_mode, dir, order, alphabet, sub_mode, period, cap_reason, source)` 付きで明示保存しており、これ以上の拡張は行わない。

## 3. 生成物
- 未解決抽出: [extract_pending_fwd.py](extract_pending_fwd.py), [pending_fwd_jobs.tsv](pending_fwd_jobs.tsv)
- 最終パスソルバー＆チェックポイント: [main.rs](solver_rs/src/main.rs), [checkpoints.jsonl](checkpoints.jsonl)
- 重複なし統合＆未解決一覧: [build_readonly_union.py](build_readonly_union.py), [readonly_union_summary.json](readonly_union_summary.json), [unresolved_explicit.json](unresolved_explicit.json)
