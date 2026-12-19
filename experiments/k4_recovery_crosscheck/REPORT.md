# K4 最終平文復元クロスチェック報告書（`k4_recovery_crosscheck`・監査修正版）

- **更新日時（検証済み JST）**: `2026-12-07 11:09:28 +09:00`
- **計算時間**: `< 2 s`（`OMP_NUM_THREADS=1`）
- **最終判定**: **棄権（`ABSTAIN` — 独立検証された新規 K4 平文は 0 文字）**

---

## 1. 実際に復元された K4 平文の最終要約（無条件 vs 条件付き）

| 区分 | 復元された新規平文（24 公開クリブ以外） | 根拠・状態 |
|---|---|---|
| **無条件（独立検証済み新規平文）** | **0 文字（棄権）** | 5 群・21 候補・143 異群ペア（うち異機構ペア 73 件で **0/73**、Gromark 同機構異群 70 件で長さ 3 `"ETH"` 1 件のみ）の厳密監査により棄権 |
| **条件付き（モデル仮定下の代数的強制文字）** | 8 進 5 桁 Gromark 全 4 プライマー和集合（任意 $(p,c)\in S_{26}^2$）下で **3 箇所強制**（1-based `39:N, 44:T, 53:K`、`3∈{A,K}`）；全 43 プライマー和集合では **0 箇所強制**（15 箇所に普遍禁止文字のみ） | 独立英語エビデンス検証で Real-K4 の全 43 プライマーは一致シャッフル範囲内（`+11.08` vs `[+8.30..+11.47]`, 植込み真 Gromark `+19.90`）であり、**K4 がこれらに該当する証拠はない**（[evidence/REPORT.md](../gromark_forced_plaintext/evidence/REPORT.md)） |
| **厳密排除済みモデル族（解 0 件）** | — | Direct 2×2 線形/アフィン Hill & Hill-CBC × 任意秘密番号付け（[published_matrix_followup/REPORT.md](../published_matrix_followup/REPORT.md)）、構造化文字表×古典 Gromark 1.98 億構成（[gromark_structured_recovery/REPORT.md](../gromark_structured_recovery/REPORT.md)）、Quagmire II 進行鍵・偶数周期 `p=2..14` × 任意 $26!$ 平文表（[east_parity_prior/REPORT.md](../east_parity_prior/REPORT.md)） |

---

## 2. 厳密パーサ検証・マスク区分・異群クロスチェック結果

スクリプト: [run_crosscheck.py](run_crosscheck.py)、検証済み JSON: [k4_recovery_crosscheck_summary.json](results/k4_recovery_crosscheck_summary.json)。

### 2.1 監査修正内容と収集候補（全 21 候補）
- **厳密プライマー解析（サイレントフォールバック廃止）**: カンマ区切り 4 桁（`9,9,0,3` -> `b10l4_9903` 等）、5 桁（`88254` 等）、および Base-12 複数桁（`10,8,3,2,9` -> `b12l5_10-8-3-2-9`）を含む全 17 件の Gromark 候補を厳密解析し、出典 JSON の `num_packings`・`forced_noncrib`・および 97 文字 `K4_CT` 再暗号化（`alpha_p`, `alpha_c` 保有全件）と **`assert` で完全一致検証済み**（重複する `(primer, best_pt)` は除去）。
- **強制マスク状態の明示区分**:
  - **Group A（古典 5 桁 Gromark: 10 候補）**・**Group B（代替 Gromark `B10L4` + `B12L5`: 7 候補）**: `EXACT_COMPUTED_AND_VERIFIED`（24 公開クリブ＋各候補の厳密強制非クリブ位置を全除外）。
  - **Group C（`h70_graph_exact`: 1 候補）**・**Group D（`h70_route_sandwich`: 1 候補）**・**Group E（`feedback_dial`: 2 候補）**: `UNCOMPUTED_PERMISSIVE_UPPER_BOUND`（論理強制マスク未計算・24 公開クリブのみ除外した緩いマスク）。緩いマスク下での一致 0 件は、真の非強制一致数に対する**有効な厳密上界（0 件）**である。

### 2.2 機構別 3 文字以上位置一致カウント（ペア非独立性を明記）

※ 複数ペアが同一候補を共有し、また Group A と Group B は Gromark 機構を共有するため、以下の 143 異群ペアを「統計的独立ペア」とは呼ばない。

| 比較層（全 143 異群候補ペア） | 比較ペア数 | 3 文字以上一致ペア数 | 詳細（1-based 座標） |
|---|---:|---:|---|
| **Gromark A vs Gromark B（同機構・異基数/長）** | `70` | `1` | `A_refined_top2_b10l5_88254` × `B_alt_b10l4_9903_deep`: 位置 `50..52` `"ETH"`（長さ 3） |
| **Gromark (A/B) vs 非 Gromark (C/D/E)（異機構・非 Gromark は緩マスク上界）** | `68` | **`0`** | 一致なし（上界 0） |
| **非 Gromark (C/D/E) 相互（異機構・緩マスク上界）** | `5` | **`0`** | 一致なし（上界 0） |
| **合計（異群ペア総数）** | `143` | `1`（長さ $\ge 4$ は **`0/143`**） | 唯一の 3 文字一致 `"ETH"` は高頻度英語 3-gram 断片のみ |

- **単一パイプライン記述参照（全異族一致帰無ではない）**: `gromark_plaintext_recovery` の `stage1_null_shuffles_12`（66 ペア）における 3 文字以上一致は `1 / 66`（`0.0152 / ペア`, 最大長 3）であった。これは単一パイプライン上の記述的参照値に留まり、Group C/D/E（シャッフル対照未提供）を含む全異族帰無分布ではない。
- **結論**: 異機構間では 3 文字以上一致が厳密に **`0 / 73`**、全体でも長さ 4 以上の一致が **`0 / 143`** であるため、ホールドアウト鍵検証による平文主張は行わず **棄権（`ABSTAIN`）** とする。

---

## 3. 再現コマンド

```powershell
$env:OMP_NUM_THREADS='1'
python experiments/k4_recovery_crosscheck/run_crosscheck.py
```
