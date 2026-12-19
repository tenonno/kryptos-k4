# 一次資料 Running Key に対する 1〜2文字誤り・脱落許容 厳密検証（H115）

- **新たに読めた K4 の文字：0字**（位置：なし、成立に必要な仮定：該当なし）
- **結論：証明した範囲で解なし（`exact`）。** 既検証の一次資料コーパス全 **43 テキスト**（延べ **3,180,489 文字**・**3,176,361 窓**：彫刻文字列7系統・K0モールス5変種・ベルリン関連文書7本・カーター＆Mace発掘日誌14本・カーター第2/3巻10ファイル）の全窓について、標準表/KRYPTOS表・3演算・定数シフト・92位置対応のもとで、**任意位置の 1〜2文字誤り（22/24 以上一致）**、**ブロック間の 1〜2文字脱落/挿入ずれ（$\Delta \in \{-2,-1,+1,+2\}$、1字誤り併用含む）**、および **ブロック内1字脱落/挿入（順・逆方向、全分割点）** を厳密検査した結果、該当窓はすべて **0件** だった。
- 仕様と根拠：[SPEC.md](SPEC.md)、[sculpture_text_rk/REPORT.md](../sculpture_text_rk/REPORT.md)、[berlin_docs_rk/REPORT.md](../berlin_docs_rk/REPORT.md)、[carter_journals_rk/REPORT.md](../carter_journals_rk/REPORT.md)、[carter_vol23_rk/REPORT.md](../carter_vol23_rk/REPORT.md)、[k0_morse_exact/REPORT.md](../k0_morse_exact/REPORT.md)。

## 結果サマリー

| コーパス群 | テキスト数 | 合計文字数 | K4 (22/24以上) | K4 (脱落/挿入) | シャッフル対照 (各20本) |
|---|---:|---:|---:|---:|---|
| 彫刻文字列 (`sculpture`) | 7 | 6,733 | **0** | **0** | 0 / 140本 |
| K0 モールス符号 (`k0_morse`) | 5 | 976 | **0** | **0** | 0 / 100本 |
| ベルリン関連文書 (`berlin_docs`) | 7 | 24,651 | **0** | **0** | 0 / 140本 |
| カーター＆Mace 発掘日誌 (`carter_journals`) | 14 | 195,378 | **0** | **0** | 0 / 280本 |
| カーター第2・3巻 (`carter_vol23`, clean+raw) | 10 | 2,952,751 | **0** | **0** | 0 / 200本 |
| **合計** | **43** | **3,180,489** | **0** | **0** | **0 / 860本** |

- **盲検陽性対照**: **12 / 12（100% 回収）**（2文字置換 22/24 × 4件、ブロック間ずれ $\Delta=\pm 1,\pm 2$ × 4件、ブロック内1字脱落/挿入 × 4件）。
- **シャッフル陰性対照**: 43テキスト × 20本 ＝ 延べ **860本** すべてで 0件。

## 再現手順

ビルド出力（`solver_rs/target/`）および `%TEMP%` 以下の外部コーパスキャッシュはコミットしていない。以下で全結果（[results.json](results.json)）を再生成できる（12スレッド、所要約6分）。

```powershell
python experiments/berlin_docs_rk/prepare_corpus.py
python experiments/carter_journals_rk/prepare_corpus.py
python experiments/carter_vol23_rk/prepare_corpus.py
cargo build --release --manifest-path experiments/rk_error_tolerant_exact/solver_rs/Cargo.toml
$env:PYTHONPATH="."
python experiments/rk_error_tolerant_exact/run_experiment.py
```
