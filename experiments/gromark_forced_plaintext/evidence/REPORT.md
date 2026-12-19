# Gromark 厳密シフト周辺化・正規化英語エビデンス検証レポート（`gromark_forced_plaintext/evidence`）

- **作成日時（検証済み JST）**: `2026-12-07 11:03:48 +09:00`
- **実計算時間（壁時計と分離記載、`max_workers=2`, `OMP_NUM_THREADS=1`）**:
  - 小アルファベット厳密オラクル（`A=4, N=6` 全 4,096 暗号文正規化 + `A=6, N=8` 全 518,400 対総当たり）＋独立第 2 英語 LM 構築: `0.28 s`
  - 事前凍結ベンチマーク（植込み 8 件［再列挙プライマー］+ K4 一致シャッフル 8 件 + Real-K4 2 独立 LM 全 43 プライマー）: **`618.13 s`**
- **作業ディレクトリ**: `experiments/gromark_forced_plaintext/evidence/`

---

## 1. エグゼクティブサマリー

SA やビームサーチによる「任意補完の英語最大化」を一切用いず、各生存プライマーの全有効連結成分シフト組 $\mathcal{S}_{\text{valid}}(k)$ を厳密に周辺化した **3 種の明示ラベル付き英語エビデンス推定量**を構築・オラクル検証・事前凍結し、植込み 8 件（公式 K4 クリブ位置 1-based `22..34, 64..74`、各暗号文からプライマーを再列挙）・K4 一致シャッフル 8 件・Real-K4（2 つの完全独立な英語言語モデル `LM_1`, `LM_2`）を同一設定で評価した。

主要な結論は以下の 4 点である。

1. **厳密分母証明と小アルファベット総当たりオラクル（誤差 `0.0`）**:
   - 全 $(p, c) \in S_A \times S_A$ 上の正規化周辺尤度は、有効成分シフト $\mathcal{S}_{\text{valid}}(k)$ と未出現文字補完 $(\pi_P^{\text{un}}, \pi_C^{\text{un}})$ により以下の厳密恒等式で与えられる：
     $$P(C \mid \text{cribs}, k) = \frac{A \cdot (A-|P_{\text{obs}}|)! \cdot (A-|C_{\text{obs}}|)!}{(A!)^2 \cdot P_{\text{LM}}(\text{cribs})} \sum_{s \in \mathcal{S}_{\text{valid}}(k)} \mathbb{E}_{\pi_P^{\text{un}}, \pi_C^{\text{un}}} \Big[ P_{\text{LM}}\big(P(C; s, \pi_P^{\text{un}}, \pi_C^{\text{un}}, k)\big) \Big]$$
   - `A=4, N=6` の全 `4,096` 暗号文上で和が厳密 **`1.000000000000`**、`A=6, N=8` の全 `(6!)^2 = 518,400` 対総当たりとの対数尤度誤差は **`0.0`** であった（[evidence_oracle_verification.json](results/evidence_oracle_verification.json)）。
2. **植込み 8 件 vs 一致シャッフル 8 件の識別性能（3 推定量の明確な分離）**:
   - **`EXACT_OBSERVED_SUBGRAPH_UNIGRAM`（観測文字部分グラフ厳密シフト周辺化、MC 分散 0）**:
     - **ROC-AUC = `1.0000`（完全分離）** — 植込み 8 件平均 **`+19.900 nats`**（真プライマーがブラインド上位 40 に入った 7 件は **`+17.82 .. +25.67 nats`**、入らなかった 1 件でも `+13.89`）に対し、一致シャッフル 8 件平均は **`+10.291 nats`**（範囲 **`+8.300 .. +11.470`**）。
     - **真プライマー 1 位的中率**: ブラインド上位 40 に真プライマーが入った 7 件中 **`6/7 (85.7%)`**（全体 `6/8`）で真プライマーを 1 位選択。
   - **`EXACT_UNBIASED_IS_FULL97`（全 97 文字正規化不偏重要度サンプリング、`n_is=2,000`）**:
     - **ROC-AUC = `0.8281`**、真プライマー 1 位的中 `5/7`（全体 `5/8`）。ただし $13! \times 12!$ の一様補完上では **`ESS ≈ 1.0–1.9`** と高分散であるため、単独での微細比較には不向きであることを ESS 指標で明示的に検出した。
   - **`RELAXED_HMM_PSEUDOLIKELIHOOD`（共有変数緩和 26 状態 HMM 疑似尤度）**:
     - **ROC-AUC = `0.0000`（逆転失敗）**。固定された文字位置が増えるほど $P_{\text{LM}}(p_i) < 1$ が掛かり、一様帰無 $26^{-n_{\text{pinned}}}$ で割らない未正規化疑似尤度は真の Gromark 暗号文をむしろ強く罰することをベンチマークで直接露呈した。これに伴い同疑似尤度からの未強制文字予測も較正不良（`ECE = 0.253`, 未強制確信度 $\ge 0.80$ 精度 `3/21`）であった。
3. **同一凍結設定での Real-K4 検証（2 つの完全独立英語 LM で完全一致する陰性結果）**:
   - 完全分離識別器（`AUC = 1.000`）である `EXACT_OBSERVED_SUBGRAPH_UNIGRAM` において、Real-K4 の全 43 プライマー最高値（`b10 22856`）は：
     - **`LM_1`（8 著者訓練）**: **`+11.081 nats`**
     - **`LM_2`（独立 12 著者訓練）**: **`+11.129 nats`**
   - 両独立 LM は `0.05 nats` 以内で一致し、**Real-K4 は一致 K4 シャッフル 8 件の分布 `[+8.300 .. +11.470]`（中央値 `+10.332`）の完全に内部**に位置し、真の植込み Gromark 暗号（`+17.82 .. +25.67`）より **`7〜15 nats` 低い**。正規化全 97 文字 IS 推定でも Real-K4（`-115.95`）はシャッフル中央値（`-117.04`）と一致した。
4. **帰結**: 独立した正規化・厳密シフト周辺化英語エビデンスは、植込み Gromark 暗号に対して `AUC = 1.000`・真プライマー `6/7` 1 位的中という強い識別力を実証した上で、**Real-K4 には全 43 生存プライマー（10 進 39 + 8 進 4）のいずれからも一致シャッフルを超える英語的証拠が存在しない**ことを 2 つの独立 LM で確認した（なお、分岐予測文字は K4 平文として一切主張しない）。

---

## 2. 植込み 8 件・一致シャッフル 8 件・Real-K4（`LM_1` / `LM_2`）比較表

詳細 JSON: [gromark_evidence_benchmark.json](results/gromark_evidence_benchmark.json)、事前凍結: [protocol_frozen.json](protocol_frozen.json)。

| 評価対象 | `EXACT_OBSERVED_SUBGRAPH_UNIGRAM` (`obs_uni_bf` [nats], 厳密・分散 0) | `EXACT_UNBIASED_IS_FULL97` (`is_full97_bi_bf` [nats], ESS) | `RELAXED_HMM_PSEUDOLIKELIHOOD`（未正規化疑似尤度：失敗対照） |
|---|---:|---:|---:|
| **植込み真 Gromark 8 件（再列挙）** | 平均 **`+19.900`**（真有 7 件: `+17.82..+25.67`、1 位 `6/7`） | 平均 `-105.825`（ESS `1.0–1.9`, 1 位 `5/7`） | 平均 `-96.079`（分母欠如により逆転） |
| **一致 K4 非クリブシャッフル 8 件** | 平均 **`+10.291`**（範囲 `+8.300..+11.470`, 中央値 `+10.332`） | 平均 `-117.681`（範囲 `-126.23..-108.02`） | 平均 `-59.333`（範囲 `-60.45..-58.25`） |
| **植込み vs シャッフル ROC-AUC** | **`1.0000`** | `0.8281` | `0.0000`（未正規化バイアス） |
| **Real-K4（`LM_1`, 8 著者）** | **`+11.081`**（`b10 22856`、シャッフル範囲内） | `-115.948`（`b8 00537`, ESS `1.0`） | `-57.909`（`b10 20173`） |
| **Real-K4（`LM_2`, 独立 12 著者）** | **`+11.129`**（`b10 22856`、シャッフル範囲内） | `-105.552`（`b10 70173`, ESS `1.0`） | `-58.043`（`b10 20173`） |

※ 座標表記注記：公式クリブ位置は 1-based で `22..34`（`EASTNORTHEAST`）および `64..74`（`BERLINCLOCK`）である。`gromark_evidence_benchmark.json` 内の診断用高確信度分岐出力もすべて 1-based 座標（`pos_1based`）で記録しており、いずれも K4 平文の主張ではない。

---

## 3. 再現コマンド

```powershell
$env:OMP_NUM_THREADS='1'
python experiments/gromark_forced_plaintext/evidence/gromark_evidence_engine.py
python experiments/gromark_forced_plaintext/evidence/run_gromark_evidence_benchmark.py
```

- エンジン・オラクル: [gromark_evidence_engine.py](gromark_evidence_engine.py) / [evidence_oracle_verification.json](results/evidence_oracle_verification.json)
- 事前凍結・ベンチマーク: [protocol_frozen.json](protocol_frozen.json) / [run_gromark_evidence_benchmark.py](run_gromark_evidence_benchmark.py) / [gromark_evidence_benchmark.json](results/gromark_evidence_benchmark.json)
