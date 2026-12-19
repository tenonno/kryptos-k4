# Bean 生存 Gromark プライマー（10 進 39 件・8 進 4 件）からの K4 平文復元検証レポート（`gromark_plaintext_recovery`）

- **全プライマー厳密全単射監査**: [enumerate_primers.py](enumerate_primers.py) → [primers_exact_audit.json](primers_exact_audit.json)
- **分離英語 4-gram 言語モデル（14 書籍訓練・`pg120`/`pg36` 完全保留）**: [build_quadgrams.py](build_quadgrams.py) → [quadgram_manifest.json](quadgram_manifest.json)
- **Rust 24 クリブ厳密固定 SA 復元ソルバ**: [solver_rs/src/main.rs](solver_rs/src/main.rs)
- **ブラインド植込み検証・K4 全 43 プライマー復元・深掘り結果**: [run_recovery_campaign.py](run_recovery_campaign.py) → [recovery_results.json](recovery_results.json)
- **計算制約**: 最大 2 スレッド厳守（`--threads 2`, `cargo build -j 2`）。

---

## 1. 結論（Executive Summary）

**Bean (2021) の 10 進 5 桁生存プライマー全 39 件および 8 進 5 桁生存プライマー全 4 件（計 43 プライマー）に対し、まず 24 クリブ完全一致を満たす実在全単射 $(A_P, A_C) \in S_{26} \times S_{26}$ の存在性を厳密判定したうえで、24 クリブ二部グラフ連結成分を厳密固定した 2 スレッド Rust 焼鈍法（4-gram 英語スコア、8〜16 シード）で未知 73 文字の平文復元を試みた結果、全 43 プライマーのいずれからも解読可能な英語平文およびシード間安定解は得られなかった（最高スコア `-1153.03`［`b10 88254`、シード間一致 `17/73` で不安定］、真の英語平文水準 `-932.6` と大きく乖離）。**

1. **既存リポジトリとの非重複確認**: `H07`・`H53`・`frontier4`・`cycle21_exact_gromark_prog.rs` はいずれも `STD` / `KRYPTOS` または 60 キーワード固定表のみを扱っており、**2 つの未知全単射 $(A_P, A_C) \in S_{26}\times S_{26}$ を同時に制約・最適化する Bean 型 Gromark 平文復元**は未実施であった。
2. **厳密全単射化による追加排除の有無（Stage 0）**:
   - 10 進 5 桁全 `99,999` 非零プライマーを独立再列挙した結果、Bean の 21 不等式＋1 等式（$k_{27}=k_{65}$）を通過したのは厳密に **`1,040` 件**、さらに 24 クリブ二部差分グラフ $c(C_i) - p(P_i) \equiv k_i \pmod{26}$ の閉路整合性・成分内単射性・成分間非交差パッキングを満たす $(A_P, A_C) \in S_{26}\times S_{26}$ が実在するのは厳密に **`39` 件**（`98800` Blackman IoC `0.06251`、`26717`/`84393` を含む）であり、**実在置換への拡張によって追加排除されるプライマーは 0 件**であった（27 頂点が常にサイズ `[9, 7, 4, 4, 3]` の 5 連結成分に分かれ $\mathbb{Z}/26\mathbb{Z}$ へ非交差配置可能）。
   - 8 進 5 桁全 `32,767` 非零プライマーも同様で、厳密全単射生存は **`4` 件**（`00351`, `00537`, `40311`, `40577`；Bean 論文記載の 4 件と完全一致）。
3. **分離自然英語 16 件のブラインド植込み検証 vs シャッフル帰無 12 件（Stage 1）**:
   - 訓練 14 書籍（9,068,059 字）から完全に分離した保留書籍（`pg120`, `pg36`）の自然英語 97 文字平文 16 件を Gromark 暗号化し、24 クリブと暗号文のみから 8 シード×50 万ステップで復元した：
     - **真の英語平文スコア平均**: **`-932.60`**（`-9.92` nats/4-gram）。
     - **植込み 16 件の復元結果**: 平均スコア `-1093.97`（範囲 `-1212.6 .. -917.4`）、**未知 73 文字の平均厳密復元 `39.6 / 73`（`54.3%`、範囲 `23 .. 73 / 73`）**。うち **4/16 件（`25%`）が `61–73 / 73`（`83.6%–100.0%`、スコア `-917.4 .. -944.3`）の完全／ほぼ完全復元**を達成した一方、残り 12/16 件は局所解に留まり部分復元（`23–44 / 73`）となった。
     - **K4 非クリブ 73 文字シャッフル帰無 12 件**: 平均スコア `-1263.06`（範囲 `-1333.8 .. -1199.1`、最大 `-1199.14`）、上位 2 シード一致平均 `31.8 / 73`。
4. **K4 全 43 プライマー復元 ＆ 深掘り結果（Stage 2 & 3）**:
   - 全 43 プライマー（8 シード×50 万ステップ）および上位 6 件＋Bean 主要 5 件の計 11 プライマー（16 シード×100 万ステップ）のすべてで、復元平文と $(A_P, A_C)$ から **97 文字 K4 暗号文の厳密再生成（`assert`）**を確認した。
   - **最高スコアは `b10 88254` の `-1153.03`**（上位 2 シード一致わずか `17/73` で不安定、出力は擬似英語断片の羅列 `LYACKTONGHAMLNTEMANOV...`）。Bean の最高 IoC プライマー `98800` は `-1177.67`（一致 `29/73`）、`84393` は `-1219.80`、`26717` は `-1224.81`、8 進 `00351` は `-1227.55`、`00537` は `-1270.98` であり、**いずれも自然英語水準（`~ -933`）から 220 nats 以上離れ、シード間で不安定な非意味文字列**に終わった。

---

## 2. 厳密結果一覧（[primers_exact_audit.json](primers_exact_audit.json) / [recovery_results.json](recovery_results.json)）

### 2.1 Stage 0：プライマー全列挙・二部グラフ厳密全単射監査

| 基数 | 非零プライマー総数 | Bean 21 不等式＋1 等式通過 | 閉路矛盾 | 成分内 C 衝突 | 成分内 P 衝突 | 成分間パッキング不能 | **厳密全単射生存数** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Base 10（5 桁） | 99,999 | 1,040 | 429 | 361 | 211 | 0 | **39** |
| Base 8（5 桁） | 32,767 | 100 | 23 | 41 | 32 | 0 | **4** (`00351`, `00537`, `40311`, `40577`) |

### 2.2 Stage 1：ブラインド植込み自然英語 16 件 vs シャッフル帰無 12 件

| 評価群 | 件数 | 真平文スコア平均 | 復元スコア平均（範囲） | 未知 73 字厳密一致平均（範囲） | 上位 2 シード一致 (/73) |
|---|---:|---:|---|---:|---:|
| **植込み自然英語（保留 `pg120`/`pg36`）** | 16 | `-932.60` | `-1093.97` (`-1212.6 .. -917.4`) | **`39.6 / 73`** (`23 .. 73`; $\ge 61/73$ が 4/16 件) | `49.9 / 73` |
| **K4 非クリブシャッフル帰無** | 12 | — | `-1263.06` (`-1333.8 .. -1199.1`) | — | `31.8 / 73` |

### 2.3 Stage 3：K4 深掘り結果（16 シード × 100 万ステップ、全件 97 字再暗号化検証済）

| 基数・プライマー | 最高 4-gram スコア | 1 箇所平均 (nats) | 上位 2 シード一致 (/73) | 判定 | 最良復元文字列（先頭 21 字 / 中央 29 字 / 末尾 23 字） |
|---|---:|---:|---:|---|---|
| `b10 88254`（全体 1 位） | `-1153.03` | `-12.266` | `17 / 73` | 不安定・非英語 | `LYACKTONGHAMLNTEMANOV` / `SIXTUPSIFCHEKONATEAMIIHATBAOL` / `LEADJUWHILDEHWHOTUMATIV` |
| `b10 98800`（Bean 最高 IoC） | `-1177.67` | `-12.528` | `29 / 73` | 不安定・非英語 | `MAMTRHUNDSENAUSOCLPPL` / `HINOOUGOUSTULDOHMANAYTENDWALI` / `MYTHDIFGREWRURYLURCKMUT` |
| `b10 40909` | `-1182.84` | `-12.583` | `35 / 73` | 不安定・非英語 | `AAKXMAYCQUEASSKEINSRU` / `AVAELOABOOKELYASHUUDWAITPHYOF` / `EDWEGLEMAXITWHAWLEGISNY` |
| `b10 60319` | `-1187.68` | `-12.635` | `41 / 73` | 不安定・非英語 | `ANYYRARYBORUPJYYZPWNL` / `THSEXNDSLIGHBUTPSKAFFIMPENTIM` / `EHEDUCEAREOBYCOVOICHWOU` |
| `b10 84393`（Bean ゼロなし対） | `-1219.80` | `-12.977` | `23 / 73` | 不安定・非英語 | `URYIKKSKYSURRIFMONGCH` / `STWILSPALTTAOLERLUAQRDGROEDEM` / `IGUELSOUITYMAKSRKJIMAYU` |
| `b10 26717`（Bean ゼロなし対） | `-1224.81` | `-13.030` | `27 / 73` | 不安定・非英語 | `XRDDARERSUMRRDYMONGCP` / `JUDIHSSWLTHAMLYIHTALTYFIREYEM` / `LFZPLEOTHISAAAUTHPOMEBE` |
| `b8 00351`（Bean 8 進） | `-1227.55` | `-13.059` | `26 / 73` | 不安定・非英語 | `EMASHEVEBEGWAMPPIXNIR` / `WNGONMUNTTHOMURDUSKWJQLSPIPON` / `FWHYLTDISBLYAVEFTFROZTT` |
| `b8 00537`（Bean 8 進） | `-1270.98` | `-13.521` | `27 / 73` | 不安定・非英語 | `REASGRWRLBUDSDYMHTNIC` / `ANKONDUNTTHMDBCXURKDIMIDWHYON` / `VJAWLYFINLIMAPBOLOFMILT` |

---

## 3. 解釈上の限界と再現コマンド

- **率直な検出力限界の明記**: Stage 1 のブラインド植込み検証で示した通り、2 つの完全未知全単射 $(A_P, A_C) \in S_{26}\times S_{26}$ に対する 8 シード×50 万ステップ SA の完全／近傍復元率（$\ge 61/73$）は **`4 / 16`（25%）**であり、12/16 件は局所解に留まった。したがって、本実験は「全 43 プライマーから直接可読な K4 平文を復元できなかった」という実証結果を与えるが、**任意 $S_{26}\times S_{26}$ 上の Gromark の数学的不可能性を証明するものではない**（とくに 5 連結成分の配置と 25 個の自由文字の組合せ空間は広大であり、より高次の語彙モデル・並列焼き戻し・キーワード構造表への限定探索が別系統の余地として残る）。

```powershell
python experiments/gromark_plaintext_recovery/enumerate_primers.py
python experiments/gromark_plaintext_recovery/build_quadgrams.py
cargo build --release -j 2 --manifest-path experiments/gromark_plaintext_recovery/solver_rs/Cargo.toml
python experiments/gromark_plaintext_recovery/run_recovery_campaign.py
```
