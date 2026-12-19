# K4 広幅 `trans_then_rk` ルートの推論的不確実性 vs 数値的不確実性の分離検証レポート（`route_resolution`）

- **実施日時**: 2026-12-07 09:29–10:18 JST（実測計算時間: AISオラクル・被覆率検証 `6.45 s` + Stage 1 30モデル独立クロスチェック `251.90 s` + Stage 2 最難関4マップブラインド検出力 `1,978.61 s` + Stage 3 最難関4マップ実K4全32モデル監査 `236.47 s` = 計 `2,473.43 s`（約41分13秒）、スレッド上限 `<= 2`）
- **ディレクトリ範囲**: `experiments/running_key_followup/route_resolution/` のみ（既存ディレクトリ無変更、外部公開なし）
- **K4 データの位置付け**: 実 K4 の既報走査は既知であり、本検証は新規ブラインド発見ではなく反復診断・数値解決監査である。再順位付け後のモデルへ旧実験の p 値を流用しない。また min-fill 誘導幅は構成的上界であり最小木幅の証明ではない。
- **結論（Executive Verdict）— 3要因の明確な分離**:
  1. **旧未解決25モデルの原因は「推定器劣化（Spatial SMC の高幅閉路での粒子崩壊・最大 `-8.35 bits` の下方バイアス）」**: 平文鎖の厳密 FFBS 初期化＋系統リサンプリング付き焼きなまし重点サンプリング（**Tempered-AIS**）という独立構造の推定器により、**25/25 件すべてが `MCSE 0.04–0.21 bits`, `min_ESS 92–176`, `max_weight_share <= 0.05` で数値的に完全解決**した（対照の高予算 Spatial SMC `Np=2048` は `11/25` のみ解決）。全25件の最高スコア `-506.33` は比較上位5件の最上位 `-492.81` を `13.5 bits` 下回り、**順位逆転は皆無**であった。
  2. **最難関4マップ（`w_ub = 14..16`）の旧 `0/8` 検出も「本質的情報不足」ではなく「推定器劣化」が主因**: Tempered-AIS を用いて未知10作品から `N = 80` 埋込陽性（各マップ20件）＋ `40` マッチシャッフル＋ `40` 周期鍵代替を評価した結果、**オラクル（`M=1`）検出力 `100.0% (AUC = 1.0000)`**、**ブラインド `M=32` 探索 `q95` 連言検出力 `91.2% (73/80, AUC = 0.9781, モデル正答率 88.7%)`**、**等事前ベイズ混合 `AUC = 0.9756`** を達成した。ホールドアウト `ENE` 予測 `log-loss` は 10作品クラスタ 95% CI で **オラクル `2.744 [2.604, 2.921] b/c`、探索 `2.806 [2.623, 3.028] b/c`（選択ペナルティ `+0.062 b/c` のみ）、シャッフル `5.512 b/c`** であり、異種ジャンル劣化もなかった（`CONFIRM_EN_UNLIKE` 正答率 `96.9%`）。
  3. **実 K4 最難関4マップ全32モデルの Tempered-AIS 監査（`32/32` 完全解決）**: 高検出力（`91.2%`）の同一推定器で全32モデルを解決した結果、最上位 `k3_plain_window/first97/fwd|trans_then_rk|fwd KRY/var` は **`BC = -500.55`（`MCSE = 0.103`, `p_rank = 0.7805`）**、**`ENE | C, BC = -54.96 ± 0.13`（`4.228 b/c`, `p_holdout = 0.1220`）**、**ベイズ混合 `-504.84`（`p_mix = 0.8293`）** であり、**数値的不確実性を解消した上での統計的非検出**が確定した（検出力が十分高いため Stage 3 の追加クリブ曲線は不要と判断した）。

---

## 1. 独立推定器（Tempered-AIS）の検証・予算倍増・名目 CI 被覆率

[ais_estimator.py](ais_estimator.py) / [test_ais_oracle.py](test_ais_oracle.py) / [ais_oracle_verification.json](ais_oracle_verification.json):
- **アルゴリズムの独立性**: Spatial SMC（1変数ずつ空間成長）とは完全に独立し、全97変数を平文マルコフ鎖 $P_0(X \mid X_{\text{clamps}})$ の厳密 FFBS で同時初期化し、鍵鎖 $[F_K(X)]^\beta$ を $\beta_k = (k/K)^{1.5}$ で焼きなましつつ厳密 Gibbs 掃引＋系統リサンプリングを行う。
- **幅 $w \ge 4$ 小規模トイ厳密 VE オラクル（$A=3, N=12$, 真値 `-21.17924`）での予算倍増収束**:
  - Tempered-AIS (`(K, Np) = (16,128) → (32,256) → (64,512)`): 誤差 **`0.0113 → 0.0092 → 0.00095 bits`**。
  - 対照 Spatial SMC (`Np = 128 → 256 → 512`): 誤差 `0.0109 → 0.0030 → 0.0322 bits`。
- **20個のランダム正規化推論オラクル（$A=3, N=10$）での名目 95% CI 被覆率**: Tempered-AIS **`18/20 (90%)`**、Spatial SMC **`20/20 (100%)`**。
- **97文字厳密 `w <= 2` ルート 3件での対厳密 VE クロスチェック（`Np=256, K=32, R=4`）**:
  - 誤差 **`0.034–0.216 bits`**、`MCSE 0.043–0.211 bits`、`min_ESS 72.7–98.7`、`max_weight_share 0.060–0.069`（`3/3` 解決）。

---

## 2. Stage 1: 未解決25件＋比較上位5件の独立クロスチェック（実 K4）

[protocol_frozen.json](protocol_frozen.json) 凍結後に [stage1_resolve_25_and_compare.py](stage1_resolve_25_and_compare.py) を実行（[stage1_resolve_30_results.json](stage1_resolve_30_results.json)、Tempered-AIS `Np=512, K=32, R=6` vs Spatial SMC `Np=2048, R=6`）。

- **解決率**: 未解決25件中 **Tempered-AIS `25/25` 解決**（`MCSE 0.040–0.210 bits`, `log_bias_gap 0.007–0.076 bits`, `min_ESS 92–176`, `worst_share <= 0.048`） vs **Spatial SMC `2048` は `11/25` のみ解決**。
- **推定器間乖離**: 全30件の中央値 `|AIS - SMC| = 0.415 bits`、最大 **`+8.347 bits`**（`w<=14 k3_plain_window/last97/fwd|rev KRY/neg_beau`: AIS `-511.81 (ESS=163)` vs SMC `-520.16 (ESS=51.8)` — Spatial SMC の典型的な下方ログバイアス崩壊を実証）。
- **代表行抜粋（比較上位 vs 未解決最上位、誤差伝播付き `ENE | C, BC`）**:

| 区分 | 幅上界 | ルート・変種 | AIS `BC` (`MCSE`, `ESS`) | SMC2048 `BC` (`MCSE`, `ESS`) | AIS `ENE \| C, BC` ± 伝播 SE |
|---|---:|---|---:|---:|---:|
| 比較 #1 | `w<=8` | `k3_plain_window/last97/inv\|fwd STD/var` | **`-492.81`** (`0.082`, `167`) | `-494.01` (`0.665`, `166`) | `-95.77 ± 0.12` |
| 比較 #2 | `w<=5` | `k3_cipher_window/first97/inv\|fwd KRY/beau` | `-497.07` (`0.110`, `176`) | `-497.01` (`0.395`, `195`) | `-70.36 ± 0.13` |
| 未解決最上位 | `w<=14` | `k3_plain_window/last97/fwd\|fwd KRY/var` | **`-506.33`** (`0.157`, `152`) | `-506.47` (`1.864`, `30`) | `-51.83 ± 0.19` |
| 未解決 #2 | `w<=16` | `k3_plain_window/first97/fwd\|fwd KRY/neg_beau` | `-507.51` (`0.103`, `92`) | `-509.92` (`1.458`, `7`) | `-89.59 ± 0.14` |
| 最大乖離行 | `w<=14` | `k3_plain_window/last97/fwd\|rev KRY/neg_beau` | `-511.81` (`0.127`, `163`) | `-520.16` (`0.875`, `52`) | `-97.18 ± 0.17` |

---

## 3. Stage 2 & Stage 3: 最難関4マップ（`w_ub = 14..16`）のブラインド検出力・作品クラスタ CI・実 K4 全32モデル監査

[stage2_hard4_blind_power_results.json](stage2_hard4_blind_power_results.json)（分母: 陽性 `80` = 4マップ×20件 [`POWER_EN` 6作品 48件 + `CONFIRM_EN_UNLIKE` 4作品 32件]、シャッフル `40` [`20`較正 + `20`評価]、周期代替 `40`）：

| 評価レジーム（対 K4 シャッフル `N=40`） | `BC AUC` | `ENE AUC` | `q95` 連言 TPR (`/80`) | 評価シャッフル通過 (`/20`) | `ENE log-loss` (10作品95% CI) |
|---|---:|---:|---:|---:|---|
| オラクル（`M=1`, 真ルート・表・符号既知） | **`1.0000`** | **`0.9950`** | **`100.0% (80/80)`** | `0/20` (LOO `0/20`) | **`2.744 [2.604, 2.921] b/c`** |
| ブラインド `BC` 探索（`M=32`） | **`0.9781`** | **`0.9859`** | **`91.2% (73/80)`** | `0/20` (LOO `1/20`) | **`2.806 [2.623, 3.028] b/c`** |
| 等事前ベイズ混合（`M=32`） | **`0.9756`** | — | — | — | — |
| 対 8文字周期英単語代替（同一4マップ, `N=40`） | `0.7181` (混合 `0.7103`) | `0.692` 相当 | — | — | シャッフル `ENE ll = 5.512 b/c` |

- **4マップ別内訳（各 `n=20`）**: 4マップすべてでオラクル `BC AUC = 1.0000`、ブラインド `M=32` 探索 `BC AUC = 0.9625–1.0000`、モデル正答率 **`85.0%–90.0%`**。
- **ジャンル別内訳**: `POWER_EN`（6小説・随筆, `n=48`）正答率 `83.3%`, `ENE ll = 2.910 [2.626, 3.225] b/c`；`CONFIRM_EN_UNLIKE`（4ノンフィクション, `n=32`）正答率 **`96.9%`**, `ENE ll = 2.649 [2.549, 2.750] b/c`（ジャンル不一致による検出力劣化なし）。
- **既報 `sparse_routes` McNemar 検定の独立性注記**: 前報告の McNemar 検定（`w<=2: p=1e-6`, `wide: p=4e-5 / 0.0041`）は**パッセージ単位の独立性を仮定した条件付き有意確率**である。本検証の10作品クラスタ・ブートストラップでは、選択ペナルティ（探索 − オラクル `ENE log-loss`）が全10作品を通じて小さく安定（平均 `+0.062 b/c`）であることを確認した。
- **実 K4 最難関4マップ全32モデル Tempered-AIS 監査**（[stage3_hard4_k4_ais_results.json](stage3_hard4_k4_ais_results.json)）:
  - 解決数: **`BC 32/32`, `Joint 32/32` 完全解決**。
  - 最上位: `k3_plain_window/first97/fwd|trans_then_rk|fwd KRY/var`、`BC = -500.55`（`MCSE = 0.103`, `p_rank = 0.7805`）、`ENE | C, BC = -54.96 ± 0.13`（`4.228 b/c`, `p_holdout = 0.1220`）、ベイズ混合 `BC = -504.84`（`p_mix = 0.8293`）→ **統計的非検出**。

---

## 4. 再現コマンドと限界

```powershell
python experiments/running_key_followup/route_resolution/test_ais_oracle.py
python experiments/running_key_followup/route_resolution/stage1_resolve_25_and_compare.py
python experiments/running_key_followup/route_resolution/stage2_hard4_blind_power.py
python experiments/running_key_followup/route_resolution/stage3_hard4_k4_ais_audit.py
```

- **限界**: (1) Stage 2 のシャッフル較正分母は `N = 40`（`20`較正 + `20`評価）であり、`q99` ではなく `q95` 連言ゲートと `AUC`・10作品クラスタ CI を主評価とした。(2) 本検証は Order-1 非局所2言語連鎖を対象としており、周期英単語代替との識別（`AUC = 0.718`）には周期一致指数検査の併用が必要である。(3) 実 K4 の結果は高検出力・数値解決済みのもとでの**統計的非検出**であり、数学的除外ではない。
