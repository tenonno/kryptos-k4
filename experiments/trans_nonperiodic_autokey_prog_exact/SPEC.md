# H295 事前仕様書（SPEC）：転置（105,982経路バンク ＋ 広幅縦列 `w = 9..14` 全 $w!$ 正逆）× 非周期換字（進行鍵 Progressive Key・自己鍵 PT/CT-Autokey）厳密検証

## 1. 目的と既存検証との差分

先行実験 `H38`（`experiments/h38_rust_trans_nonper/src/main.rs`）では、転置と非周期多表換字（進行鍵 Progressive Key および自己鍵 PT/CT-Autokey）の結合を検証したが、全ファミリーとも焼きなまし（`heuristic_search`）にとどまっていた。その後 `H106` で単一縦列 `w = 2..14`（順向き `fwd`）× Autokey の一部が検証されたものの、以下の広大な領域が未閉鎖のまま残されていた：

1. 非縦列転置群（AMSCO, Myszkowski, K3二重回転, 物理24, Rail Fence, 渦巻, 対角, 蛇行 等を含む **105,982 経路転置バンク**）× **進行鍵（Progressive Key）** および **自己鍵（PT-Autokey / CT-Autokey）** の全数厳密検証。
2. `H38 Family B`（広幅単一縦列 `w = 9..14`、最大 $14! = 87,178,291,200$ 順列 × 進行鍵 `p = 1..12, delta = 1..25`）：`H38` では片向き `fwd` のみに対し 1設定あたり 4,500〜8,000 ステップの SA（被覆率 $< 10^{-7}$）しか実行されておらず、逆向き縦列転置 `inv` も未検査であった。
3. 広幅単一縦列 `w = 9..14` の **逆向き転置 `inv`** × `Trans → Sub` 自己鍵（`PT-Autokey` / `CT-Autokey` `L = 1..12`）。

本実験（`H295`）では、進行鍵の確定シフト減算による周期剰余制約への帰着、および `PT-Autokey` の閉形式交互符号展開（`Vig`: $X_i = u_0[i] + (-1)^{1+\lfloor i/L\rfloor} k_{i \bmod L}$、`Beau`/`Var`: $X_i = u_0[i] + k_{i \bmod L}$）と重クリブ優先縦列オフセット配置CSPを組み合わせ、上記3領域すべてを **打ち切りなしの数学的厳密検証（偽陰性ゼロ）** で閉鎖する。

### 検証する3つの厳密パート

1. **Part A：105,982 経路転置バンク × 進行鍵（Progressive Key 2種：`p = 1..15, delta = 1..25`、全 $26^p$ 初期鍵）**
   - **A1（ブロック進行鍵 `BlockProg`、`H38` 準拠）**：$K_i = (K_{i \bmod p} + \delta \lfloor i/p \rfloor) \bmod 26$。
   - **A2（線形進行鍵 `LinearProg`）**：$K_i = (K_{i \bmod p} + \delta \cdot i) \bmod 26$。
   - 両適用順（`Sub → Trans`, `Trans → Sub`）× `{STD, KRYPTOS}` × `{Vig, Beau, Var}` ＋ 片側ホールドアウトトラック（`BlockProg` `p = 1..4, delta = 1..25`：`BC` 11字のみで選択 → 未知73字 `unk_ll` で順位付け → `ENE` 13字を保留採点）。
2. **Part B：105,982 経路転置バンク × 自己鍵（`PT-Autokey` & `CT-Autokey`、任意未知プライマー長 `L = 1..15` 全 $26^L$ プライマー）**
   - **B1（`PT-Autokey`）**：換字入力フィードバック（`L = 1..15`、最大 $26^{15} \approx 1.68 \times 10^{21}$ プライマー）× 両順 × `{STD, KRYPTOS}` × `{Vig, Beau, Var}`。
   - **B2（`CT-Autokey`）**：換字出力フィードバック（`L = 1..15`、全 $26^L$ プライマー）× 両順 × `{STD, KRYPTOS}` × `{Vig, Beau, Var}`。
3. **Part C：広幅単一縦列転置（`w = 9..14` 全 $w!$ 順列、最大 $14! = 87,178,291,200$ 通り × 両転置向き `fwd`, `inv`）× 進行鍵・自己鍵**
   - **C1（`H38 Family B` 完全閉鎖）**：`w = 9..14` 全 $w!$ × `{fwd, inv}` × 両順（`Sub → Trans`, `Trans → Sub`）× `{STD, KRYPTOS}` × `{Vig, Beau, Var}` × ブロック進行鍵 `BlockProg`（`p = 1..12, delta = 1..25`、全 $26^p$ 初期鍵）。（`w = 2..8` 正逆は Part A 内で `p = 1..15` まで全数網羅済み。）
   - **C2（広幅縦列 `Trans → Sub` 自己鍵）**：`w = 9..14` 全 $w!$ × `{fwd, inv}` × `Trans → Sub` × `{STD, KRYPTOS}` × `{Vig, Beau, Var}` × `PT-Autokey` & `CT-Autokey`（`L = 1..12`、全 $26^L$ 任意プライマー）。

## 2. 新しく予測できる未知文字の位置

- **両公開語24字トラック（全3パート）**：整合解が存在すれば未知73字（1始まり `1..21`, `35..63`, `75..97`）を復号し、凍結バイグラム対数尤度 `unk_ll` でシャッフル対照と比較する。
- **片側ホールドアウト予測トラック（Part A1 `BlockProg` `p = 1..4, delta = 1..25`）**：
  - **鍵・モデル選択**：`BERLINCLOCK`（1始まり `64..74`、11字）のみ。
  - **順位付け**：未知73字上の凍結バイグラム対数尤度 `unk_ll` のみ。
  - **保留採点**：`EASTNORTHEAST`（1始まり `22..34`、13字）。選抜・同点処理には一切使用しない。

## 3. 対照実験と判定基準

1. **小規模総当たりオラクル（実行時 `assert`）**：ミニチュア長 $N = 19$、幅 $w = 5$ 縦列転置（全 $5! = 120$ 順列 × 両向き `fwd`, `inv`）× `{STD}` × `{Vig, Beau, Var}` × `{Sub → Trans, Trans → Sub}` について、`BlockProg (p=2, delta=7)`・`LinearProg (p=2, delta=5)`・`PT-Autokey (L=2)`・`CT-Autokey (L=2)`（全 $26^2 = 676$ 初期鍵/プライマー）の直接総当たり解集合と高速厳密ソルバー解集合が **全条件完全一致** することを実行時検証する。
2. **盲検陽性対照（12件）**：純粋英語97字平文（公開24字埋込）から Part A（4件：`BlockProg`・`LinearProg`、うち2件 `p ≤ 3` ホールドアウト兼用）、Part B（4件：`PT-Autokey`・`CT-Autokey` `L = 7..13`、AMSCO/Myszkowski/K3回転/Rail経路）、Part C（4件：`w = 11..14` 正逆 × `BlockProg` `p = 8, 10` および `inv` × `PT-AK` `L = 9`・`CT-AK` `L = 10`）を生成し盲検復元率を検証する。
3. **陰性対照（シャッフル10本）**：K4 の文字度数保存シャッフル10本に全く同一の計算・採点を適用する。
4. **独立再暗号化照合**：抽出された全候補を純粋 Python の独立順方向実装（進行鍵・自己鍵逐次暗号化＋転置）で97字すべて再暗号化し完全一致を検証する。

## 4. 計算資源と所要時間見積もり

- 使用スレッド数：**6 スレッド**（一時ディレクトリ `%LOCALAPPDATA%\Temp\k4_h288_nonper_exact_work` を使用）。
- 予想所要時間：全23ジョブ一括実行で約 **60〜150 秒**。
