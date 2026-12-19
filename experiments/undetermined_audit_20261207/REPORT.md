# 未判定分岐の再集計・解消レポート（小成分 3×3 線形 Hill 2 件 / Quagmire III＋転置 5,350 件）

- **作業ディレクトリ**: `experiments/undetermined_audit_20261207/`
- **生成物**: [audit_rs/src/main.rs](audit_rs/src/main.rs), [q3_undetermined_ids.tsv](q3_undetermined_ids.tsv)
- **新しく読めた未知文字**: **0 文字**

## 1. 小成分 `{-1, 0, 1, 2}` 線形 3×3 Hill の `GF13 > d4`（2 件）

- **結論区分**: **証明した範囲で解なし**（残余 2 件を厳密に矛盾証明し、全 `256,320` 設定 × 全 $26!$ 共有文字表で未判定 **0 件**・解 **0 件**を確定）。
- 該当 2 件はいずれも `align = 2`（完全ブロック 6 個：`23:STN->RVQ`, `26:ORT->QPR`, `29:HEA->NGK`, `65:RLI->PVT`, `68:NCL->TMZ`, `71:OCK->FPK`）、`k = 19, d = 5` で、行列は以下の 2 つだった。
  1. $A_1 = \begin{pmatrix}0&0&1\\1&0&0\\0&1&0\end{pmatrix}$
  2. $A_2 = \begin{pmatrix}0&0&1\\25&0&0\\0&1&0\end{pmatrix}$
- 両行列とも第 1 行が $(0, 0, 1)$ であるため、第 1 ブロック `23..25`（`STN -> RVQ`）において $x(\text{R}) \equiv x(\text{N}) \pmod{26}$ が強制される。$\text{R} \neq \text{N}$ より、任意の全単射文字表 $x : \Sigma \xrightarrow{\sim} \mathbb{Z}_{26}$ に対して厳密に矛盾する（$\mathbb{F}_2$ と $\mathbb{F}_{13}$ の両方で同一残余を強制するため、枝刈り探索でも 1 ノードで即時 `UNSAT`）。

## 2. Quagmire III CT-Autokey＋転置の `gf13_too_large = 5,350` 件

- **結論区分**:
  - 5,350 件（すべて `Trans -> Sub`、次元内訳 `d=6: 4,527`, `d=7: 625`, `d=8: 131`, `d=9: 60`, `d=10: 7`）に対し、列凍結＋$\mathbb{F}_2$強制同偶奇枝刈りを加えた厳密 $\mathbb{F}_{13}$＋CRT ソルバー（1 設定あたり上限 `1,000,000` ノード、並列 8 スレッドで `5.341 s`）を再実行した。
  - **5,203 件（97.25%）は厳密に解なし**（`GF13/同偶奇 UNSAT = 5,132`、`CRT UNSAT = 71`）。
  - **100 件（1.87%）は `CRT SAT`**（いずれもプライマー脱落により `num_eqs = 12..14` まで制約が緩んだ `Trans -> Sub` であり、未知領域の英文スコア最良 `-1.7199` はシャッフル対照と同等で非英文ノイズ＝**対照と区別できなかった**）。
  - **47 件（0.88%、全体 3,003,840 設定の `0.00156%`）が計算上限で未判定**（`d=8: 26`, `d=9: 19`, `d=10: 2`）。全 47 件の設定 ID（`trans, order, dir, lag, mode, num_eqs, k, d, n_gf2`）を [q3_undetermined_ids.tsv](q3_undetermined_ids.tsv) に保存した。

## 再現コマンド

```powershell
cargo build --release --manifest-path experiments/undetermined_audit_20261207/audit_rs/Cargo.toml
.\experiments\undetermined_audit_20261207\audit_rs\target\release\audit_rs.exe --node-cap 1000000 --threads 8
```
