# 表の同じ位置の文字を鍵にする方式（重ね合わせ鍵）

- **新たに読めた K4 の文字：0字**
- **結論：証明した範囲で解なし。** K4 の各文字と同じ行・同じ列にある表（右パネル）の文字を鍵にすると、任意の共通文字表・任意の定数・Vigenère／Beaufort／Variant Beaufort のいずれでも、公開24字と両立しない。左右を反転して重ねても同じ。92通りの位置対応（転置なしを含む）を加えても0件。
- SPEC は別に書かず、実行前にこの節の模型を固定した。

## 根拠

- Scheidt（2003、二次）：鍵は彫刻に隠されている。
- Scheidt（2005、NPR）：K4 では英語の文字頻度という手がかりを隠した。転置だけでは頻度は変わらないので、非周期の鍵による換字が候補になる。
- solvekryptos.com は、この重ね合わせに位置ごとの調整（「one-bit gate」と、平文から逆算した対応表）を加えて97字に合わせている。調整を除いた素の形が成り立つかを確かめた。

## 模型

- K4 は暗号文パネルの25行目28〜31列と26〜28行目にある。各文字の鍵は、表パネルの同じ (行, 列) の文字（`same`）、または列を反転した (行, 32−列) の文字（`mirror`）。表の行は [Dunin の転写](https://www.elonka.com/kryptos/transcript.html) による（[sculpture_text_rk](../sculpture_text_rk/run_experiment.py) の `TABLEAU_ROWS`）。
- `same` の鍵：`WXZK` ＋表の Y 行＋Z 行＋最下段の見出し行。見出し行の先頭のマスは空白で、K4 の67字目（BERLIN の L）に当たる。空白には A〜Z の26通りを入れた。
- 判定は [symbolic_routes](../running_key_followup/symbolic_routes/PROTOCOL.md) のソルバー（陽性対照は同ソルバーで H107・H108 に記録済み）。

## 結果

| 重ね方 | 空白に入れた文字 | 位置対応 × 演算 | K4 で両立 | 未判定 |
|---|---|---|---|---|
| same | 26通り | 92 × 3 | 0 | 0 |
| mirror | 26通り | 92 × 3 | 0 | 0 |

## 再現

```powershell
cd experiments/tableau_overlay_key
python run_experiment.py   # results.json
```
