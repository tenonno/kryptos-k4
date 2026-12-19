# ベルリン関連の文書を鍵にする英文鍵方式

- **新たに読めた K4 の文字：0字**
- **結論：証明した範囲で解なし。** 下の7つの文字列のどの連続97字を鍵にしても、任意の共通文字表・任意の定数・92通りの位置対応・3演算のいずれでも公開24字と両立しない。
- 模型は [carter_vol23_rk](../carter_vol23_rk/SPEC.md) と同じ。

## 根拠と、その弱さ

作者は2025年11月の書簡で、平文を書く際に関わった出来事としてベルリンの壁崩壊を挙げた（[verified_clues.md](../../notes/verified_clues.md)）。鍵との結びつきを示す発言はない。仮説A（[masking_catalog.md](../../notes/masking_catalog.md)）の残りの候補として、1990年の完成前に存在した代表的な文書を調べた。シャボウスキーの英訳は2000年代のもので作者は使えないが、比較のため加えた。

## 結果

| 文字列 | 出典 | 文字数 | K4 で両立 | 陽性対照 | シャッフル50本 |
|---|---|---|---|---|---|
| レーガン「この壁を壊しなさい」演説（1987） | [レーガン図書館](https://www.reaganlibrary.gov/archives/speech/remarks-east-west-relations-brandenburg-gate-west-berlin) | 12,595 | 0 | 2/2 | 0本 |
| ケネディ「私はベルリン市民だ」演説（1963） | [Wikisource](https://en.wikisource.org/wiki/Ich_bin_ein_Berliner) | 2,825 | 0 | 2/2 | 0本 |
| シャボウスキー記者会見（ドイツ語、ä→A） | [連邦政府の抜粋](https://www.bundesregierung.de/breg-de/schwerpunkte/deutsche-einheit/ausschnitt-aus-der-pressekonferenz-von-sed-politbuero-mitglied-guenter-schabowski-am-9-november-1989-in-berlin-403860)（Hertle 2009 による） | 2,784 | 0 | 2/2 | 0本 |
| 同（ä→AE） | 同 | 2,843 | 0 | 2/2 | 0本 |
| 読み上げたメモの文面だけ（ä→A） | 同、引用符内 | 819 | 0 | 2/2 | 0本 |
| 同（ä→AE） | 同 | 840 | 0 | 2/2 | 0本 |
| シャボウスキー記者会見の英訳抜粋（2000年代） | [Making the History of 1989](https://1989.rrchnm.org/items/show/449.html) | 1,945 | 0 | 2/2 | 0本 |

- 未判定は0。陽性対照14件すべてで植え込んだ窓を回収した。シャッフル延べ350本で偶然の一致は0。
- 文字起こしには「(äh)」などの話し方の注記が含まれる。メモの文面だけの版はこれを含まない。
- 本文の範囲と取得元のハッシュは [corpus_manifest.json](corpus_manifest.json)。本文はリポジトリに含めない。

## 再現

```powershell
cd experiments/berlin_docs_rk
python prepare_corpus.py
python run_experiment.py   # results.json（約30秒）
```
