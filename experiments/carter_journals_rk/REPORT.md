# カーターの発掘日誌・手帳日記と Mace の日記を鍵にする英文鍵方式

- **新たに読めた K4 の文字：0字**
- **結論：証明した範囲で解なし。** グリフィス研究所が公開している14本の翻刻（カーターの作業記録 第1〜9シーズン、カーターの手帳日記 第1〜3シーズン、Mace の日記 第1〜2シーズン）のどの連続97字を鍵にしても、任意の共通文字表・任意の定数・92通りの位置対応・3演算のいずれでも公開24字と両立しない。14本をつないだ文字列でも0件。
- 模型は [carter_vol23_rk](../carter_vol23_rk/SPEC.md) と同じで、本文だけを差し替えた。

## 根拠と、その弱さ

- 候補に挙げた理由は、Dunin の FAQ の「K3 は1922年11月26日の日誌の言い換え」という記述だった。
- 照合すると、K3 の文言は日誌ではなく本（第1巻）に一致した。本には「SLOWLY DESPERATELY SLOWLY ... THE REMAINS OF PASSAGE DEBRIS THAT ENCUMBERED THE LOWER PART OF THE DOORWAY ... WITH TREMBLING HANDS I MADE A TINY BREACH IN THE UPPER LEFT HAND CORNER」がそのまま出てくる。日誌の同じ日の記述は「we made a tiny breach in the top left hand corner ... I widened the breach and by means of the candle looked in」で、「slowly desperately slowly」も「trembling hands」もない。
- 日誌は1988年当時グリフィス研究所に所蔵された手稿だった。作者が鍵に使った可能性は本より低い。検証の費用が小さいので実行した。

## 結果

| 本文 | 文字数 | K4 で両立する窓 | 未判定 | 陽性対照 | シャッフル50本での両立 |
|---|---|---|---|---|---|
| 作業記録 第1シーズン | 19,957 | 0 | 0 | 2/2 | 0本 |
| 手帳日記 第1シーズン | 8,301 | 0 | 0 | 2/2 | 0本 |
| Mace 日記 第1シーズン | 2,742 | 0 | 0 | 2/2 | 0本 |
| 作業記録 第2シーズン | 36,779 | 0 | 0 | 2/2 | 0本 |
| 手帳日記 第2シーズン | 5,330 | 0 | 0 | 2/2 | 0本 |
| Mace 日記 第2シーズン | 9,216 | 0 | 0 | 2/2 | 0本 |
| 作業記録 第3シーズン | 10,915 | 0 | 0 | 2/2 | 0本 |
| 手帳日記 第3シーズン | 2,278 | 0 | 0 | 2/2 | 0本 |
| 作業記録 第4シーズン | 71,023 | 0 | 0 | 2/2 | 1本 |
| 作業記録 第5シーズン | 18,063 | 0 | 0 | 2/2 | 0本 |
| 作業記録 第6シーズン | 2,791 | 0 | 0 | 2/2 | 0本 |
| 作業記録 第7シーズン | 2,549 | 0 | 0 | 2/2 | 0本 |
| 作業記録 第8シーズン | 686 | 0 | 0 | 2/2 | 0本 |
| 作業記録 第9シーズン | 4,748 | 0 | 0 | 2/2 | 0本 |
| 14本をつないだもの | 195,378 | 0 | 0 | — | — |

- 陽性対照は、各本文の無作為な窓を鍵として植え込み、28件すべてで植え込んだ窓・位置対応・演算を回収した。
- シャッフル対照は延べ700本中1本で1窓が両立した。

## 本文の扱い

- [グリフィス研究所の翻刻](https://www.griffith.ox.ac.uk/discoveringTut/journals-and-diaries/) の各ページから、翻刻の説明文より後の本文を取り出し、画像のキャプション（「© Griffith Institute」の行）とサイトのフッターを除いた。翻刻の記号（「(????)」など）や挿入・削除の表記は残っている。
- 出典とハッシュは [corpus_manifest.json](corpus_manifest.json)。本文はリポジトリに含めない。

## 再現

```powershell
cd experiments/carter_journals_rk
python prepare_corpus.py   # %TEMP%/carter_journals_cache に取得・整形
python run_experiment.py   # results.json（約4分）
```
