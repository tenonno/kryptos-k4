# H275　BERLINCLOCK の直前に置ける短い表現

[レジストリ](../registry.json)、[従来の THE 検査](../q3_clock_word_test/REPORT.md)、[H241](../width_double_grid/REPORT.md)、[H274](../width_hr/REPORT.md)、[文体の整理](../../notes/literary_profiling_k4.md)、[K1〜K3](../../k4/k123.py)を確認。前の THE 検査は転置等の別方式。今回は[公開語](../../k4/data.py)直前の未知部分（最長で57〜63）と、区切りを考える場合だけ75を指定し、語の長さを3文字に固定せずに検査する。実物の偶奇を見た後の例示。公開24字は条件のみに使用し、英語の採点や候補間の確率比較をしない。

- 候補は THE、A、AND A、WAS A、IT WAS A、X IT WAS A、I SAW A、I MADE A、I FOUND A、A NEW、X、MY、OUR、HIS、THIS、THAT、AT、IN、OF。補足で前後を X で挟む場合と、IN BERLIN, CLOCKS と区切る場合。さらに63の単字26種類を全検査。
- H241の9列独立表と一定送りで、偶奇を課す／課さない、二字組の制約なし／先頭／2字目／両方。H272と同じ合成と度数保存の並べ替えを同じ指定・予算で計算。秘密鍵は渡さない。成立は97文字を別実装で再暗号化し、除外は別実装で確認。証明範囲は指定した条件のみ。1スレッド、Python、種27563、見込み1分以内。
