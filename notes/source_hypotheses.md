# 資料から組み立てる K4 の仮説（2026年12月8日）

既知方式の列挙では、単一列転置・AMSCO に1字の誤りを許しても解がなかった（H102・H103）。ここでは、作品と作者の発言から手順を1つ組み立て、予測で確かめる候補を整理する。発言の原文と、一次・二次の区別は [verified_clues.md](verified_clues.md) にある。

## 方式に関わる発言（原文確認済み）

| 発言 | 誰・いつ | 確認 | 示唆 |
|---|---|---|---|
| 誤綴りは何の文字かより「orientation」「positioning」が重要。位置のずれた文字（YAR）は「important」 | Sanborn、2003 | 二次（Dunin の聞き書き） | 異常のある位置が鍵や手順の材料になる |
| 鍵は彫刻に隠されていて回収する必要がある。アナログ方式では「the 'key' is the algorithm」。暗号データと鍵を同時に届ける方法を問う | Scheidt、2003 | 二次（Dunin・Warzin） | 手順を指定する情報が作品上にある |
| 「The method of decryption also known as the Key」。作品は「about delivering a message」 | Sanborn、2025年11月 | 一次（書簡） | Scheidt の2003年の発言と一致 |
| 「I have left instructions in the earlier text that refer to later text」 | Sanborn、2005 | 一次 | K1〜K3 の平文に K4 への指示がある |
| 「most of my things are rife with mistakes on purpose」 | Sanborn、2005 | 一次 | K4 にも意図的な誤りが複数ありうる |
| 「recovering the original matrix and running it through all the possible "shifts"」を誰も試していない | Sanborn、2003 | 二次 | 対象の「matrix」は不明（K3 の行列か表か） |
| 「I masked the English language」「The masking technique may not be known」。4工程のうち2つは似ていて2つは異なる | Scheidt、2005 | 一次 | — |
| 「I think there are 98 characters left」 | Scheidt、2005 | 一次 | 疑問符を含めた数か記憶違いかは不明 |
| 「I thought K4 would fall with new Technology in ten years」 | Sanborn、2025年11月 | 一次 | 作者は計算機で解ける方式と考えていた |

## 材料と既存の検証

| 材料 | 分かっていること | 既存の検証 |
|---|---|---|
| K1〜K3 の方式 | K1・K2 は KRYPTOS 表の Quagmire III（鍵 PALIMPSEST・ABSCISSA）、K3 は2段の行列回転 | 周期換字は任意の文字表まで周期1〜26で除外（H01）。K3 型回転は H43・H66・goal_campaign W2 |
| K3 の平文の出典 | カーター『ツタンカーメンの墓』第1巻 | 第1巻（[carter_volume_rk](../experiments/carter_volume_rk/REPORT.md)）、第2・3巻（[H107](../experiments/carter_vol23_rk/REPORT.md)）とも、連続窓の英文鍵として解なし |
| 誤綴り | 作者が意図的と認めたのは K1 IQLUSION（L→Q）と K2 UNDERGRUUND（O→U）。K3 DESPARATLY は回答なし、K0 DIGETAL は詰め物の E の可能性あり。詳細は [marker_inventory.md](marker_inventory.md) | 鍵語リストへの混入のみ。**位置を材料にした検証はない** |
| 位置のずれた YAR と表の余分な L | 彫刻の同じ行にある（Dunin） | H90（余分な L の表）、文字トリガー（YAR）。**位置を材料にした検証はない** |
| K1〜K3 の平文中の指示 | 作者は存在を明言。候補は K2 末尾の LAYER TWO、K3 末尾の CAN YOU SEE ANYTHING など | 11の語句・15通りの読み方を既存の除外と照合し、残る3形を検証して解なし（H129、[一覧](k123_instructions.md)・[報告](../experiments/k123_instructions_exact/REPORT.md)） |
| K2 の欠字 | 作者自身の制作で暗号文の1字が欠けた | 1字の誤りは H102・H103 で検証済み。複数の誤りは未検証 |
| 世界時計 | 平文中の BERLINCLOCK の指す対象。1989年の刻字は一部だけ写真で確認、統一後に都市の修正・追加あり | H56・H57・H63・H71・H79、写真の9地名 |
| K5 | 97字、K4 と「similar coding system」、平文の語 BERLINCLOCK が同じ位置 | 暗号文は未公開。同じ位置の暗号文が同じとは書かれていないので、方式への制約にはならない |

## 候補の順位

1. **誤綴りと位置のずれた文字の「位置」を材料にする**。→ 位置から読み始める彫刻上の文字列鍵（7文字列・全窓）は解なし（H108、[報告](../experiments/sculpture_text_rk/REPORT.md)）。位置を周期鍵や幅14以下の列順に使う形は既存の除外に含まれる。残るのは、異常の位置だけを拾う読み方や、位置が転置の形（幅15以上、行列の寸法）を決める使い方で、手順を一意に組み立てられていない。作者（2003、二次）と Scheidt（2003、二次）の発言が同じ方向を指し、一次の発言（指示は前の文にある、鍵＝方式、メッセージを届ける）とも矛盾しない。まず、各異常の彫刻上の位置（行・列・通し番号）と K1〜K3 内の位置を一覧にする。その数値や文字から、手順（列順・鍵・読み始め位置）を組み立てる候補を、事前に有限個に絞ってから検証する。
2. **K1〜K3 の平文中の指示**（LAYER TWO など）を手順として読む。作者の一次の発言がある。→ 事前に挙げた読み方はすべて解なし（H129）。残るのは一覧の外の読み方で、具体的な候補はない。
3. **複数の意図的な誤り** → 根拠を見直した。作者の「rife with mistakes on purpose」は K1〜K3 では平文の誤綴りで、平文の誤綴りは公開語による判定を狂わせない。暗号文の誤りの実例は K2 の事故による欠字1つ。単一列転置で公開24字のうち任意の2字の不一致を許しても解なし（H109）。2字の脱落・挿入は費用に見合わないため保留。
4. カーターの著作（解なし、H107）、ベルリンの壁関連文書、世界時計は保留。
