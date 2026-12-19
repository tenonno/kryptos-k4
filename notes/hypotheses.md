# K4 仮説・実験トラッカー

仮説ごとの状態は [実験レジストリ](../experiments/registry.json) で管理する。ダッシュボード（`python dashboard/server.py`）でも同じ内容を表示する。

各エントリの `status` は結論、`evidence` はその結論の根拠の種類を表す。

| evidence | 意味 |
|---|---|
| `exact` | 記載した範囲の全設定が公開24字と矛盾することを確認した。範囲外については何も言えない。 |
| `heuristic_search` | 焼きなまし探索など、全件を調べない探索で見つからなかった。除外の証明ではない。 |
| `statistical` | 統計量や英文らしさの採点で、K4を対照と区別できなかった。 |
| `mixed` | 部分ごとに根拠が異なる。`evidence_note` を参照。 |
| `analysis` | 方式の検証ではない基礎分析。 |

分類の初版は各エントリの要約と [除外主張の独立監査](../experiments/exclusion_audit/exclusion_audit_report.md) から付けた。個々の報告を読み直して範囲を確認したものではない。

このファイルには当初 H00〜H05 の計画表があった。履歴は git に残っている。
