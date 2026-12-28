# 決定事項サマリ

2026-10-12〜10-23 の調査・討論記録（旧 `reports/research/` 9件）と
2026-10-15 時点の実験履歴（旧 `reports/history/` 1件）を集約したもの。
原文は [archive/](archive/) にそのまま保持している。現在の構成・スコアは
[README](../README.md)、直近の提出結果は
[results/priority_submission_batch_20261031.md](results/priority_submission_batch_20261031.md) が正。

## 評価の原則（全記録共通）

- sealed（139,927行）は採点しない。最終学習に含める場合も学習のみ。
- H（111,942行）と development は反復使用済みの歴史的評価であり、
  独立CV・新規holdoutとは呼ばない。新しい分割・bootstrap・member符号で
  適応的選択の履歴は消えない。
- 特徴量・TE・前処理・round/epoch・混合比率は inner で固定してから
  outer / 提出へ進む。評価値を見て seed・比率・回数を後付け変更しない
  （探索的提出PoCは、その旨を明記したうえでの例外）。
- 学習行への予測特徴は fit 内 cross-fitting が必須。outer行の除外だけでは不足。
- Public の微小差は Private 改善・統計的有意差・ノイズ水準の証明にならない。
  候補群の中の最高値は事後選択であり、独立した新情報ではない。
- Sandbox（外部モデル討論）の合意は仮説整理であり、測定結果や採用根拠の代用にしない。
  公開OOF・Discussion の数値は著者報告値で、fit-safe な裏付けなしに取り込まない。

## モデル・特徴量の決定

| 項目 | 決定 | 根拠（要約） |
|---|---|---|
| 距離TE・頻度 | 採用済み（初期の大きな改善） | Stage14 で LGB +0.00108（ユーザーログ由来） |
| 距離profile45列拡張 | 不採用 | Stage50/51 で −0.00013 / 混合 −0.00005、inner は全fold基準維持 |
| ratingカテゴリ化 | 不採用（数値rating版を維持） | Stage41、inner が全foldで数値版を選択 |
| Cat交差特徴 | 採用（69の統合の一部） | Stage42 単体 +0.00018。69では元データ予測特徴と同時追加のため個別効果は未分離 |
| logit LR stacking | 不採用 | Stage43、coarse比 −0.00001 |
| LGB容量127葉・学習率0.025 | 全体採用せず（63葉・0.05維持） | Stage44/48/49、inner選択手順の改善なし |
| LGB正則化 | inner選択手順のみ採用 | Stage45/46。outer結果から単一候補を選ぶ形にはしない |
| TabM追加 | 採用（混合50%が基準59） | Stage54 混合 +0.00035（全fold正）、55 +0.00023、56 Public 0.96035 |
| TabMモデルseed分散 | 不採用（seed42維持） | Stage57診断は正だったが、58/59の事前固定手順で差 −0.00002、採用条件未達 |
| 混合比率75%・順位平均・logit平均 | 基準には不採用（探索PoCとして記録） | Stage60/61 Public最高は順位75% 0.96049。後付けPublic選択のため基準は確率50% |
| 行内rating集約 | 不採用 | 設計は protocol review で固定（D3・7条件）。後の実測でも Public 0.96034〜0.96043、対照を上回らず |
| 高bin XGBoost・元データkNN・log遅延 | 不採用 | Public 0.96042 / 0.96041 / 0.96043、対照0.96043を上回らず |
| TabR追加 | 不採用 | Stage71、固定10%混合で H −0.0000044。順位の修復と破壊がほぼ相殺（原因は未分離） |
| RealMLP追加 | 短時間版のみ採用（76で10%） | 固定64epoch版は不採用。6epoch版は72で +0.00020、76で Public 0.96067 |
| raw TabICLv2・深い正則化XGB・soft-label学生 | 不採用 | 2026-10-31バッチで Public 0.96032〜0.96050、76を上回らず |

## 最終2枠の選択方針の変遷

1. 56（0.96035）＋旧V18（0.96013）→ 59（0.96043）＋旧V18。
2. 探索PoCで61順位75%（0.96049）が最高になったが、Private逆転リスクの討論で
   「後付けPublic選択を2つ外し、事前固定の確率50%と別系統GBDTを残す」方針を採用し、
   59＋旧V18へ戻した。61が真に強い場合の機会損失は受け入れる判断。
3. 2026-10-31、明示承認により76（0.96067）＋59へ変更。これはH/Publicを見た後の
   判断である旨を README と選択記録に明記。Privateは未確認。

再開条件：完全性・資格の問題、ルール変更、事前指定した新しい評価データ、
または明示的な方針変更。微小なH差・Publicの揺れ・相関だけでは再開しない。

## 未実施・保留の仮説

- TabPFN等のTFM：重みライセンス・T4資源の確認が先。pilotは資源測定のみで
  AUCによる選別をしない。raw系は TabICLv2（Stage80）で実測済み・不採用。
- マスク付きrating表現、Chow–Liu密度、グラフ平滑化等：未検証の低優先度仮説。
  実施する場合は fit内前処理・cross-fitting・対照を事前固定する。
- 5fold対10foldのdeployment平均：全系統の再学習が要るため未実施。
  LGBのみのprobeはこの検証の代わりにならない。
- 診断設計 D1（保存予測4条件）・D5（層別記述）：設計は固定済みだが、
  採用判断の根拠には使わない。実施時は実行manifestを先に固定する。

## アーカイブ索引

原文は内容を変更せず移動したもの。数値・監査範囲の詳細は原文と
`reports/results/`・`reports/audits/`・`reports/plans/` のJSONが正。

| 原文 | 内容 |
|---|---|
| [archive/history/experiment_history_2026-10-15.md](archive/history/experiment_history_2026-10-15.md) | README整理前の実験履歴（Stage31〜61、最終2枠の変遷） |
| [archive/research/discussion_review_2026-10-12.md](archive/research/discussion_review_2026-10-12.md) | Discussion調査と次手の優先順位 |
| [archive/research/diverse_model_preflight_2026-10-12.md](archive/research/diverse_model_preflight_2026-10-12.md) | TabPFN / TabM の事前確認（ライセンス・資源） |
| [archive/research/ai_benchmark_sandbox_review_2026-10-12.md](archive/research/ai_benchmark_sandbox_review_2026-10-12.md) | Sandbox初回レビュー（提案の点検） |
| [archive/research/ai_benchmark_sandbox_review_2026-10-14.md](archive/research/ai_benchmark_sandbox_review_2026-10-14.md) | seed分散・rating集約の仮説順位付け |
| [archive/research/further_hypotheses_2026-10-15.md](archive/research/further_hypotheses_2026-10-15.md) | 追加仮説の優先順位（rating集約・距離表現・RealMLP等） |
| [archive/research/ai_benchmark_sandbox_protocol_review_2026-10-15.md](archive/research/ai_benchmark_sandbox_protocol_review_2026-10-15.md) | 検証プロトコル設計（D1/D3/D5、境界と限界） |
| [archive/research/ai_benchmark_sandbox_private_risk_2026-10-15.md](archive/research/ai_benchmark_sandbox_private_risk_2026-10-15.md) | Public→Private逆転リスクと最終選択方針 |
| [archive/research/ai_benchmark_sandbox_breakthrough_2026-10-19.md](archive/research/ai_benchmark_sandbox_breakthrough_2026-10-19.md) | 異種モデル機構の検討（TabRを次候補に） |
| [archive/research/experiment_results_sandbox_review_2026-10-23.md](archive/research/experiment_results_sandbox_review_2026-10-23.md) | 実験結果の解釈範囲とTabR微減の分解 |
