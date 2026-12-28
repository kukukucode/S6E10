# S6E10

Kaggle「Predicting Airline Satisfaction」の実験・提出コード。評価指標はROC-AUC。

## 現在の構成とスコア

基準59は**LightGBM 37.5%・CatBoost 12.5%・TabM 50%**の確率平均です。最終候補76は、この59を90%・補助特徴＋短時間RealMLPを10%で混合しています。

| 最終候補 | Public AUC |
|---|---:|
| 76：59を90%＋補助特徴RealMLPを10% | **0.96067** |
| 59：LGB/Cat/TabMの確率平均 | **0.96043** |

Public最高は76の補助特徴＋短時間RealMLPを10%追加した **0.96067**。2026-10-31の見直しと明示承認により、最終2枠を上記へ変更し、再読込後の2/2を確認しました。[選択記録](reports/final_selection_policy_result_2026-10-31.json)。Privateは未確認です。

## 実験と採用結果

| 実験 | 結果・採用内容 |
|---|---|
| LightGBMの3seed平均 | seed42・2026・3407の平均を採用。 |
| CatBoostのratingカテゴリ化・交差特徴量 | 現在の提出では数値rating版を使用。 |
| TabMの追加・5モデル平均 | TabM50%混合を採用。提出Publicは旧構成0.96013から56で0.96035へ改善。 |
| TabMのモデルseed分散 | 現行構成では採用せず、seed42を維持。 |
| logit LR stacking・距離プロフィール45特徴量 | 混合の改善を確認できず、不採用。 |
| 混合比率・順位平均・logit平均 | Public最高は順位平均75%。現在は確率平均50%を採用。 |
| 平均後の順位化・Catなし混合 | Publicは0.96048・0.96047。現行構成を維持。 |
| ratingの行内集約 | 6条件のPublicは0.96034〜0.96043、対照は0.96043。改善を確認できず、現行構成を維持。 |
| 高bin XGBoostの10%追加 | Publicは0.96042。現行構成を維持。 |
| 元データkNN・log遅延 | 提出Publicはそれぞれ0.96041・0.96043。対照0.96043を上回らず、現行構成を維持。 |
| RealMLPの追加 | 固定64epoch・5モデルを10%追加。提出Publicは0.96042。現行構成を維持。 |
| 短時間RealMLPの追加 | 6epoch・内部8モデルの学習を5回平均し、59へ10%追加。72のPublicは0.96063（対照比+0.00020）。最終2枠は継続確認。 |
| 過去上位5候補の等重み順位混合 | 提出Publicは0.96048。現行構成を維持。 |
| 有効手法の統合 | 距離特徴・LGB3seed・TabMに元データ予測特徴とCat交差特徴を追加。69のPublicは0.96046。現行構成を維持。 |
| TabRの追加 | 71で10%追加を検証。提出Publicは0.96041、対照は0.96043。改善を確認できず、現行構成を維持。 |

個別の数値・監査範囲は実験レポートに記録しています。

2026-10-31の重要候補バッチは、RealMLP4候補・soft-label学生とleaf500の4候補・raw TabICLv2・深い正則化XGBoostの計10候補です。
全10候補の提出成功、保存モデル再推論の監査範囲、修正履歴は[バッチ結果](reports/results/priority_submission_batch_20261031.md)に記録しました。
Hは反復利用した探索評価であり、独立CVではありません。学習バッチ内でH/Publicによる配合や候補の事後変更、sealedの採点は行っていません。バッチ終了後、ユーザー承認を得て最終2枠を76＋59へ変更しました。この最終選択はH/Publicを見た後の判断です。

## 実行・確認

Kaggle用Notebookは58（CPU学習）→ 59（GPU学習・CSV作成）の順に実行します。

過去のNotebookは`notebooks/archive`。レポートは`reports`内の計画・結果・監査に分類し、調査・討論の決定事項は[決定事項サマリ](reports/decisions.md)に集約、原文は`reports/archive`に保持しています。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

実データ・CSV・学習キャッシュはGit対象外です。開発データの反復評価は探索的な結果として扱い、sealedの採点は行いません。
