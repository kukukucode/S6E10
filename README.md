# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。評価指標はROC-AUC。

## 現在の構成とスコア

**LightGBM 37.5%・CatBoost 12.5%・TabM 50%**を確率平均し、5fold分の予測を平均しています。

| 最終候補 | Public AUC |
|---|---:|
| [59：LGB/Cat/TabMの確率平均](reports/tabm_seed_submission_result_v1.json) | **0.96043** |
| [旧Version18：GBDT構成](reports/scored_v18_submission_audit.json) | **0.96013** |

[最終2枠の保存確認](reports/final_selection_policy_result_2026-10-15.json)。Public最高は[61の順位平均75%：0.96049](reports/tabm_more_submission_poc_result_v1.json)ですが、現在の最終候補には含めていません。Privateは未確認です。

## 実験と採用結果

| 実験 | 結果・採用内容 |
|---|---|
| LightGBMの3seed平均 | seed42・2026・3407の平均を採用。 |
| CatBoostのratingカテゴリ化・交差特徴量 | 現在の提出では数値rating版を使用。 |
| TabMの追加・5モデル平均 | TabM50%混合を採用。提出Publicは旧構成0.96013から56で0.96035へ改善。 |
| TabMのモデルseed分散 | 現行構成では採用せず、seed42を維持。 |
| logit LR stacking・距離プロフィール45特徴量 | 混合の改善を確認できず、不採用。 |
| 混合比率・順位平均・logit平均 | Public最高は順位平均75%。現在は確率平均50%を採用。 |

個別の数値・監査範囲は[実験履歴](reports/experiment_history_2026-10-15.md)、計画と進捗は[実験一覧](reports/experiment_queue.json)に記録しています。

## 実行・確認

現在の提出構成の入口は[58：CPU学習](notebooks/58_CPU_TabM_Seed_Ensemble_Core.ipynb) → [59：GPU学習・CSV作成](notebooks/59_GPU_TabM_Seed_Selection_Finalize.ipynb)です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

実データ・CSV・学習キャッシュはGit対象外です。開発データの反復評価は探索的な結果として扱い、sealedの採点は行いません。
