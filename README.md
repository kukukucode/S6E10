# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

Public最高は **0.96013**。[31](notebooks/31_CPU_Capacity_Finalize.ipynb)と[39](notebooks/39_CPU_Original_Model_Finalize.ipynb)で同じ表示スコアでした。39では元データモデル特徴量は採用されませんでした。[31の結果](reports/cpu_capacity_finalize_v1.json)・[39の結果](reports/cpu_original_model_finalize_v1.json)。Privateは未確認です。

[34・3seed混合](notebooks/34_CPU_Seed_Average_Blend.ipynb)は固定比率のOOF差 **+0.00005485**、5foldとも改善。[結果](reports/cpu_seed_average_blend_v1.json)。提出への効果は未検証です。

[40_CPU_Seed_Average_Finalize](notebooks/40_CPU_Seed_Average_Finalize.ipynb)はKaggle保存済みVersion19で完了。299,844行の提出CSVを生成しました。40の提出スコアは未確認です。

次は[41_CPU_CatBoost_Rating_Category](notebooks/41_CPU_CatBoost_Rating_Category.ipynb)。新しいKaggle Notebookに取り込み、Inputは競技データのみ。CPU・Internet=Offで **Save Version → Save & Run All**。既定の`FOLDS=[0]`で収束・時間を確認した後、他の設定を変えず`FOLDS=None`で5-foldへ進めます。rating数値＋距離TEと13 ratingのカテゴリ置換＋距離TEを、共通のLGB63葉・3seed等重み平均と比較。回数・混合比率・表現は各innerで固定します。Cat単体・比率0.25固定の混合・inner選択手順の差と時間を保存。提出CSVは作りません。[固定した比較計画](reports/cpu_cat_rating_category_plan_v1.json)。

特徴量・学習回数・比率はinnerで固定。TEと事前平均はfit内cross-fitting、統計もfit内のみ。sealedは再評価しません。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)、[元データ監査](reports/cpu_original_data_audit_v1.json)、[出典](reports/original_source_review.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
