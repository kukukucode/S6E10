# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

現在の提出は[31_CPU_Capacity_Finalize](notebooks/31_CPU_Capacity_Finalize.ipynb)、Public **0.96013**。LGB63葉75%・距離TE CatBoost25%、CPU約44分12秒。競技データだけで`submission.csv`を生成します。[結果](reports/cpu_capacity_finalize_v1.json)。Privateは未確認です。

[37・元データモデル特徴量](notebooks/37_CPU_Original_Model_Probability.ipynb)はLGB単体のOOF差 **+0.00007267**、4勝0敗1同値。[結果](reports/cpu_original_model_probability_v1.json)。提出への効果は未検証です。

次は[38_CPU_Original_Model_Blend](notebooks/38_CPU_Original_Model_Blend.ipynb)。競技データと**13・19・32・37の5-fold完了済みOutput**をInputに追加し、CPU・Internet=OffでRun All。19は`kukukucode/s6e10-te-oof-v2`でも可。元データDatasetと34のOutputは不要です。32のseed42 LGB＋既存CatBoostを基準に、Cat比率を固定して37のLGB予測へ置き換えます。追加学習・提出CSV生成はありません。

特徴量・学習回数・比率はinnerで固定。TEと事前平均はfit内cross-fitting、統計もfit内のみ。sealedは再評価しません。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)、[元データ監査](reports/cpu_original_data_audit_v1.json)、[出典](reports/original_source_review.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
