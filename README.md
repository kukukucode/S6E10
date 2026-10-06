# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

現在の提出は[31_CPU_Capacity_Finalize](notebooks/31_CPU_Capacity_Finalize.ipynb)、Public **0.96013**。LGB63葉75%・距離TE CatBoost25%、CPU約44分12秒。競技データだけで`submission.csv`を生成します。[結果](reports/cpu_capacity_finalize_v1.json)。Privateは未確認です。

直近の[35・元データ距離統計](notebooks/35_CPU_Original_Distance_Prior.ipynb)はLGB単体のOOF差 **+0.00003117**、2勝2敗1同値で改善は不安定。提出構成には追加していません。[結果](reports/cpu_original_distance_prior_v1.json)。[34・固定3-seed混合](notebooks/34_CPU_Seed_Average_Blend.ipynb)は固定比率で **+0.00005485**、inner比率選択で **+0.00006474**、両方5fold改善。[結果](reports/cpu_seed_average_blend_v1.json)。どちらも31の固定提出手順への効果は未検証です。

次は[36_CPU_Compound_Distance_TE](notebooks/36_CPU_Compound_Distance_TE.ipynb)。**CPU・Internet=Off、Inputは競技データのみ**。距離×Class・距離×Type of TravelのTEを2列追加してnested比較します。元データ・過去のOOFは不要です。既定`FOLDS=[0]`で収束と時間を確認し、`None`で5-foldへ。同じ設定の完了foldはhash照合後に再利用します。**Save Version → Save & Run All**でOutputを保存。提出CSVは生成しません。

特徴量・学習回数・比率はinnerで固定。TEと事前平均はfit内cross-fitting、統計もfit内のみ。sealedは再評価しません。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)、[元データ監査](reports/cpu_original_data_audit_v1.json)、[出典](reports/original_source_review.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
