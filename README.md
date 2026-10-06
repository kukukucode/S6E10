# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

次は[29_CPU_LGB_Capacity](notebooks/29_CPU_LGB_Capacity.ipynb)。新しいNotebookでCPU・Internet=Off、Inputは競技データのみ。既定の`FOLDS=[0]`で収束・時間を確認後、同じ条件で`FOLDS=None`の5-foldへ進め、Save Version → Save & Run AllでOutputを保存します。提出CSVは生成しません。

現在の提出は28、Public **0.95992**（本人の提出結果）。前回25の0.95957から+0.00035。CPU実行は約55分。[結果記録](reports/cpu_frequency_finalize_v1.json)。Privateは未確認です。

29は距離TE・乗客構成・頻度を固定して、LightGBMの31/63葉だけを比較。pilotのAUCで候補を選別せず、学習回数・容量はinnerだけで選びます。提出用は[28](notebooks/28_CPU_Frequency_Finalize.ipynb)。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、キャッシュはhash照合後に再利用します。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
