# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

次は[26_CPU_Distance_Frequency](notebooks/26_CPU_Distance_Frequency.ipynb)。新しいNotebookに取り込み、CPU・Internet=Off、競技データだけをInputに追加。既定の`FOLDS=None`でSave Version → Save & Run Allを一度実行し、5-fold Outputを保存します。距離TE＋乗客構成に出現頻度1列を追加する比較です。提出CSVは作りません。

現在の提出は[25](notebooks/25_CPU_Profile_Finalize.ipynb)、Public **0.95957**（本人の提出結果）。前回22の0.95944から+0.00013。[結果記録](reports/cpu_profile_finalize_v1.json)。Privateは未確認です。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、キャッシュはhash照合後に再利用します。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
