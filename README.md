# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

次の実験は[23_CPU_Distance_Profiles](notebooks/23_CPU_Distance_Profiles.ipynb)。GitHubからKaggleへ取り込み、競技データだけをInputに追加。CPU・Internet=Offでまず`FOLDS=[0]`、収束・時間を確認後、`FOLDS=None`に変更し、**Save Version → Save & Run All**で5-fold Outputを保存します。提出CSVは作りません。

現在の提出は[22](notebooks/22_CPU_CatBoost_TE_Finalize.ipynb)：距離TE付きLGB/XGB/CatBoost=37.5/37.5/25%、Public **0.95944**（[実行結果](reports/cpu_cat_te_finalize_v1.json)）。再作成は競技データのみ・CPU・Internet=OffでSave Version → Save & Run All。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、outer・Publicで再調整しません。再利用はデータ・コード・環境・分割・予測hash一致時だけ。developmentの繰り返し評価は探索的な結果です。[実験一覧](reports/experiment_queue.json)に仮説を記録しています。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認します。実装変更後は`python build_notebooks.py`で再生成してください。
