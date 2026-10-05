# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

次の提出候補は[22_CPU_CatBoost_TE_Finalize](notebooks/22_CPU_CatBoost_TE_Finalize.ipynb)。新しいKaggle NotebookにGitHubから取り込み、**競技データのみ**をInputに追加。CPU（Accelerator=None）・Internet=Offで **Save Version → Save & Run All** を実行します。完了したOutputの`submission.csv`を提出します。

LGB・XGB・CatBoostのraw/距離TE、学習回数、混合比率はdevelopment innerで固定。TEはfit内cross-fitting、finalは固定5-fold。sealedの再評価やouter・Publicによる再調整はしません。再利用はデータ・コード・環境・分割・予測hashの一致が条件です。過去のdevelopment評価は探索的な結果で、提出スコアの改善は未確認です。

現在の提出は18：Public **0.95935**。20の比較は[集計結果](reports/cpu_cat_te_blend_v1.json)、次の仮説は[実験一覧](reports/experiment_queue.json)を参照。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認します。実装変更後は`python build_notebooks.py`で再生成してください。
