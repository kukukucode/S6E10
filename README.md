# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

次は[25_CPU_Profile_Finalize](notebooks/25_CPU_Profile_Finalize.ipynb)。新しいNotebookに取り込み、CPU・Internet=Off、Inputは競技データのみ。Save Version → Save & Run Allで、乗客構成をLGBの候補に加えた`submission.csv`を生成します。OOFの追加は不要です。

現在の提出は[22](notebooks/22_CPU_CatBoost_TE_Finalize.ipynb)、Public **0.95944**。[24の固定比率比較](reports/cpu_profile_blend_v1.json)はOOF +0.00023658、5/5 fold改善。25の提出スコア・所要時間は未測定です。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、キャッシュはhash照合後に再利用します。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
