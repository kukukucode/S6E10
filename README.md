# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

最新の比較は[32_CPU_LGB_Seed_Average](notebooks/32_CPU_LGB_Seed_Average.ipynb)。固定3seed平均でLGBのOOF差 **+0.00009632**、5foldすべて改善、CPU約11分42秒。[結果記録](reports/cpu_lgb_seed_average_v1.json)。提出アンサンブルへの効果は未検証です。CPU・Internet=Off、Inputは競技データのみ。Save Version → Save & Run Allで5-fold完了済みOOFを保存します。提出CSVは生成しません。

現在の提出は31、Public **0.96013**（28から+0.00021）。CPU実行は約44分12秒。LGB63葉75%・距離TE CatBoost25%、XGBの最終学習は省略。[結果記録](reports/cpu_capacity_finalize_v1.json)。Privateは未確認です。

提出コードは[31_CPU_Capacity_Finalize](notebooks/31_CPU_Capacity_Finalize.ipynb)。競技データだけで実行でき、28の保存済みOutputは任意。`submission.csv`を生成します。31・32とも同じRUN内の予測を照合して途中再開できます。32はTE分割とモデルseedを変え、inner/outer分割は共通。各seedの回数をinnerで固定し、3つ全てを平均します。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、キャッシュはhash照合後に再利用します。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
