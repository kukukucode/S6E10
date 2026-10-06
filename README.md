# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

提出コードは[31_CPU_Capacity_Finalize](notebooks/31_CPU_Capacity_Finalize.ipynb)。CPU・Internet=Off、InputはS6E10競技データ。Save Version → Save & Run Allで5-foldを実行・保存し、`submission.csv`を生成します。29・30のOutputは不要です。

現在の提出は31、Public **0.96013**（28から+0.00021）。CPU実行は約44分12秒。LGB63葉75%・距離TE CatBoost25%、XGBの最終学習は省略。[結果記録](reports/cpu_capacity_finalize_v1.json)。Privateは未確認です。

28の保存済みOutputは任意。コード・環境・設定が一致すればinner予測を再利用し、全選択が同じなら最終予測も再利用します。容量変更時は混合済み予測を分解できないため各モデルを再学習。31はモデル別に保存し、同じRUNで途中再開できます。最後に28の報告済みhashと比較し、同じCSVなら再提出は不要です。

30の固定比率比較では容量変更のOOF差は+0.00005121（3改善・2同点）。[結果記録](reports/cpu_capacity_blend_v1.json)。31の固定提出手順とは異なる比較です。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、キャッシュはhash照合後に再利用します。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
