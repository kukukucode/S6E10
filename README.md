# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

次は[30_CPU_Capacity_Blend](notebooks/30_CPU_Capacity_Blend.ipynb)。CPU・Internet=Off。Inputは競技データ、13・14を含む保存済みS6E10 Output、`kukukucode/s6e10-te-oof-v2`（16・19）、29の5-fold完了済みOutput。Run Allで計算し、Save Versionで結果を保存します。追加学習・提出CSV生成はありません。

現在の提出は28、Public **0.95992**（本人の提出結果）。前回25の0.95957から+0.00035。CPU実行は約55分。[結果記録](reports/cpu_frequency_finalize_v1.json)。Privateは未確認です。

29の容量比較は本人のログでOOF +0.00012430、3改善・2同点。30ではXGB/Cat予測と混合比率を固定して、混合全体への効果を確認します。[結果記録](reports/cpu_lgb_capacity_v1.json)。提出用は引き続き[28](notebooks/28_CPU_Frequency_Finalize.ipynb)。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、キャッシュはhash照合後に再利用します。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
