# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

次は[27_CPU_Frequency_Blend](notebooks/27_CPU_Frequency_Blend.ipynb)。新しいNotebookでCPU・Internet=Off。Inputは競技データ、13・14の保存済みS6E10 Output、`s6e10-te-oof-v2` Dataset（16・19）、S6E10-2 Version 6 Output（26）。Run AllでLGBだけを差し替えて比較し、Save Versionで保存します。追加学習・比率の再探索・提出CSV生成はありません。

現在の提出は[25](notebooks/25_CPU_Profile_Finalize.ipynb)、Public **0.95957**（本人の提出結果）。前回22の0.95944から+0.00013。[結果記録](reports/cpu_profile_finalize_v1.json)。Privateは未確認です。

[26の距離頻度比較](reports/cpu_distance_frequency_v1.json)はLGB OOF +0.00006437、2 fold改善・3同点。保存済み予測とhashを照合済み。混合全体への効果は27で確認します。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、キャッシュはhash照合後に再利用します。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
