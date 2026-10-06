# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

次は[28_CPU_Frequency_Finalize](notebooks/28_CPU_Frequency_Finalize.ipynb)。新しいNotebookでCPU・Internet=Off。Inputは競技データのみ。Save Version → Save & Run Allで実行し、Outputの`submission.csv`を提出します。過去のOOF Outputは不要です。

現在の提出は[25](notebooks/25_CPU_Profile_Finalize.ipynb)、Public **0.95957**（本人の提出結果）。前回22の0.95944から+0.00013。[結果記録](reports/cpu_profile_finalize_v1.json)。Privateは未確認です。

[27の固定比率比較](reports/cpu_frequency_blend_v1.json)で頻度追加はOOF +0.00004304、2 fold改善・3同点。28では25のinner選択を維持し、頻度特徴が既存の最小差を超えた場合だけ採用します。提出スコアへの効果は未確認です。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、キャッシュはhash照合後に再利用します。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
