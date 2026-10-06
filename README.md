# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

最新の比較は[34_CPU_Seed_Average_Blend](notebooks/34_CPU_Seed_Average_Blend.ipynb)。CatBoost混合後も固定比率でOOF差 **+0.00005485**、inner比率選択で **+0.00006474**。両方とも5fold改善、CPU約18秒。[結果記録](reports/cpu_seed_average_blend_v1.json)。31の固定提出手順・Public/Privateへの効果は未検証です。

[32_CPU_LGB_Seed_Average](notebooks/32_CPU_LGB_Seed_Average.ipynb)はLGB単体のOOF差 **+0.00009632**。[結果記録](reports/cpu_lgb_seed_average_v1.json)。34は競技データと保存済み13・19・32 OOFで実行し、追加学習・CSV生成はありません。

現在の提出は31、Public **0.96013**（28から+0.00021）。CPU実行は約44分12秒。LGB63葉75%・距離TE CatBoost25%、XGBの最終学習は省略。[結果記録](reports/cpu_capacity_finalize_v1.json)。Privateは未確認です。

提出コードは[31_CPU_Capacity_Finalize](notebooks/31_CPU_Capacity_Finalize.ipynb)。競技データだけで`submission.csv`を生成。31・32はhash照合後に途中再開できます。34は学習せず、不足・不一致では停止します。

次は[33_CPU_Original_Data_Audit](notebooks/33_CPU_Original_Data_Audit.ipynb)。CPU・Internet=Off、競技データと[元データ](https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k)をInputに追加してRun All。過去のOOFは不要です。hash、全21特徴量の完全一致・1列違い、距離分布を監査し、集計JSONのみ保存します。ラベル対応はdevelopmentのみで、学習・提出CSV生成はありません。[規約・出典の確認](reports/original_source_review.json)。

特徴量・学習回数・比率はinnerで固定。TEはfit内cross-fitting、統計もfit内のみ。sealedは再評価せず、キャッシュはhash照合後に再利用します。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
