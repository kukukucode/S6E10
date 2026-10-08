# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

継続作業は[HANDOFF.md](HANDOFF.md)、次のコンペにも使う実験原則・知見は[ML_PLAYBOOK.md](ML_PLAYBOOK.md)。

Public最高は **0.96013**。[31](notebooks/31_CPU_Capacity_Finalize.ipynb)と[39](notebooks/39_CPU_Original_Model_Finalize.ipynb)で同じ表示スコアでした。39では元データモデル特徴量は採用されませんでした。[31の結果](reports/cpu_capacity_finalize_v1.json)・[39の結果](reports/cpu_original_model_finalize_v1.json)。Privateは未確認です。

[34・3seed混合](notebooks/34_CPU_Seed_Average_Blend.ipynb)は固定比率のOOF差 **+0.00005485**、5foldとも改善。[結果](reports/cpu_seed_average_blend_v1.json)。提出への効果は未検証です。

次は[40_CPU_Seed_Average_Finalize](notebooks/40_CPU_Seed_Average_Finalize.ipynb)。新しいKaggle Notebookに取り込み、Inputは競技データのみ。CPU・Internet=Offで **Save Version → Save & Run All**。LGB63葉・距離TE/乗客構成/頻度を3seedで等しく平均し、CatBoostのraw/TE・回数・粗い比率をinnerで固定。5-fold平均から`/kaggle/working/submission.csv`を1個生成します。過去のOOFは不要で、同一設定のキャッシュは再利用します。

特徴量・学習回数・比率はinnerで固定。TEと事前平均はfit内cross-fitting、統計もfit内のみ。sealedは再評価しません。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)、[元データ監査](reports/cpu_original_data_audit_v1.json)、[出典](reports/original_source_review.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
