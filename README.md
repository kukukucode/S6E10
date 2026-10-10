# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

Public最高は **0.96013**。[31](notebooks/31_CPU_Capacity_Finalize.ipynb)と[39](notebooks/39_CPU_Original_Model_Finalize.ipynb)で同じ表示スコアでした。39では元データモデル特徴量は採用されませんでした。[31の結果](reports/cpu_capacity_finalize_v1.json)・[39の結果](reports/cpu_original_model_finalize_v1.json)。Privateは未確認です。

[34・3seed混合](notebooks/34_CPU_Seed_Average_Blend.ipynb)は固定比率のOOF差 **+0.00005485**、5foldとも改善。[結果](reports/cpu_seed_average_blend_v1.json)。提出への効果は未検証です。

[40_CPU_Seed_Average_Finalize](notebooks/40_CPU_Seed_Average_Finalize.ipynb)はKaggle保存済みVersion19で完了。299,844行の提出CSVを生成しました。40の提出スコアは未確認です。

[41・ratingカテゴリ化](notebooks/41_CPU_CatBoost_Rating_Category.ipynb)はユーザー提供ログで5-fold完了。事前のinnerルールは全foldで数値rating版を選択。カテゴリ化のCat単体差は **-0.00034226**、固定25%混合差は **-0.00003733**、選択手順の差は0でした。[結果と証拠範囲](reports/cpu_cat_rating_category_v1.json)。

[42・39交差](notebooks/42_CPU_CatBoost_Rating_Crosses.ipynb)は5-fold完了。Cat単体差 **+0.00018174**、固定25%混合差 **+0.00004195**、inner選択手順の差 **+0.00003914**。innerはfold0/2で交差を採用し、CPU時間は約4時間41分でした。ユーザーログとGitHubのKaggle Version22 export出力は一致します。予測配列・manifest・cacheの実バイトは未監査です。[結果と証拠範囲](reports/cpu_cat_rating_crosses_v1.json)。

次は[43_GPU_Cat_Logit_LR_Stack](notebooks/43_GPU_Cat_Logit_LR_Stack.ipynb)。**GPU T4・Internet=Off**、競技データのみ。CatBoostはGPU device0、LGBとLRはCPU。3種類の確率（LGB3seed等重み平均・Cat数値・Cat39交差）にlogit/L2 LRを適用し、同じベース予測の粗い混合と比較します。Cは0.01/0.1/1/10、innerで0.00005を超えて改善した場合だけLRを選択。

inner fit内とouter fit内で別々の3-foldベースOOFを生成。各meta検証行を除外した範囲内で回数を選び、固定回数で再fitします。full-baseの回数はinner-metaの局所回数の整数中央値です。**新規outer foldあたり70ベースfit**が必要なため、GPU合成smoke後、既定の`FOLDS=[0]`で収束・時間を確認してから、同じ設定で`FOLDS=None`へ進みます。**Save Version → Save & Run All**でOutputを保存。保存済み43 OutputをInputに追加し`RESUME_RUN`へ実フォルダを指定すれば、完全一致するキャッシュを再利用できます。GPU未対応やキャッシュ不整合では停止し、CPUへ自動変更しません。

43はGPU border128/Borders CTRと新しいround選択手順を使うため、42のCPUスコアとの差を直接の採用根拠にはしません。42の通常OOFはstack学習へ流用せず、sealed評価・提出CSVは作りません。実際のGPU動作と所要時間はKaggle pilotで確認します。[固定した比較計画](reports/logit_lr_stack_plan_v1.json)。

特徴量・学習回数・比率はinnerで固定。TEと事前平均はfit内cross-fitting、統計もfit内のみ。sealedは再評価しません。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)、[元データ監査](reports/cpu_original_data_audit_v1.json)、[出典](reports/original_source_review.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
