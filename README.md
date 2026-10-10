# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

Public最高は **0.96013**。[31](notebooks/31_CPU_Capacity_Finalize.ipynb)と[39](notebooks/39_CPU_Original_Model_Finalize.ipynb)で同じ表示スコアでした。39では元データモデル特徴量は採用されませんでした。[31の結果](reports/cpu_capacity_finalize_v1.json)・[39の結果](reports/cpu_original_model_finalize_v1.json)。Privateは未確認です。

[34・3seed混合](notebooks/34_CPU_Seed_Average_Blend.ipynb)は固定比率のOOF差 **+0.00005485**、5foldとも改善。[結果](reports/cpu_seed_average_blend_v1.json)。提出への効果は未検証です。

[40_CPU_Seed_Average_Finalize](notebooks/40_CPU_Seed_Average_Finalize.ipynb)はKaggle保存済みVersion19で完了。299,844行の提出CSVを生成しました。40の提出スコアは未確認です。

[41・ratingカテゴリ化](notebooks/41_CPU_CatBoost_Rating_Category.ipynb)はユーザー提供ログで5-fold完了。事前のinnerルールは全foldで数値rating版を選択。カテゴリ化のCat単体差は **-0.00034226**、固定25%混合差は **-0.00003733**、選択手順の差は0でした。[結果と証拠範囲](reports/cpu_cat_rating_category_v1.json)。

[42・39交差](notebooks/42_CPU_CatBoost_Rating_Crosses.ipynb)は5-fold完了。Cat単体差 **+0.00018174**、固定25%混合差 **+0.00004195**、inner選択手順の差 **+0.00003914**。innerはfold0/2で交差を採用し、CPU時間は約4時間41分でした。ユーザーログとGitHubのKaggle Version22 export出力は一致します。予測配列・manifest・cacheの実バイトは未監査です。[結果と証拠範囲](reports/cpu_cat_rating_crosses_v1.json)。

[43・logit LR stacking](notebooks/43_GPU_Cat_Logit_LR_Stack.ipynb)は5-fold完了、保存Version24のOutputアーカイブを監査済み。粗い混合AUC **0.96009827**に対しLR差 **−0.00001129**、inner選択手順の差 **−0.00000401**でした。所要約89分23秒。LRは採用せず、提出構成を維持します。[結果と証拠範囲](reports/logit_lr_stack_result_v1.json)。

次は[44・LGB 63/127葉](notebooks/44_GPU_Cat_LGB_Capacity_127.ipynb)。**GPU T4・Internet=Off**、Inputは競技データのみ。CatはGPU device0、LGBは同じCPU設定。特徴量・学習率・正則化・3seed等重みを固定し、葉数だけ変えます。Catの数値/39交差予測を両容量で共有し、63葉のinnerで選んだview・混合比率も共通にします。127葉のinner混合差が0.00005を超えた場合だけ採用、その他は63葉。全モデルの回数と選択をlockしてからouterを固定回数で学習します。[固定した比較計画](reports/lgb_capacity127_plan_v1.json)。

44は**新規outer foldあたり16fit（LGB12・Cat4）**。まず既定の`FOLDS=[0]`で動作・収束・時間を確認し、設定を変えず`FOLDS=None`で5-foldへ進みます。pilotスコアで候補は落としません。**Save Version → Save & Run All**でOutputを保存。Draftで実行した場合はQuick SaveでOutputも保存してください。保存済み44のみ`RESUME_RUN`で互換cacheを再利用できます。GPU不在・回数上限・cache不整合は停止し、自動CPU変更はありません。43とround選択が異なるため直接の差を容量効果として扱いません。sealed評価・提出CSVはありません。

特徴量・学習回数・比率はinnerで固定。TEと事前平均はfit内cross-fitting、統計もfit内のみ。sealedは再評価しません。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)、[元データ監査](reports/cpu_original_data_audit_v1.json)、[出典](reports/original_source_review.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
