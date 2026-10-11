# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

Public最高は **0.96013**。[31](notebooks/31_CPU_Capacity_Finalize.ipynb)と[39](notebooks/39_CPU_Original_Model_Finalize.ipynb)で同じ表示スコアでした。39では元データモデル特徴量は採用されませんでした。[31の結果](reports/cpu_capacity_finalize_v1.json)・[39の結果](reports/cpu_original_model_finalize_v1.json)。Version18の採点済みCSVをダウンロードしてID・確率・SHA-256を照合済みです。[採点済みCSVの照合](reports/scored_v18_submission_audit.json)。Privateは未確認です。

[34・3seed混合](notebooks/34_CPU_Seed_Average_Blend.ipynb)は固定比率のOOF差 **+0.00005485**、5foldとも改善。[結果](reports/cpu_seed_average_blend_v1.json)。提出への効果は未検証です。

[40_CPU_Seed_Average_Finalize](notebooks/40_CPU_Seed_Average_Finalize.ipynb)はKaggle保存済みVersion19で完了。299,844行の提出CSVを生成しました。40の提出スコアは未確認です。

[41・ratingカテゴリ化](notebooks/41_CPU_CatBoost_Rating_Category.ipynb)はユーザー提供ログで5-fold完了。事前のinnerルールは全foldで数値rating版を選択。カテゴリ化のCat単体差は **-0.00034226**、固定25%混合差は **-0.00003733**、選択手順の差は0でした。[結果と証拠範囲](reports/cpu_cat_rating_category_v1.json)。

[42・39交差](notebooks/42_CPU_CatBoost_Rating_Crosses.ipynb)は5-fold完了。Cat単体差 **+0.00018174**、固定25%混合差 **+0.00004195**、inner選択手順の差 **+0.00003914**。innerはfold0/2で交差を採用し、CPU時間は約4時間41分でした。ユーザーログとGitHubのKaggle Version22 export出力は一致します。予測配列・manifest・cacheの実バイトは未監査です。[結果と証拠範囲](reports/cpu_cat_rating_crosses_v1.json)。

[43・logit LR stacking](notebooks/43_GPU_Cat_Logit_LR_Stack.ipynb)は5-fold完了、保存Version24のOutputアーカイブを監査済み。粗い混合AUC **0.96009827**に対しLR差 **−0.00001129**、inner選択手順の差 **−0.00000401**でした。所要約89分23秒。LRは採用せず、提出構成を維持します。[結果と証拠範囲](reports/logit_lr_stack_result_v1.json)。

[44・LGB 63/127葉](notebooks/44_GPU_Cat_LGB_Capacity_127.ipynb)は保存Version26のログで5fold完了。共通Cat混合の127葉差は **+0.00003925**、inner選択手順の差は **−0.00000761**でした。選択手順の改善は確認できず、127葉を全体採用しません。保存Version26の全Outputを監査し、80本の予測cache・40件のinner回数・全5foldのlockと559,708×7 OOFを再現しました。[保存Outputの監査](reports/gpu_lgb_capacity127_output_audit_v1.json)。

次は[45・LGB63正則化](notebooks/45_CPU_LGB_Regularization.ipynb)。CPU・Internet=Off、競技データのみ。最小葉件数100/L2=1を基準に、件数だけ300、L2だけ5の3候補を比較します。特徴量・学習率0.05・3seed等重みは共通です。候補ごとのinner平均AUCで最大改善が0.00005を超えた場合だけ採用し、outerはinnerで固定した回数で学習します。[固定した計画](reports/lgb_regularization_plan_v1.json)。

45は1fold18fit、全5fold90fit。既定は`FOLDS=None`、時間確認は`FOLDS=[0]`。pilotのスコアで候補を落としません。**Save Version → Save & Run All**でOutputを保存。LGB部分の比較なので、改善時はCatを含む提出構成で改めて検証します。sealed評価・提出CSVはありません。

[46・正則化と共通Catの混合](notebooks/46_Regularization_Shared_Cat_Blend.ipynb)は、完全な44/45 Outputを使う学習なしの比較です。両方の全cache・分割・パラメータ・回数・lock・OOFを検査し、実行環境の違いを記録して予測だけを混ぜます。基準LGBのinnerでCat view/比率を選び、3候補に同じCat予測を共有します。最良候補のinner混合差が0.00005を超える場合だけ採用、その他は基準です。45の全結果が揃ってから実行します。[固定した計画](reports/regularization_shared_cat_plan_v1.json)。

特徴量・学習回数・比率はinnerで固定。TEと事前平均はfit内cross-fitting、統計もfit内のみ。sealedは再評価しません。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](reports/experiment_queue.json)、[元データ監査](reports/cpu_original_data_audit_v1.json)、[出典](reports/original_source_review.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。
