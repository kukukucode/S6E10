# 実験履歴（2026-10-15時点）

README整理前の記録です。現在の概要は[README](../../../README.md)を参照してください。

# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験・提出コード。

Public最高は **0.96049**（[61の追加5候補と採点CSV監査](../../results/tabm_more_submission_poc_result_v1.json)）。順位平均75%が60の確率平均75% **0.96047**から **+0.00002**改善しました。[60の固定比率PoCと監査](../../results/tabm_saved_blend_poc_result_v1.json)も保持しています。60の確率平均75%候補は59の50%混合 **0.96043**から **+0.00004**改善しました。59の[監査・提出結果](../../results/tabm_seed_submission_result_v1.json)も保持しています。59はStage56の **0.96035**から **+0.00008**でした。60はStage56から **+0.00012**、さらに以前の最高は **0.96013**です。[31](../../../notebooks/archive/31_CPU_Capacity_Finalize.ipynb)と[39](../../../notebooks/archive/39_CPU_Original_Model_Finalize.ipynb)で同じ表示スコアでした。39では元データモデル特徴量は採用されませんでした。[31の結果](../../results/cpu_capacity_finalize_v1.json)・[39の結果](../../results/cpu_original_model_finalize_v1.json)。Version18の採点済みCSVをダウンロードしてID・確率・SHA-256を照合済みです。[採点済みCSVの照合](../../audits/scored_v18_submission_audit.json)。Privateは未確認です。

[10月14日のSandbox討論](../research/ai_benchmark_sandbox_review_2026-10-14.md)を受け、[57・モデルseed診断](../../../notebooks/archive/57_GPU_TabM_Member_Seed_Diagnostic.ipynb)は保存Version1で完了し、全Outputを監査しました。[事前計画](../../plans/tabm_member_seed_diagnostic_plan_v1.json)どおり、55 Version3の分割・前処理seed42〜46・38epoch・混合比率・runtimeを維持してモデルseedだけ9001〜9005に変更。5モデル平均の混合AUCは **0.96015633 → 0.96026067（+0.00010434）**、TabM単体の平均は **0.95982155 → 0.96002713（+0.00020558）** でした。新規学習はTabM5本のみ、保存実行は約29分30秒。全34実行ファイル・43同梱ソース・参照55の全モデル・前処理・分割・lockを監査し、平均予測とAUCを独立に再計算しました。個別5memberも改善しましたが、共通の評価行を使うため独立な5回の確認ではありません。探索的な正の結果であり、本採用には別途固定したcalibrationでの選択・nested評価が必要です。乱数軌道の変更とGPU非決定性もあるため、改善を分散効果だけに帰属させません。57では評価値からseedや比率を調整せず、提出・最終2枠を維持しました。[結果と監査範囲](../../results/tabm_member_seed_diagnostic_result_v1.json)。少数の行内rating集約は次の別仮説として残します。

ユーザーの提出まで進める指示により、[58・共通LGBのCPU学習](../../../notebooks/58_CPU_TabM_Seed_Ensemble_Core.ipynb)と[59・seed選択と提出用GPU学習](../../../notebooks/59_GPU_TabM_Seed_Selection_Finalize.ipynb)を実装し、[事前計画](../../plans/tabm_seed_selection_finalize_plan_v1.json)を固定しました。選択用の行を全calibration memberの学習・前処理・round/epoch調整から除外し、さらに内側で回数を固定。現行のLGB37.5%・numeric Cat12.5%・TabM50%を維持し、seed42と9001〜9005の各5モデル平均を比較します。混合AUC差が0.00005超の場合だけ分散seedを選択し、それ以外はseed42。選択lock後にGPUの最終学習を行い、全5member完了時のみCSVを生成します。共通の最終LGBはseed選択と独立にCPUで先に作り、test予測を選択に使いません。58は新規LGB33本、59はCat11本・TabM16本です。これは一つのglobal nested calibration手順であり、新しい5 outer-fold OOFや独立な再確認とは呼びません。2GPUの別プロセスで乱数を分離し、60分のGPU実行予算に近づいた場合は不足fitの開始前に停止します。途中CSVは生成せず、同一source・入力・runtime・参照を監査できた自身の保存Outputからのみ再開します。58は保存Version1/script358241861で全33本を完了（460秒）し、全137実行ファイル・43同梱ソース・モデル・前処理・分割・lock・予測平均を監査済みです。[CPU結果と監査](../../results/tabm_seed_cpu_core_result_v1.json)。59も同じ58の保存Versionを入力に、Version1/script358246388で全27 GPU fitを完了（55分58秒）。内側の調整はTabM29epoch・numeric Cat1538回を固定しました。選択用の5モデル平均混合AUCはseed42 **0.96010457**、分散seed **0.96008183**（差 **−0.00002274**）で、事前の採用条件を満たさず基準seed42を選択。全146実行ファイル・43同梱ソース・モデル・前処理・分割・lock・予測平均・CSVを監査し、299,844行の採点済みCSVとの完全一致も確認しました。[保存Outputと監査範囲](../../results/tabm_seed_selection_finalize_result_v1.json)。ローカルのAUC再計算に1 ULP（1.11e-16）の差があったため、そのAUCだけ既存の1e-15許容誤差を適用し、選択・差・閾値・依存ハッシュとCSV bytesは完全一致で確認。保存sourceやlockは変更していません。実提出のPublicは **0.96043**、Stage56から **+0.00008**。基準seed42と新しい29epochの提出であり、分散seedを採用した改善やseedだけの因果効果とは呼びません。Privateは未確認、Publicからの再調整はありません。

[34・3seed混合](../../../notebooks/archive/34_CPU_Seed_Average_Blend.ipynb)は固定比率のOOF差 **+0.00005485**、5foldとも改善。[結果](../../results/cpu_seed_average_blend_v1.json)。提出への効果は未検証です。

[40_CPU_Seed_Average_Finalize](../../../notebooks/archive/40_CPU_Seed_Average_Finalize.ipynb)はKaggle保存済みVersion19で完了。299,844行の提出CSVを生成しました。40の提出スコアは未確認です。

[41・ratingカテゴリ化](../../../notebooks/archive/41_CPU_CatBoost_Rating_Category.ipynb)はユーザー提供ログで5-fold完了。事前のinnerルールは全foldで数値rating版を選択。カテゴリ化のCat単体差は **-0.00034226**、固定25%混合差は **-0.00003733**、選択手順の差は0でした。[結果と証拠範囲](../../results/cpu_cat_rating_category_v1.json)。

[42・39交差](../../../notebooks/archive/42_CPU_CatBoost_Rating_Crosses.ipynb)は5-fold完了。Cat単体差 **+0.00018174**、固定25%混合差 **+0.00004195**、inner選択手順の差 **+0.00003914**。innerはfold0/2で交差を採用し、CPU時間は約4時間41分でした。ユーザーログとGitHubのKaggle Version22 export出力は一致します。予測配列・manifest・cacheの実バイトは未監査です。[結果と証拠範囲](../../results/cpu_cat_rating_crosses_v1.json)。

[43・logit LR stacking](../../../notebooks/archive/43_GPU_Cat_Logit_LR_Stack.ipynb)は5-fold完了、保存Version24のOutputアーカイブを監査済み。粗い混合AUC **0.96009827**に対しLR差 **−0.00001129**、inner選択手順の差 **−0.00000401**でした。所要約89分23秒。LRは採用せず、提出構成を維持します。[結果と証拠範囲](../../results/logit_lr_stack_result_v1.json)。

[44・LGB 63/127葉](../../../notebooks/archive/44_GPU_Cat_LGB_Capacity_127.ipynb)は保存Version26のログで5fold完了。共通Cat混合の127葉差は **+0.00003925**、inner選択手順の差は **−0.00000761**でした。選択手順の改善は確認できず、127葉を全体採用しません。保存Version26の全Outputを監査し、80本の予測cache・40件のinner回数・全5foldのlockと559,708×7 OOFを再現しました。[保存Outputの監査](../../audits/gpu_lgb_capacity127_output_audit_v1.json)。

[45・LGB63正則化](../../../notebooks/archive/45_CPU_LGB_Regularization.ipynb)は実データで全5fold・90fit完了。基準AUC **0.96013641**、inner選択手順の差 **+0.00001870**でした。CPU学習時間の合計は約50分40秒です。[結果と監査範囲](../../results/lgb_regularization_result_v1.json)。

[46・正則化と共通Catの混合](../../../notebooks/archive/46_Regularization_Shared_Cat_Blend.ipynb)も完了。44/45の全予測・分割・回数・選択lock・OOFを監査し、学習なしで混合しました。基準AUC **0.96022869**、inner選択手順 **0.96025997**、差 **+0.00003128**（2勝・0敗・3引き分け）です。両producerの実行環境の違いも記録しています。[結果](../../results/regularization_shared_cat_result_v1.json)。

[47・GPU Catと正則化の提出用学習](../../../notebooks/archive/47_GPU_Cat_Regularization_Finalize.ipynb)は保存Version 4で全5foldを完了し、Public **0.95997**でした。既存ベスト **0.96013**から **−0.00016**です。global innerは基準LGB・数値Cat25%を選択。実際に採点された299,844行のCSVをダウンロードし、producerのハッシュ・ID順序・有限確率を確認しました。全保存Outputの独立照合は残っています。以前のDraft生成CSVとは別の実行で、GPU Catの回数も異なります。[結果と監査範囲](../../results/regularization_finalize_result_v1.json)。

[48・LGB63の学習率比較](../../../notebooks/archive/48_CPU_LGB_Learning_Rate.ipynb)は実データ全5foldを完了し、全129ファイル・予測・分割・回数・選択lockを学習なしで監査しました。基準0.05のAUC **0.96013641**、0.025は **0.96012417**（差 **−0.00001224**）。inner選択は全foldで基準を維持し、選択手順の差は0でした。45の基準予測と完全一致することを確認し、新規30fit、基準30fitを再利用。新規モデル処理時間の合計は約32分40秒です。Cat混合への寄与は49で検証しました。[結果](../../results/lgb_learning_rate_result_v1.json)。

[49・学習率と共通Catの混合](../../../notebooks/archive/49_Learning_Rate_Shared_Cat_Blend.ipynb)も全5fold完了。44・48と参照45の全予測・分割・回数・lockを照合し、再学習なしで比較しました。基準混合AUC **0.96022869**、0.025は **0.96021183**（差 **−0.00001687**）。innerは全foldで0.05を維持し、選択手順の差は0です。基準予測は46と完全一致。[結果](../../results/learning_rate_shared_cat_result_v1.json)。

[50・距離プロフィール拡張](../../../notebooks/archive/50_CPU_LGB_Profile_Expansion.ipynb)は実データの全5fold・新規30fitを完了し、全129ファイルと参照45を監査しました。評価値13項目・遅延2項目のfit内平均・母標準偏差・平均との差を45列追加しましたが、基準AUC **0.96013641**に対し拡張版は **0.96000453**（差 **−0.00013188**）。innerは全foldで基準を維持しました。新規モデル処理時間の合計は約30分10秒、基準30fitは再利用です。[結果](../../results/profile_expansion_result_v1.json)。

[51・拡張プロフィールと共通Cat混合](../../../notebooks/archive/51_Profile_Expansion_Shared_Cat_Blend.ipynb)も完了。50/44と参照45の全予測・分割・回数・lockを照合し、再学習なしで比較しました。基準混合AUC **0.96022869**、拡張版 **0.96017456**（差 **−0.00005414**）。innerは全foldで基準を維持し、選択手順の差は0。基準予測は46と完全一致しました。この45列追加は採用せず、提出構成を維持します。[結果](../../results/profile_expansion_shared_cat_result_v1.json)。

[Discussionの調査](../research/discussion_review_2026-10-12.md)を踏まえ、50/51でfit内の距離プロフィール拡張を比較しました。52のGPU実測を終え、次は53/54で異なるモデル系統の性能と寄与を検証します。補助モデル特徴量・少量contextのTFM・fold平均を含む評価は別の候補として残します。[異種モデルの事前調査](../research/diverse_model_preflight_2026-10-12.md)も記録しました。最終提出は2枠を考慮し、成績と予測の違いを比較して選びます。

[52・GPU TabM資源パイロット](../../../notebooks/archive/52_GPU_TabM_Resource_Pilot.ipynb)はKaggle保存Version1で完了し、全Outputを監査しました。Tesla T4で358,212行、固定3epochは各約8～9秒、モデル処理約31.7秒、保存版全体約69.2秒。GPU最大使用量は約1.11GB、予約量約2.22GBでした。fit内だけの前処理とPLE数値埋め込みを使用し、公式ソース・Apache2.0ライセンスを同梱。全7実行ファイル・同梱ソース30ファイル・入力・分割・前処理・重み・予測・測定値を照合しました。AUC・採否・提出CSVはありません。pilotの重みを流用せず、別のnested比較で性能と混合寄与を検証します。[事前計画](../../plans/tabm_resource_pilot_plan_v1.json)、[結果と監査範囲](../../results/tabm_resource_pilot_result_v1.json)。

特徴量・学習回数・比率はinnerで固定。TEと事前平均はfit内cross-fitting、統計もfit内のみ。sealedは再評価しません。繰り返し評価したdevelopmentは探索的な結果です。[実験一覧](../../experiment_queue.json)、[元データ監査](../../audits/cpu_original_data_audit_v1.json)、[出典](../../research/original_source_review.json)。

`notebooks/`は実行入口、`s6e10/`は実装、`reports/`は結果・計画、`tests/`は合成データの検証。実データ・CSV・キャッシュはGit対象外です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで全テストとNotebook同期を確認し、別jobで固定PyTorchの実学習・保存・再読込・埋め込みNotebook実行も検証。再生成は`python build_notebooks.py`。一致するKaggle実行ログは保持します。

[53・TabMのnested比較](../../../notebooks/archive/53_GPU_TabM_Nested_Comparison.ipynb)は保存Version1の全5foldを完了し、TabM単体の開発OOF AUCは **0.96006656**、保存実行約65分3秒でした。全69実行ファイル・同梱ソース31ファイル・分割・fit内前処理・重み・epoch選択lock・OOFを監査しました。innerで選んだepochをlockしてからouterを固定回数学習し、outerのラベルを学習へ渡しません。[結果と監査範囲](../../results/tabm_nested_comparison_result_v1.json)。

[54・共通LGB/Catへの混合寄与](../../../notebooks/archive/54_TabM_Shared_Core_Blend.ipynb)も完了。53・45・44の完全な保存予測を監査し、46の基準予測との完全一致を確認して学習なしで混合を再現しました。基準AUC **0.96022869**、固定25% **0.96050996**、事前に固定したinner選択手順 **0.96058051**（差 **+0.00035181**）。比率0/0.1/0.25/0.5/1、inner改善0.00005超のみ採用という手順は実データ学習前に固定済みです。この開発結果は探索的です。54時点ではPublic改善は未確認でしたが、別に固定した56の提出でPublic0.96035を確認しました。[結果](../../results/tabm_shared_core_result_v1.json)、[53事前計画](../../plans/tabm_nested_comparison_plan_v1.json)、[54事前計画](../../plans/tabm_shared_core_plan_v1.json)。

ユーザー指定の[Kaggle AI Benchmark Sandboxを使用し、2モデルの提案を点検](../research/ai_benchmark_sandbox_review_2026-10-12.md)しました。候補の発想と検証設計の補助として扱い、測定結果や採用の根拠には代用しません。

[55・5モデル平均のdevelopment診断](../../../notebooks/archive/55_GPU_TabM_Fold_Average_PoC.ipynb)と[56・TabM混合の提出用学習](../../../notebooks/archive/56_GPU_TabM_Ensemble_Finalize.ipynb)を実装しました。同じcontrollerで、calibrationのinnerだけから全round/epoch・Cat view/比率・TabM比率を固定して5memberを学習します。55はdevelopment outer fold0を全選択・学習から除外し、同じ評価行で基準混合とTabM追加の5平均を診断。56はdevelopmentのみで選択後、全trainの5foldでtestを予測し、全member完了時のみCSVを生成します。53/54のモデルや予測cacheは流用しません。55の実データ実行と保存Output監査は完了しました。56も全5memberの学習・保存OutputとCSVの監査・実提出を完了し、Public0.96035を確認しました。[55事前計画](../../plans/tabm_fold_average_development_plan_v1.json)、[56事前計画](../../plans/tabm_fold_average_final_test_plan_v1.json)。

[55の保存Version3の結果](../../results/tabm_fold_average_development_result_v1.json)：同じdevelopment評価111942行で、基準の5member平均AUC **0.95992667**、TabM追加 **0.96015633**（差 **+0.00022965**）。calibrationのinnerが選んだnumeric Cat25%・TabM50%・38epochを固定し、全5memberを新規学習しました。保存実行は約43分37秒。全141実行ファイルと同梱ソース42ファイル、モデル・fit内前処理・分割・ラベル除外・lock・予測を監査し、5memberの平均とAUCを独立に再計算しました。個別memberも5つとも改善しましたが、共通の評価行を使うため独立な5回の確認ではありません。繰り返し観測したdevelopmentでの探索的な診断です。56では55の比率やepochを流用せず、事前固定したglobal-inner手順を改めて実行しました。

[56の保存Version2とCSVの監査](../../results/tabm_fold_average_final_test_result_v1.json)を完了し、実際に提出したCSVのPublicは **0.96035**、旧ベストVersion18の **0.96013**から **+0.00022**改善しました。保存実行は約41分23秒。全142実行ファイル・同梱ソース42ファイルを監査し、299,844行のID順序・有限確率・5member平均・CSVハッシュを確認しました。56自身のdevelopment innerはnumeric Cat25%・TabM50%・21epochを選択し、全体学習前に固定しました。Cat比率は基準混合内での値で、最終全体比率はLGB37.5%・Cat12.5%・TabM50%です。Public結果を見た比率やepochの変更は行っていません。

56完了時には、最終候補の2枠に **56 Version2（0.96035）** と **S6E10-2 Version18（0.96013）** を選択し、Kaggleを再読み込みして保存を確認しました。旧CSVも保持しています。実test予測のPearson相関は0.999486、順位相関は0.994298、平均絶対確率差は0.006635です。予測の違いは補助情報で、Privateの改善や2候補の最適性を保証するものではありません。[実スコア・CSV識別・2候補の記録](../../results/tabm_fold_average_submission_result_v1.json)。

59完了時の最終2枠は **59 Version1（0.96043）** と **S6E10-2 Version18（0.96013）** でした。新しいNN混合ベストで56を置き換え、構成が異なるGBDTの旧候補を残しました。再読み込み後も両チェックを確認済みで、56と旧18の採点済みCSVは保持しています。59との順位相関は56が0.998846、旧18が0.994435でした。この違いは補助情報で、Privateの改善や2候補の最適性を保証しません。[採点CSV・実スコア・最終2枠](../../results/tabm_seed_submission_result_v1.json)。

GPU枠がない間もPoCを積極的に提出するユーザー方針により、[60・保存予測の比率PoC](../../../s6e10/tabm_blend_poc.py)を実装しました。[固定計画](../../plans/tabm_saved_blend_poc_plan_v1.json)はTabM25%と75%の2候補です。58/59の全保存モデルを監査して50%の採点CSVを完全再現し、同じ5memberの予測から候補CSVを作成しました。再学習・GPU割当はありません。2候補とも試験提出し、最初のPublic結果から次の比率を変更しませんでした。これはユーザーが許可した探索的な提出PoCで、historical calibrationは補助的な記述値です。新しい独立検証やPrivate改善とは呼びません。

60は固定した2候補とも実提出を完了しました。TabM25%（LGB56.25%・Cat18.75%）は **0.96028**、TabM75%（LGB18.75%・Cat6.25%）は **0.96047**。基準50%の **0.96043**に対し、それぞれ **−0.00015 / +0.00004** です。全モデル・回数・5memberは同じで、新規fit・GPU割当は0。25%のPublicを見て75%の比率や予測を変えていません。75%の未提出アップロードが停滞したため、同一CSVを単一エントリZIPに圧縮して転送し、1回の実提出で採点されました。実際に採点されたCSV/ZIPをダウンロードし、両候補299,844行のCSV bytesと事前生成ハッシュの完全一致を確認。元のproducer・計画・manifest・予測・summaryは変更していません。[実スコアと識別・監査範囲](../../results/tabm_saved_blend_poc_result_v1.json)。

60完了時の最終2枠は **60の75%候補（0.96047）** と **S6E10-2 Version18（0.96013）** でした。59を新しいNN混合Publicベストで置き換え、構成が異なるGBDT候補を維持しました。再読み込み後も2/2の両チェックを確認し、59・56・旧18の採点CSVも保持しています。この採用はユーザーが許可したPublic上の探索的な判断で、独立nested評価・統計的有意差・Private改善の確認ではありません。


追加の提出を使うユーザー指示により、[61の別候補群](../../plans/tabm_more_submission_poc_plan_v1.json)を生成・提出前に固定し、全5候補の実提出と採点済みCSVの完全一致確認を完了しました。同じ58/59の5member・seed42・29epochを再利用し、新規fit・GPU割当は0です。確率平均のTabM62.5%は **0.96046**、87.5%は **0.96044**、100%は **0.96035**、順位平均75%は **0.96049**、logit平均75%は **0.96048**。全memberでcore75/25 LGB/CatとNNを混ぜてから平均します。順位版はmember・familyごとにtest全体で同点平均順位を取り、`(rank-.5)/N`へ変換。logit版は固定`1e-6`でclipしたlogitを混ぜてexpitし、最後にmember平均します。rankは確率校正ではなく、query集合に依存する変換です。今回の候補群は60のPublicを受けた探索ですが、61内の結果から後続候補の比率・式は変更せず、calibration AUCによる候補の選別も行っていません。[全5結果と監査範囲](../../results/tabm_more_submission_poc_result_v1.json)。

61完了時の最終2枠は **61の順位平均75%（0.96049）** と **S6E10-2 Version18（0.96013）** でした。全5候補の採点ファイルを照合してから60を置き換え、再読み込み後の2/2保存を確認しました。60・59・56・旧18の採点CSVも保持しています。微小なPublic差による探索的な採用であり、独立nested検証やPrivate改善・統計的有意差は未確認です。

[10月15日の追加検証候補](../research/further_hypotheses_2026-10-15.md)も整理しました。次のCPU仮説は小さな行内rating集約、その次に距離の細かな識別表現・遅延の別表現。GPU回復後は小規模RealMLP/TFMの寄与検証が候補です。最新DiscussionではTFMの特徴量追加・微調整が単体で改善しても、既存stackへの追加寄与はなかったという作者追記を確認したため、高額な微調整より新系統の寄与を先に検証します。これらの新しいモデル・特徴量は調査のみで、まだ実装・学習・予約実行していません。

過学習を抑える次の検証設計を、[Sandboxで2モデルと6ラウンド討論](../research/ai_benchmark_sandbox_protocol_review_2026-10-15.md)しました。最後の2回で重要な設計変更は出ませんでした。順位平均の順序・Cat除去の保存予測4条件、LGBだけに追加するrating集約7条件、事前指定の顧客層別診断に絞っています。Cat/TabMを固定して混合への寄与を測るためGPUは不要で、rating比較は新規LGB90本、実行環境が異なる対照の再学習を含めると105本です。既存2評価集合の22,490行の重複も実配列で確認しました。これらは繰り返し見たdevelopment上の条件付き診断であり、Publicや診断AUCによる自動採用・sealed採点は行いません。今回は設計の討論と記録まで完了し、新規学習・提出・最終2枠の変更はありません。

既存のPublic改善がPrivateで逆転する懸念についても、[Sandboxで別に4ラウンド討論](../research/ai_benchmark_sandbox_private_risk_2026-10-15.md)しました。最も明確なのはPublicを見た採用の反復で、TabM50→75%と順位平均は追加の裏付けが弱い変更です。ただし既存Hの極小差から統計的同等性や75%の有害性は言えず、小さなPublic差はPrivate悪化幅の上限にもなりません。この4ラウンドの時点では維持・rollbackの方針を決めず、学習・追加評価・提出・最終候補の変更も行いませんでした。

その後、[選択方針自体を追加3ラウンドで討論](../research/ai_benchmark_sandbox_private_risk_2026-10-15.md#follow-up-a-submission-selection-policy-chosen-through-discussion)し、両モデルが共通の判断基準を受け入れ、**推奨を59の確率50%＋旧V18**とすることで一致しました。後付けのPublic選択への依存を減らすことを優先した方針判断で、Private優位の実証ではありません。61が実際には強い場合の機会損失も受け入れています。

ユーザーの続行指示後、**現在の最終2枠を59の確率50%（0.96043）＋旧V18（0.96013）に変更しました**。59の保存CSVを採点済みハッシュと再照合し、61を解除して59を選択。再読み込み後の「Selected」表示で2/2・両チェック・正確な保存Versionを確認しました。61を含む採点済みファイルは保持し、追加学習・CSV生成・提出・既存Hでの新規採点はありません。Privateは未確認です。[適用結果と保存確認](../../final_selection_policy_result_2026-10-15.json)。
