# S6E10

航空会社の満足度予測。まずCPUでデータ診断を行います。

Kaggle: `01_Data_Audit.ipynb`をGitHubから取り込み、S6E10の競技データをInputに追加してRun All。AcceleratorはNone、InternetはOff。元データのInputは任意です。

ローカル:
```sh
python -m pip install -r requirements-tested.txt
python -m s6e10.audit --data data/competition --original data/original/data.csv
python -m s6e10.train --data data/competition --folds 0
python -m s6e10.train --data data/competition
python -m unittest discover -s tests -v
```

診断結果は`artifacts/audit/audit.json`と`audit.md`。元データがなければ`--original`を省略できます。データ・キャッシュはGit対象外です。CIはCPUでテストとNotebookの同期を確認します。

初回の集計は`reports/data_audit.json`。学習699,635行・テスト299,844行、満足44.36%。各列のtrain/test分布差は小さく、元データとは遅延・飛行距離の分布が異なります。サービス評価0は未評価です。

基準モデルは`02_CPU_Baseline.ipynb`。CPU・Internet不要で、IDを除いた生特徴量のLightGBMを層化5-foldで検証します。初回の時間測定は`FOLDS=[0]`、全foldは`FOLDS=None`。欠損は保持し、元データの追加や特徴量変更は別の比較にします。実験順序は`reports/next_experiments.json`に記録しています。

fold予測は`artifacts/lgb_raw_seed42`に保存・再利用します。入力・コード・設定・ライブラリが変わった場合は別の出力フォルダーを使ってください。ローカルは既定で提出CSVを作らず、Kaggle Notebookは全fold完了時だけ`/kaggle/working/submission.csv`を作ります。学習上限到達は`hit_round_cap`に記録します。

基準モデルの5-fold OOF AUCは**0.958649**。ローカルCPU・4 threadsで各foldの前処理・学習・予測・評価の合計は337.5秒、最適反復数は813–1089で全foldがearly stoppingしました。集計は`reports/lgb_raw_seed42.json`、再現設定は`reports/lgb_raw_seed42_manifest.json`。ユーザー報告のKaggle実行は約347.7秒、提出Scoreは0.95813（Private欄は未確認）。次は評価値のカテゴリ化と「0＝未評価」の扱いを比較します。

評価値の比較は`03_Nested_Rating_Comparison.ipynb`。固定20%をsealedに隔離し、残りの外側5-foldの各学習部分で3案を選択。外側はearly stoppingにも選択にも使いません。既定の`FOLDS=[0]`は時間確認、全体は`FOLDS=None`。特徴量にラベル・IDは使わず、カテゴリは学習fold内で確定します。候補・分割・設定・データ・コード・ライブラリの同一性をhashとmanifestで確認し、途中結果を再利用します。

候補を評価・提出する場合は`04_Sealed_Finalize.ipynb`に競技データと03のOutputを追加。development内だけで案と反復数をロック→sealed参考評価を一度保存→固定設定で全学習行を使う5-foldアンサンブル→提出CSVの順です。既に基準モデルOOFで見た行なので、完全に未使用のholdoutやselection biasゼロとは主張しません。外側・sealed・Public Scoreでこの実験を再調整しません。

固定したnested手順のdevelopment OOFはraw **0.958233**→選択手順 **0.958263**（+0.0000305、2-fold改善・3-fold同じ）。559,708行のdevelopmentでの対比較なので、全行の基準OOFとは直接比較しません。CPU処理の合計は795.2秒。集計は`reports/nested_ratings_v1.json`。小さな差で、Leaderboard改善は未確認です。基準モデル02は保持しています。

development内で0の欠損化＋未評価フラグ・1231反復をロック。sealed参考AUCはraw 0.958757→選択案0.958778（+0.0000208）。ロックと参考評価は`reports/nested_ratings_v1_selection.json`・`reports/nested_ratings_v1_sealed.json`。この結果で再調整せず、全行での最終学習・CSV生成はKaggleの04で行います。

[Competition](https://www.kaggle.com/competitions/playground-series-s6e10) · [Original data](https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k)

次のモデル比較は`05_CPU_Model_Comparison.ipynb`。CPU・Internet不要、競技データだけをInputに追加。生特徴量のLightGBMとXGBoost、固定5通りの混合をnestedで比較します。比率と反復数は内側だけで選択し、sealedは評価しません。既定は1-foldの収束・時間確認、全体は`FOLDS=None`。提出CSVは作りません。rating案のKaggle提出はPublic 0.95806（基準0.95813）；この結果で既存のrating実験を再調整しません。

05のユーザー報告結果は混合OOF **0.958523**、LightGBM比+0.000291（全5-fold改善）。集計は`reports/cpu_diversity_v1.json`。提出用は`06_CPU_Blend_Finalize.ipynb`：CPU・Internet不要、競技データだけを追加。05 Output不要。development内側だけで最終比率・反復数をロックし、固定5-foldで`/kaggle/working/submission.csv`を生成。sealedを再評価せず、外側の最適foldや比率の平均は選択に使いません。実行・提出はユーザー側で行います。

次は`07_CPU_CatBoost_Comparison.ipynb`。CPUで既存混合へのCatBoost追加を同じnested分割で比較。`FOLDS=[0]`→`None`、競技Inputだけで実行可能。05 Outputの再利用は任意で`PRIOR_BASE_RUN`に指定します。提出CSVは生成しません。混合モデルのPublic 0.95829はユーザー報告として記録し、Notebook版・CSV hashは未確認です。

07のユーザー報告は追加混合OOF **0.958579**（既存比+0.00005595、3-fold改善・2-fold同じ）。`08_CPU_CatBoost_Finalize.ipynb`はCPU・Internet不要・競技Inputだけで、development内側から最終比率・反復数をロックして固定5-foldの`submission.csv`を作ります。追加学習なしで`submission_base.csv`も保存し、同一CSVなら表示します。CatBoost比率0なら最終CatBoostを省きます。実行・提出はユーザー側です。

08のPublicはユーザー報告 **0.95840**。比率は固定して保持。次は`09_CPU_Passenger_Interactions.ipynb`で、生特徴量と旅客属性×評価の4交差カテゴリ追加をLightGBMだけでnested比較します。CPU・Internet不要・競技Inputのみ、`FOLDS=[0]`→同じSession/RUNで`None`。CSVは作らず、混合全体への効果はこの段階では未確認です。

09は全5-foldでrawを維持し、nested改善0。次は`10_CPU_Delay_Structure.ipynb`で遅延差・遅延有無・到着欠損を同じCPU比較で検証します。競技Inputのみ、`FOLDS=[0]`→同じSession/RUNで`None`。欠損を遅延なしに置き換えず、混合比率・採用閾値は変更しません。CSVは生成せず、実行はユーザー側です。

10はnested +0.00001215（1-fold改善・1悪化・3同点）で保留。次は`11_CPU_Distance_Representation.ipynb`：距離のカテゴリ・学習fold内の出現頻度を追加するCPU比較です。語彙・頻度はfit内のみ、元の距離・モデル・閾値を保持。競技Inputだけで`FOLDS=[0]`→同じSession/RUNで`None`。CSVなし、実行はユーザー側。08の提出構成を維持します。
