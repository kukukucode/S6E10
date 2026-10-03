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

基準モデルの5-fold OOF AUCは**0.958649**。ローカルCPU・4 threadsで各foldの前処理・学習・予測・評価の合計は337.5秒、最適反復数は813–1089で全foldがearly stoppingしました。集計は`reports/lgb_raw_seed42.json`、再現設定は`reports/lgb_raw_seed42_manifest.json`。Kaggleでの時間・Public Scoreは未計測です。次は評価値のカテゴリ化と「0＝未評価」の扱いを同じfoldで比較します。

評価値の比較は`03_Nested_Rating_Comparison.ipynb`。固定20%をsealedに隔離し、残りの外側5-foldの各学習部分で3案を選択。外側はearly stoppingにも選択にも使いません。既定の`FOLDS=[0]`は時間確認、全体は`FOLDS=None`。特徴量にラベル・IDは使わず、カテゴリは学習fold内で確定します。候補・分割・設定・データ・コード・ライブラリの同一性をhashとmanifestで確認し、途中結果を再利用します。

完了後は`04_Sealed_Finalize.ipynb`に競技データと03のOutputを追加。development内だけで案と反復数をロック→sealed参考評価を一度保存→固定設定で全学習行を使う5-foldアンサンブル→提出CSVの順です。既に基準モデルOOFで見た行なので、完全に未使用のholdoutやselection biasゼロとは主張しません。外側・sealed・Public Scoreでこの実験を再調整しません。基準モデルの提出スコアはユーザー報告で0.95813（Private欄は未確認）。

[Competition](https://www.kaggle.com/competitions/playground-series-s6e10) · [Original data](https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k)
