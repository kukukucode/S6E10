# S6E10

航空会社の満足度予測。まずCPUでデータ診断を行います。

Kaggle: `01_Data_Audit.ipynb`をGitHubから取り込み、S6E10の競技データをInputに追加してRun All。AcceleratorはNone、InternetはOff。元データのInputは任意です。

ローカル:
```sh
python -m pip install -r requirements-tested.txt
python -m s6e10.audit --data data/competition --original data/original/data.csv
python -m unittest discover -s tests -v
```

診断結果は`artifacts/audit/audit.json`と`audit.md`。元データがなければ`--original`を省略できます。データ・キャッシュはGit対象外です。CIはCPUでテストとNotebookの同期を確認します。

初回の集計は`reports/data_audit.json`。学習699,635行・テスト299,844行、満足44.36%。各列のtrain/test分布差は小さく、元データとは遅延・飛行距離の分布が異なります。サービス評価0は未評価です。

次はIDを除いた生特徴量のCPU LightGBMを層化5-foldで検証します。欠損は保持し、元データの追加や特徴量変更は基準モデルとは別の比較にします。実験順序は`reports/next_experiments.json`に記録しています。

[Competition](https://www.kaggle.com/competitions/playground-series-s6e10) · [Original data](https://www.kaggle.com/datasets/arseniyshutko/binary-aviation-satisfaction-129k)
