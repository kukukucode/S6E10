# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)。学習・提出はKaggleでユーザーが実行します。

**次の操作：** [13_CPU_Complete_OOF](notebooks/13_CPU_Complete_OOF.ipynb)を取り込み、競技データだけをInputに追加。Accelerator=None、Internet=Offで **Save Version → Save & Run All**。既存07と同じ設定で全5-foldを最初から作ります。保存版Outputの`summary.json`が`status=complete`・`completed_folds=5`になり、`predictions.npz`があることを確認してください。過去のVersion 3は1/5-foldでした。

その完了Versionを[12_CPU_OOF_Diagnostics](notebooks/12_CPU_OOF_Diagnostics.ipynb)のAdd Input → Notebook Outputで追加し、競技データも追加。CPU・Internet不要で、データ・コード・分割・予測hashを照合して相関・属性別指標を集計JSONに保存します。`OOF_RUN=None`は完了済み07形式（13も同形式）→05の順で検出。複数ある場合は正確なRUNフォルダーを指定。12は学習せず、提出用08のCSVはOOFとして使えません。

12は保存されたLGB float64・XGB float32の型を保って選択AUCを再計算します。旧12の`OOF inner predictions disagree`は型変換で発生する場合があり、修正版12を取り込んで同じ13 Outputを使えば再学習は不要です。集計保存先は`s6e10_cpu_oof_diagnostics_v3`。

**現在の提出構成：** [08_CPU_CatBoost_Finalize](notebooks/08_CPU_CatBoost_Finalize.ipynb)。競技Inputのみ、CPU・Internet不要。ユーザー報告Public **0.95840**。比率を維持し、09は不採用、10は保留、11は不採用です。

| Notebook | 用途 |
|---|---|
| [01](notebooks/01_Data_Audit.ipynb) / [02](notebooks/02_CPU_Baseline.ipynb) | データ診断 / 基準モデル |
| [03](notebooks/03_Nested_Rating_Comparison.ipynb) / [04](notebooks/04_Sealed_Finalize.ipynb) | 評価値の表現比較 / 固定後の参考評価・提出 |
| [05](notebooks/05_CPU_Model_Comparison.ipynb) / [06](notebooks/06_CPU_Blend_Finalize.ipynb) | LGB・XGB比較 / 提出 |
| [07](notebooks/07_CPU_CatBoost_Comparison.ipynb) / [08](notebooks/08_CPU_CatBoost_Finalize.ipynb) | CatBoost追加比較 / 提出 |
| [09](notebooks/09_CPU_Passenger_Interactions.ipynb) / [10](notebooks/10_CPU_Delay_Structure.ipynb) / [11](notebooks/11_CPU_Distance_Representation.ipynb) | 交差特徴 / 遅延 / 距離の固定比較 |
| [12](notebooks/12_CPU_OOF_Diagnostics.ipynb) | 保存済みOOF診断、追加学習なし |
| [13](notebooks/13_CPU_Complete_OOF.ipynb) | 既存07設定で全5-fold OOFを作り、12へ引き継ぐ |

Notebookはコード内蔵なのでGitHubから単体取り込みできます。比較は`FOLDS=[0]`で収束・時間確認→同じSession/RUNで`FOLDS=None`。候補・反復数・比率はinnerのみで選択し、outer・Publicでは再調整しません。sealedとcross-fittingを保ち、データ・コード・分割・予測hashで再利用を確認します。過去に評価した行のため、独立した未使用評価やselection biasゼロは主張しません。

**05・07の引き継ぎ：** `status=complete`・全fold完了を確認→Sessionを終了する前にOutputを保存→保存版のOutputタブでRUNフォルダーと`summary.json`・`predictions.npz`を確認→次のNotebookのAdd Input → Notebook OutputでそのVersionを追加。DraftのログやGitHubのipynbだけでは予測ファイルを引き継げません。実行後の案内はSession内のファイル確認であり、Kaggleへの保存完了を保証しません。

| 配置 | 内容 |
|---|---|
| `notebooks/` | Kaggle実行入口 |
| `s6e10/` | データ・分割・特徴量・学習・評価・成果物・診断の実装 |
| `reports/` | 集計結果・実験計画・参考仮説。生データや行単位予測は含みません |
| `tests/` | 合成データでの動作・リーク防止・キャッシュ検証 |
| `build_notebooks.py` | 実装をNotebookへ埋め込む生成器 |

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIはCPUで構文・全テスト・Notebook同期を確認します。実装変更後は`python build_notebooks.py`で再生成。データ・キャッシュ・CSVはGit対象外です。
