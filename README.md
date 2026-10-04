# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)。学習・提出はKaggleでユーザーが実行します。

**次の確認：** [12_CPU_OOF_Diagnostics](notebooks/12_CPU_OOF_Diagnostics.ipynb)。Accelerator=None、Internet=Off。競技データと完了済み07のNotebook OutputをInputに追加。最初の`preflight`で場所・完了fold数・不足ファイルを確認し、揃っていれば追加学習なしで相関・属性別指標を集計JSONへ保存します。`OOF_RUN=None`は完了済み07→05の順で検出。提出用08のCSVはOOFではありません。完了Outputが残っていなければ診断を保留し、自動再学習はしません。

**現在の提出構成：** [08_CPU_CatBoost_Finalize](notebooks/08_CPU_CatBoost_Finalize.ipynb)。競技Inputのみ、CPU・Internet不要。ユーザー報告Public **0.95840**。比率を維持し、09は不採用、10は保留、11は不採用です。

| Notebook | 用途 |
|---|---|
| [01](notebooks/01_Data_Audit.ipynb) / [02](notebooks/02_CPU_Baseline.ipynb) | データ診断 / 基準モデル |
| [03](notebooks/03_Nested_Rating_Comparison.ipynb) / [04](notebooks/04_Sealed_Finalize.ipynb) | 評価値の表現比較 / 固定後の参考評価・提出 |
| [05](notebooks/05_CPU_Model_Comparison.ipynb) / [06](notebooks/06_CPU_Blend_Finalize.ipynb) | LGB・XGB比較 / 提出 |
| [07](notebooks/07_CPU_CatBoost_Comparison.ipynb) / [08](notebooks/08_CPU_CatBoost_Finalize.ipynb) | CatBoost追加比較 / 提出 |
| [09](notebooks/09_CPU_Passenger_Interactions.ipynb) / [10](notebooks/10_CPU_Delay_Structure.ipynb) / [11](notebooks/11_CPU_Distance_Representation.ipynb) | 交差特徴 / 遅延 / 距離の固定比較 |
| [12](notebooks/12_CPU_OOF_Diagnostics.ipynb) | 保存済みOOF診断、追加学習なし |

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
