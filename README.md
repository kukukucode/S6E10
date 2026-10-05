# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)。学習・提出はKaggleでユーザーが実行します。

**次の操作：** [19_CPU_CatBoost_Distance_Target_Encoding](notebooks/19_CPU_CatBoost_Distance_Target_Encoding.ipynb)を取り込み、CPU・Internet=Off・競技InputでRun All。`FOLDS=[0]`で収束・時間確認→同じSession/RUNで`FOLDS=None`。rawと距離TE付きCatBoostをinnerで選び、outerでは固定して評価。完了済み13/07 OOFは任意で、照合できたraw outerだけ再利用。旧Cat inner予測はないため再学習します。参照なしでもCatBoostだけ学習。sealed・比率・提出CSVは変更しません。現提出18の混合改善は未測定です。

ユーザー報告では17の両TE混合OOFは **0.959568659**、元の混合から **+0.000989293（5/5-fold改善）**、LGBのみTEから **+0.000219664（4/5-fold改善）**。これは13の旧比率による履歴OOF比較で、18の提出構成を評価した結果ではありません。CPU→必要なGPUの追加比較は[実験一覧](reports/experiment_queue.json)に記載。未実装の候補を含みます。

[12](notebooks/12_CPU_OOF_Diagnostics.ipynb)の診断はユーザーの実行で完了（21.5秒、559,708行）。13が同じDraftの`/kaggle/working/s6e10_cpu_catboost_complete_v1`に残っている場合はInput追加不要です。別Sessionでは完了済み13の保存版Outputが必要。12の保存先は`s6e10_cpu_oof_diagnostics_v3`で、旧版のLGB/XGB型変換による照合エラーを修正済みです。

**現在の提出基準：** [18_CPU_Distance_TE_Finalize](notebooks/18_CPU_Distance_TE_Finalize.ipynb)。ユーザー報告Public **0.95935**（08の0.95840から+0.00095）、CPU実行約14分12秒。距離TE付きLGB/XGB=50/50%、raw CatBoost=0。設定はinnerで固定したまま維持し、Publicで調整しません。提出ファイルの同一性は独立に未確認、Privateは未測定。09・11は不採用、10は保留です。

| Notebook | 用途 |
|---|---|
| [01](notebooks/01_Data_Audit.ipynb) / [02](notebooks/02_CPU_Baseline.ipynb) | データ診断 / 基準モデル |
| [03](notebooks/03_Nested_Rating_Comparison.ipynb) / [04](notebooks/04_Sealed_Finalize.ipynb) | 評価値の表現比較 / 固定後の参考評価・提出 |
| [05](notebooks/05_CPU_Model_Comparison.ipynb) / [06](notebooks/06_CPU_Blend_Finalize.ipynb) | LGB・XGB比較 / 提出 |
| [07](notebooks/07_CPU_CatBoost_Comparison.ipynb) / [08](notebooks/08_CPU_CatBoost_Finalize.ipynb) | CatBoost追加比較 / 提出 |
| [09](notebooks/09_CPU_Passenger_Interactions.ipynb) / [10](notebooks/10_CPU_Delay_Structure.ipynb) / [11](notebooks/11_CPU_Distance_Representation.ipynb) | 交差特徴 / 遅延 / 距離の固定比較 |
| [12](notebooks/12_CPU_OOF_Diagnostics.ipynb) | 保存済みOOF診断、追加学習なし |
| [13](notebooks/13_CPU_Complete_OOF.ipynb) | 既存07設定で全5-fold OOFを作り、12へ引き継ぐ |
| [14](notebooks/14_CPU_Distance_Target_Encoding.ipynb) | 距離TEを1列追加する固定nested比較 |
| [15](notebooks/15_CPU_Distance_TE_Blend.ipynb) | 13・14のOOFを再利用し、LGBのみ置換。追加学習なし |
| [16](notebooks/16_CPU_XGB_Distance_Target_Encoding.ipynb) | XGBoostの距離TE比較。照合済みraw OOFは再利用 |
| [17](notebooks/17_CPU_Dual_Distance_TE_Blend.ipynb) | 13・14・16のOOFで両モデルのTE追加効果を比較。追加学習なし |
| [18](notebooks/18_CPU_Distance_TE_Finalize.ipynb) | development innerで表現・反復数・混合を固定して提出CSVを生成 |
| [19](notebooks/19_CPU_CatBoost_Distance_Target_Encoding.ipynb) | CatBoostの距離TE比較。raw outerは任意で再利用、両候補のinner予測を保存 |

Notebookはコード内蔵なのでGitHubから単体取り込みできます。学習比較は`FOLDS=[0]`で収束・時間確認→同じSession/RUNで`FOLDS=None`、12・15・17は学習せず全体を診断します。候補・反復数・比率はinnerのみで選択し、outer・Publicでは再調整しません。sealedとcross-fittingを保ち、データ・コード・分割・予測hashで再利用を確認します。過去に評価した行のため、独立した未使用評価やselection biasゼロは主張しません。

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
