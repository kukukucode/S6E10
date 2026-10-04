# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)。学習・提出はKaggleでユーザーが実行します。

**次の操作：** [16_CPU_XGB_Distance_Target_Encoding](notebooks/16_CPU_XGB_Distance_Target_Encoding.ipynb)を取り込み、競技データをInputに追加。CPU・Internet=Offで`FOLDS=[0]`の収束・時間を確認後、同じSession/RUNで`FOLDS=None`。rawと距離TE追加のXGBoostを比較します。同じDraftの完了済み13があればraw予測を照合して再利用、別Sessionの13/05 Outputは`REFERENCE_RUN`で指定。参照なしならrawも学習、不一致なら学習前に停止します。sealed・比率は変更せず、提出CSVは作りません。

ユーザー報告では14のLGB単体OOF差 **+0.001081885**、15の固定比率混合OOF差 **+0.000769629**、どちらも全5-foldで改善。15は追加学習なしで8.9秒でした。提出への効果は未測定です。CPU→必要なGPUの追加比較は[実験一覧](reports/experiment_queue.json)に記載。未実装の候補を含み、精度改善を保証する一覧ではありません。

[12](notebooks/12_CPU_OOF_Diagnostics.ipynb)の診断はユーザーの実行で完了（21.5秒、559,708行）。13が同じDraftの`/kaggle/working/s6e10_cpu_catboost_complete_v1`に残っている場合はInput追加不要です。別Sessionでは完了済み13の保存版Outputが必要。12の保存先は`s6e10_cpu_oof_diagnostics_v3`で、旧版のLGB/XGB型変換による照合エラーを修正済みです。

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
| [14](notebooks/14_CPU_Distance_Target_Encoding.ipynb) | 距離TEを1列追加する固定nested比較 |
| [15](notebooks/15_CPU_Distance_TE_Blend.ipynb) | 13・14のOOFを再利用し、LGBのみ置換。追加学習なし |
| [16](notebooks/16_CPU_XGB_Distance_Target_Encoding.ipynb) | XGBoostの距離TE比較。照合済みraw OOFは再利用 |

Notebookはコード内蔵なのでGitHubから単体取り込みできます。学習比較は`FOLDS=[0]`で収束・時間確認→同じSession/RUNで`FOLDS=None`、12・15は学習せず全体を診断します。候補・反復数・比率はinnerのみで選択し、outer・Publicでは再調整しません。sealedとcross-fittingを保ち、データ・コード・分割・予測hashで再利用を確認します。過去に評価した行のため、独立した未使用評価やselection biasゼロは主張しません。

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
