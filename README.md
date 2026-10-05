# S6E10

[Predicting Airline Satisfaction](https://www.kaggle.com/competitions/playground-series-s6e10)の実験コード。Notebookはコード内蔵で、GitHubから単体でKaggleへ取り込めます。

[20_CPU_CatBoost_TE_Blend](notebooks/20_CPU_CatBoost_TE_Blend.ipynb)はCPU・Internet=Offで、競技データと完了済み13・14・16・19のOOF Outputを追加してRun All。innerだけで比率を選び、CatBoost追加を比較します。学習・sealed評価・CSV出力はありません。

16・19が未保存の場合は、新しいNotebookへ[21_CPU_Recover_TE_OOF](notebooks/21_CPU_Recover_TE_OOF.ipynb)を取り込み、競技データと13を含む保存版Outputを追加。**Save Version → Save & Run All**でCPU実行し、成功した保存版Outputを従来の13・14 Outputとともに20へ追加します。13の照合済みraw予測を再利用し、LGBは再学習しません。Draftのログや提出CSVはOOFの代わりになりません。参照不一致では学習前に停止します。

現在の提出は[18_CPU_Distance_TE_Finalize](notebooks/18_CPU_Distance_TE_Finalize.ipynb)：距離TE付きLGB/XGB=50/50%、Public **0.95935**。詳しい結果・検証範囲は[reports](reports/)、次の仮説は[実験一覧](reports/experiment_queue.json)に記録しています。

- `notebooks/`：Kaggle実行入口
- `s6e10/`：データ・特徴量・学習・評価・成果物の実装
- `reports/`：集計結果・実験計画
- `tests/`：合成データによるリーク防止・再利用・動作の検証

特徴量・反復数・比率はinnerで選択し、outer・Publicで再調整しません。sealedの除外、fit内cross-fitting、データ・コード・分割・予測hashを維持します。既に評価したdevelopmentの結果は探索的な評価です。

```sh
python -m pip install -r requirements-tested.txt
python -m unittest discover -s tests -v
python build_notebooks.py --check
```

CIもCPUで構文・全テスト・Notebook同期を確認します。実装変更後は`python build_notebooks.py`で再生成。データ・キャッシュ・CSVはGit対象外です。
