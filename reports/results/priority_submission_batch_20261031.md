# S6E10 重要候補バッチ結果

2026-10-31 JST。事前固定した10候補をすべて検証・監査・提出し、10件ともSuccessを確認しました。本日残り0枠。最終2枠は59 Version1/script358246388＋旧V18/script356421714のまま、2/2選択を確認しました。sealedは採点していません。

| Stage | 候補 | Public AUC |
|---|---|---:|
| 76 | 補助特徴＋短期RealMLP | 0.96067 |
| 76 | 3epoch RealMLP raw | 0.96058 |
| 76 | 3epoch RealMLP 頻度・交差・TE | 0.96061 |
| 76 | RealMLP 3種の等確率平均 | 0.96062 |
| 77 | soft-label XGB学生 | 0.96047 |
| 77 | soft-label Cat学生 | 0.96043 |
| 77 | 学生2種の等確率平均 | 0.96045 |
| 77 | LGB min_child_samples500 | 0.96050 |
| 80 | raw TabICLv2 | 0.96032 |
| 81 | 深い正則化XGBoost | 0.96048 |

全候補は59prob90/new10の固定確率混合です。成績にかかわらず全件を提出し、比率・seed・回数・候補集合を後付け変更していません。最高Publicは76補助特徴＋RealMLPの0.96067（旧72は0.96063、最終選択59は0.96043）。Private改善や補助特徴単独の因果効果を示す結果ではありません。

Stage76は30NN fit（内部240ネットワーク）＋480補助XGB。独立したKaggle CPU監査で2099ファイル、全保存モデルの事前指定replay行、前処理・行ID・平均・4CSV全byteを確認しました。Stage77は60treeモデル、228ファイルを同じく別CPU Notebookで監査済み。replayは元の宣言範囲（NN/query先頭8192、aux先頭4096held＋4096query、tree教師はtest＋queryの先頭8192、学生/leafはquery先頭8192）に限定し、atol1e-5/rtol0を維持しました。

Stage79は資源のみのTabICLv2 pilotで、精度を採点せず、80内で全artifactとcacheを再検証して破棄。Stage80は新規10contextで全55ファイルと保存context各8192queryを同GPUで再推論、最大誤差0。Stage81は新規10XGB、65ファイルと各8192queryのCPU再推論、最大差1.7285346984863281e-6。Stage77の正確な保存対照を再学習せず使用しました。80/81とも全学習と保存監査後だけHを報告しました。

Stage77学生は全test入力のsoft擬似ラベル（weight0.5）を学習するtransductive手法です。H入力は擬似学習に使わず、calibration全依存からH/sealedを除外しています。finalではsealedを学習だけに含み得ます。Hは反復使用済みの探索評価であり、共有Hの5モデルを独立OOFと呼びません。保存出力監査は独立した精度検証や全行の独立ローカル推論ではありません。

監査78のVersion1/3失敗は新しく追加した派生演算のbit完全一致条件によるもので、元の保存モデル再推論条件の失敗ではありません。float32/float64演算誤差の解析上限を追加し、ULP差許容と実データ破損拒否をテストしたVersion2/4で通過しました。失敗版も履歴に保存し、モデルreplay許容値は変更していません。

通常ZIPダウンロードはクライアントにブロックされました。回避せずKaggle内でモデル監査とCSVのbyte不変コピーを実行。Stage82 Version1/script364092706は76の4CSV、Version2/script364154072は77の4CSVを正確にコピーし、提出に使用しました。80/81はファイル数が少なく監査済みproducer内のCSVを直接指定しました。

[全CSV SHA256・script・監査履歴・CI](priority_submission_batch_20261031.json)。関連実装PR99〜107のCIとmain CIは成功。結果記録PRのCI状態はGitHubの現在の表示を参照してください。

後続の明示承認による変更：バッチ終了後、最終2枠は76補助特徴＋RealMLPと59へ変更しました。バッチ終了時点の上記記録は保持します。[現在の選択記録](../final_selection_policy_result_2026-10-31.json)。
