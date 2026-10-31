"""Build self-contained CPU notebooks from the tested package sources."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
NOTEBOOK_ROOT = ROOT / 'notebooks'
ARCHIVE_NOTEBOOK_ROOT = NOTEBOOK_ROOT / 'archive'


def notebook_path(name):
    """Keep the current submission pair visible and older experiments archived."""
    folder = ARCHIVE_NOTEBOOK_ROOT if int(name.split('_', 1)[0]) < 58 else NOTEBOOK_ROOT
    return folder / name


OUTPUT = notebook_path('01_Data_Audit.ipynb')
TRAIN_OUTPUT = notebook_path('02_CPU_Baseline.ipynb')
NESTED_OUTPUT = notebook_path('03_Nested_Rating_Comparison.ipynb')
SEALED_OUTPUT = notebook_path('04_Sealed_Finalize.ipynb')
DIVERSITY_OUTPUT = notebook_path('05_CPU_Model_Comparison.ipynb')
BLEND_OUTPUT = notebook_path('06_CPU_Blend_Finalize.ipynb')
CAT_OUTPUT = notebook_path('07_CPU_CatBoost_Comparison.ipynb')
CAT_FINAL_OUTPUT = notebook_path('08_CPU_CatBoost_Finalize.ipynb')
INTERACTION_OUTPUT = notebook_path('09_CPU_Passenger_Interactions.ipynb')
DELAY_OUTPUT = notebook_path('10_CPU_Delay_Structure.ipynb')
DISTANCE_OUTPUT = notebook_path('11_CPU_Distance_Representation.ipynb')
DIAGNOSTICS_OUTPUT = notebook_path('12_CPU_OOF_Diagnostics.ipynb')
COMPLETE_OOF_OUTPUT = notebook_path('13_CPU_Complete_OOF.ipynb')
DISTANCE_TE_OUTPUT = notebook_path('14_CPU_Distance_Target_Encoding.ipynb')
DISTANCE_TE_BLEND_OUTPUT = notebook_path('15_CPU_Distance_TE_Blend.ipynb')
XGB_DISTANCE_TE_OUTPUT = notebook_path('16_CPU_XGB_Distance_Target_Encoding.ipynb')
DUAL_DISTANCE_TE_BLEND_OUTPUT = notebook_path('17_CPU_Dual_Distance_TE_Blend.ipynb')
DISTANCE_TE_FINALIZE_OUTPUT = notebook_path('18_CPU_Distance_TE_Finalize.ipynb')
CAT_DISTANCE_TE_OUTPUT = notebook_path('19_CPU_CatBoost_Distance_Target_Encoding.ipynb')
CAT_TE_BLEND_OUTPUT = notebook_path('20_CPU_CatBoost_TE_Blend.ipynb')
RECOVERY_OUTPUT = notebook_path('21_CPU_Recover_TE_OOF.ipynb')
CAT_TE_FINALIZE_OUTPUT = notebook_path('22_CPU_CatBoost_TE_Finalize.ipynb')
PROFILE_OUTPUT = notebook_path('23_CPU_Distance_Profiles.ipynb')
PROFILE_BLEND_OUTPUT = notebook_path('24_CPU_Profile_Blend.ipynb')
PROFILE_FINALIZE_OUTPUT = notebook_path('25_CPU_Profile_Finalize.ipynb')
FREQUENCY_OUTPUT = notebook_path('26_CPU_Distance_Frequency.ipynb')
FREQUENCY_BLEND_OUTPUT = notebook_path('27_CPU_Frequency_Blend.ipynb')
FREQUENCY_FINALIZE_OUTPUT = notebook_path('28_CPU_Frequency_Finalize.ipynb')
CAPACITY_OUTPUT = notebook_path('29_CPU_LGB_Capacity.ipynb')
CAPACITY_BLEND_OUTPUT = notebook_path('30_CPU_Capacity_Blend.ipynb')
CAPACITY_FINALIZE_OUTPUT = notebook_path('31_CPU_Capacity_Finalize.ipynb')
SEED_AVERAGE_OUTPUT = notebook_path('32_CPU_LGB_Seed_Average.ipynb')
ORIGINAL_AUDIT_OUTPUT = notebook_path('33_CPU_Original_Data_Audit.ipynb')
SEED_BLEND_OUTPUT = notebook_path('34_CPU_Seed_Average_Blend.ipynb')
ORIGINAL_PRIOR_OUTPUT = notebook_path('35_CPU_Original_Distance_Prior.ipynb')
COMPOUND_OUTPUT = notebook_path('36_CPU_Compound_Distance_TE.ipynb')
ORIGINAL_MODEL_OUTPUT = notebook_path('37_CPU_Original_Model_Probability.ipynb')
ORIGINAL_MODEL_BLEND_OUTPUT = notebook_path('38_CPU_Original_Model_Blend.ipynb')
ORIGINAL_MODEL_FINALIZE_OUTPUT = notebook_path('39_CPU_Original_Model_Finalize.ipynb')
SEED_FINALIZE_OUTPUT = notebook_path('40_CPU_Seed_Average_Finalize.ipynb')
CAT_RATING_OUTPUT = notebook_path('41_CPU_CatBoost_Rating_Category.ipynb')
CAT_CROSS_OUTPUT = notebook_path('42_CPU_CatBoost_Rating_Crosses.ipynb')
STACK_OUTPUT = notebook_path('43_GPU_Cat_Logit_LR_Stack.ipynb')
REGULARIZATION_BLEND_OUTPUT = notebook_path('46_Regularization_Shared_Cat_Blend.ipynb')
REGULARIZATION_FINALIZE_OUTPUT = notebook_path('47_GPU_Cat_Regularization_Finalize.ipynb')
REGULARIZATION_OUTPUT = notebook_path('45_CPU_LGB_Regularization.ipynb')
LEARNING_RATE_OUTPUT = notebook_path('48_CPU_LGB_Learning_Rate.ipynb')
CAPACITY127_OUTPUT = notebook_path('44_GPU_Cat_LGB_Capacity_127.ipynb')


def cell(kind, source, cell_id):
    item = {'cell_type': kind, 'id': cell_id, 'metadata': {},
            'source': source.splitlines(keepends=True)}
    if kind == 'code':
        item.update(execution_count=None, outputs=[])
    return item


def build():
    audit_source = (ROOT / 's6e10' / 'audit.py').read_text(encoding='utf-8')
    cells = [
        cell('markdown',
             '# S6E10: データ診断\n\n'
             'CPU・Internet不要。InputにS6E10の競技データを追加してRun All。'
             '元データのInputは任意です。学習・提出は行いません。\n', 'intro'),
        cell('code',
             'from pathlib import Path\n'
             'import sys\n'
             'import importlib.util\n'
             "assert all(importlib.util.find_spec(x) for x in ['numpy', 'pandas']), 'numpy/pandas required'\n"
             'DATA_OVERRIDE = None\n'
             'ORIGINAL_OVERRIDE = None\n'
             "OUTPUT = Path('/kaggle/working/s6e10_audit')\n", 'settings'),
        cell('code',
             "PACKAGE = Path('/kaggle/working/s6e10')\n"
             'PACKAGE.mkdir(parents=True, exist_ok=True)\n'
             "(PACKAGE / '__init__.py').write_text('', encoding='utf-8')\n"
             f"(PACKAGE / 'audit.py').write_text({audit_source!r}, encoding='utf-8')\n"
             "if '/kaggle/working' not in sys.path: sys.path.insert(0, '/kaggle/working')\n"
             'print("Audit code ready.")\n', 'source'),
        cell('code',
             'import importlib\n'
             "audit = importlib.reload(importlib.import_module('s6e10.audit'))\n"
             'FEATURES = audit.FEATURES\n'
             'import pandas as pd\n'
             'DATA = audit.find_competition_data(override=DATA_OVERRIDE)\n'
             'ORIGINAL = Path(ORIGINAL_OVERRIDE) if ORIGINAL_OVERRIDE else None\n'
             'if ORIGINAL is None:\n'
             '    matches = []\n'
             "    for p in Path('/kaggle/input').rglob('data.csv'):\n"
             '        header = set(pd.read_csv(p, nrows=0).columns)\n'
             "        if {'satisfaction', *FEATURES}.issubset(header) and 'id' not in header:\n"
             '            matches.append(p)\n'
             '    if len(matches) > 1:\n'
             "        raise ValueError('Multiple originals; set ORIGINAL_OVERRIDE.')\n"
             '    ORIGINAL = matches[0] if matches else None\n'
             'report = audit.run_audit(DATA, OUTPUT, ORIGINAL)\n'
             'print(audit.render_summary(report))\n'
             'print(f"CPU time: {report[\'elapsed_seconds\']:.1f}s; output: {OUTPUT}")\n', 'audit'),
    ]
    return {'cells': cells, 'metadata': {
        'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
        'language_info': {'name': 'python', 'version': '3.12'},
        'kaggle': {'accelerator': 'none', 'isInternetEnabled': False,
                   'language': 'python', 'sourceType': 'notebook'},
    }, 'nbformat': 4, 'nbformat_minor': 5}


def build_training():
    package_source = (
        "PACKAGE = Path('/kaggle/working/s6e10')\n"
        'PACKAGE.mkdir(parents=True, exist_ok=True)\n'
        "(PACKAGE / '__init__.py').write_text('', encoding='utf-8')\n"
        "if '/kaggle/working' not in sys.path: sys.path.insert(0, '/kaggle/working')\n"
    )
    for name in ('audit', 'data', 'split', 'features', 'models', 'artifacts', 'train'):
        source = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        package_source += f"(PACKAGE / '{name}.py').write_text({source!r}, encoding='utf-8')\n"
    package_source += (
        "for name in list(sys.modules):\n"
        "    if name == 's6e10' or name.startswith('s6e10.'):\n"
        "        del sys.modules[name]\n"
        'importlib.invalidate_caches()\n'
        'print("CPU training code ready.")\n'
    )
    cells = [
        cell('markdown', '# S6E10: CPU LightGBM基準モデル\n\n'
             'Accelerator=None、Internet=Off。競技データをInputに追加してRun All。'
             '生特徴量・ID除外・元データ追加なし・層化5-fold。'
             '初回の時間測定だけならFOLDS=[0]。完了foldは同じ設定で再利用します。'
             '5-fold完了時だけ`/kaggle/working/submission.csv`を出力します。\n', 'intro'),
        cell('code',
             'from pathlib import Path\nimport sys\nimport importlib\nimport importlib.util\n'
             "required = ['numpy', 'pandas', 'lightgbm', 'sklearn']\n"
             "missing = [name for name in required if importlib.util.find_spec(name) is None]\n"
             "assert not missing, f'Missing libraries: {missing}'\n"
             'DATA_OVERRIDE = None\nFOLDS = None\nTHREADS = 4\nMAX_ROUNDS = 5000\nEARLY_STOPPING = 100\n'
             "RUN = Path('/kaggle/working/s6e10_lgb_raw_seed42')\n", 'settings'),
        cell('code', package_source, 'source'),
        cell('code',
             'from s6e10.audit import find_competition_data\n'
             'from s6e10.models import BaselineConfig\n'
             'from s6e10.train import run_training\n'
             'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
             'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
             "summary = run_training(DATA, RUN, config, FOLDS, Path('/kaggle/working/submission.csv'))\n"
             'import pandas as pd\n'
             "display(pd.DataFrame(summary['folds'])[['fold','auc','best_iteration','evaluated_rounds','seconds','hit_round_cap']])\n"
             "print('Full OOF AUC:', summary['pooled_oof_auc'])\n"
             "print('Partial validation AUC:', summary['partial_validation_auc'])\n"
             "print('Submission written:', summary['submission_written'])\n", 'train'),
    ]
    notebook = build()
    notebook['cells'] = cells
    return notebook


def build_nested():
    notebook = build_training()
    notebook['cells'][0] = cell('markdown', '# S6E10: 評価値のnested比較\n\n'
        'CPU・Internet不要。S6E10競技データをInputに追加。候補はraw・カテゴリ化・0の欠損化＋フラグの3案に固定。'
        '内側の学習・検証だけで案と反復数を決め、外側はearly stoppingに使わず一度評価します。'
        '固定20%はsealedとして候補比較から除外。内側の改善が0.00005以下ならrawを維持'
        '（実務上の固定ルールで、統計的有意差の閾値ではありません）。'
        'FOLDS=[0]は動作・時間確認、全体評価はFOLDS=None。外側の結果で再調整しません。'
        '既に見た行の別分割なので完全に未使用の評価データではありません。提出CSVは作りません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace('FOLDS = None', 'FOLDS = [0]')
    settings = settings.replace('s6e10_lgb_raw_seed42', 's6e10_nested_ratings_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('rating_features', 'nested', 'sealed'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.nested import run_nested\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_nested(DATA, RUN, config, folds=FOLDS)\n'
        'import pandas as pd\n'
        "display(pd.DataFrame(summary['folds'])[['fold','selected_variant','selected_rounds','raw_auc','selected_auc','delta','seconds']])\n"
        "print('Status:', summary['status'])\n"
        "print('Nested raw OOF:', summary['raw_nested_oof_auc'])\n"
        "print('Nested selected OOF:', summary['selected_nested_oof_auc'])\n"
        "print('Pooled delta:', summary['pooled_delta'])\n"
        "print(summary['note'])\n", 'nested')
    return notebook


def build_sealed():
    notebook = build_nested()
    notebook['cells'][0] = cell('markdown', '# S6E10: ロック・sealed評価・提出\n\n'
        'CPU・Internet不要。競技データと、全outer fold完了済みの03のOutputをInputに追加。'
        '同じSession内で03が完了していればOutput追加は不要。development内側だけで案と反復数をロックし、'
        'sealedを一度評価してから固定設定で全学習行を使う5-foldアンサンブルを作ります。'
        'sealedの結果で再選択しません。提出CSVは`/kaggle/working/submission.csv`。'
        '過去に基準モデルOOFで見た行なのでsealedは参考評価です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    notebook['cells'][1] = cell('code', settings + 'PRIOR_RUN = None  # 03 Outputのフォルダー。1件なら自動検出\n', 'settings')
    notebook['cells'][3] = cell('code',
        'import json\nimport shutil\n'
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.sealed import lock_selection, audit_sealed, finalize\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        "if not (RUN / 'manifest.json').is_file():\n"
        '    candidates = []\n'
        '    if PRIOR_RUN is not None:\n'
        '        candidates = [Path(PRIOR_RUN)]\n'
        '    else:\n'
        "        for p in Path('/kaggle/input').rglob('manifest.json'):\n"
        '            try:\n'
        "                manifest = json.loads(p.read_text(encoding='utf-8'))\n"
        "                if manifest.get('protocol', {}).get('candidates') == ['raw', 'rating_categories', 'rating_zero_missing_flags']:\n"
        '                    candidates.append(p.parent)\n'
        '            except (OSError, ValueError):\n'
        '                continue\n'
        '    if len(candidates) != 1:\n'
        "        raise FileNotFoundError('Add complete 03 Output as Input; set PRIOR_RUN if ambiguous.')\n"
        '    if RUN.exists() and any(RUN.iterdir()):\n'
        "        raise ValueError('RUN contains files without a manifest; use an empty output folder.')\n"
        '    shutil.copytree(candidates[0], RUN, dirs_exist_ok=True)\n'
        'selection = lock_selection(DATA, RUN)\n'
        'reference = audit_sealed(DATA, RUN)\n'
        "final = finalize(DATA, RUN, Path('/kaggle/working/submission.csv'))\n"
        "print('Locked:', selection['variant'], selection['rounds'])\n"
        "print('Sealed reference delta:', reference['delta'])\n"
        "print('Submission SHA256:', final['submission_sha256'])\n", 'sealed')
    return notebook


def with_oof_handoff(notebook):
    source = ''.join(notebook['cells'][2]['source'])
    if "(PACKAGE / 'oof_outputs.py')" not in source:
        text = (ROOT / 's6e10' / 'oof_outputs.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / 'oof_outputs.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    execution = notebook['cells'][3]
    notebook['cells'][3] = cell('code', ''.join(execution['source'])
        + 'from s6e10.oof_outputs import print_oof_handoff\n'
          'handoff = print_oof_handoff(RUN)\n', execution['id'])
    return notebook


def build_diversity():
    notebook = build_nested()
    notebook['cells'][0] = cell('markdown', '# S6E10: CPUモデル比較\n\n'
        'Accelerator=None、Internet=Off。S6E10競技データだけをInputに追加。'
        '生特徴量のLightGBM・XGBoostと混合を同じ分割で比較。'
        '反復数とXGBoost比率（0/25/50/75/100%）は内側だけで選び、外側は一度評価。'
        'sealedは評価しません。FOLDS=[0]で収束と時間を確認し、その後FOLDS=None。'
        '1-foldの精度で候補を削らず、外側結果で再調整しません。提出CSVは作りません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace("'lightgbm', 'sklearn'", "'lightgbm', 'sklearn', 'xgboost'")
    settings = settings.replace('s6e10_nested_ratings_v1', 's6e10_cpu_diversity_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    text = (ROOT / 's6e10' / 'diversity.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'diversity.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.diversity import run_diversity\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_diversity(DATA, RUN, config, folds=FOLDS)\n'
        'import pandas as pd\n'
        "display(pd.DataFrame(summary['folds'])[['fold','lgb_rounds','xgb_rounds','xgb_weight','lgb_auc','xgb_auc','blend_auc','blend_delta','seconds']])\n"
        "print('Status:', summary['status'])\n"
        "print('Nested LGB/XGB/blend:', summary['lgb_nested_oof_auc'], summary['xgb_nested_oof_auc'], summary['blend_nested_oof_auc'])\n"
        "print('Pilot AUC:', summary['partial_auc'])\n"
        "print('Paired nested delta:', summary['pooled_delta'])\n"
        "print(summary['note'])\n", 'diversity')
    return with_oof_handoff(notebook)


def build_blend_finalize():
    notebook = build_diversity()
    notebook['cells'][0] = cell('markdown', '# S6E10: CPU混合モデルの提出CSV\n\n'
        'Accelerator=None、Internet=Off。InputはS6E10競技データだけ。05のOutputは不要です。'
        '固定したdevelopment内側で比率と反復数をロックし、全行を使う固定5-fold学習で'
        '`/kaggle/working/submission.csv`を作ります。05の外側結果や比率の平均では選択しません。'
        'sealedは既に参考評価した行なので再評価せず、選択から除外したままです。'
        '提出は自動で行いません。\n', 'intro')
    hashes = json.loads((ROOT / 'reports' / 'audits' / 'lgb_raw_seed42_manifest.json').read_text(encoding='utf-8'))['input_sha256']
    settings = ''.join(notebook['cells'][1]['source']).replace('FOLDS = [0]\n', '')
    settings = settings.replace('s6e10_cpu_diversity_v1', 's6e10_cpu_blend_finalize_v1')
    notebook['cells'][1] = cell('code', settings + f'EXPECTED_INPUT_SHA256 = {hashes!r}\n', 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    text = (ROOT / 's6e10' / 'diversity_finalize.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'diversity_finalize.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.diversity_finalize import run_finalize\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        "summary = run_finalize(DATA, RUN, Path('/kaggle/working/submission.csv'), config, expected_hashes=EXPECTED_INPUT_SHA256)\n"
        "print('Status:', summary['status'])\n"
        "print('Locked XGBoost weight:', summary['xgb_weight'])\n"
        "print('Locked LGB/XGB rounds:', summary['lgb_rounds'], summary['xgb_rounds'])\n"
        "print('Rows:', summary['submission_rows'])\n"
        "print('Submission SHA256:', summary['submission_sha256'])\n"
        "print(summary['note'])\n", 'finalize')
    return notebook


def build_catboost():
    notebook = build_diversity()
    notebook['cells'][0] = cell('markdown', '# S6E10: CPU CatBoost追加比較\n\n'
        'Accelerator=None、Internet=Off。S6E10競技データをInputに追加。'
        '05と同じ分割で既存LGB/XGB混合・CatBoost・追加混合を比較します。'
        'CatBoostは固定depth=6・単列CTR。反復数と比率（0/25/50/75/100%）は内側だけで選択。'
        'sealedは評価せず、提出CSVも作りません。FOLDS=[0]で収束と時間を確認後、FOLDS=None。'
        '外側の結果で設定や比率を調整しません。\n\n'
        '05 Outputの再利用は任意。同じSessionの05結果は自動検出します。別Sessionでは05 Outputを'
        'Inputに追加し、PRIOR_BASE_RUNにmanifest.jsonのあるフォルダーを指定。'
        '一致するデータ・コード・設定・実行環境だけ再利用します。指定しなければ既存モデルもCPUで再学習します。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace("'xgboost'", "'xgboost', 'catboost'")
    settings = settings.replace('s6e10_cpu_diversity_v1', 's6e10_cpu_catboost_v1')
    notebook['cells'][1] = cell('code', settings + 'PRIOR_BASE_RUN = None  # 任意: 05 Outputのフォルダー\n', 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    text = (ROOT / 's6e10' / 'catboost_comparison.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'catboost_comparison.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.catboost_comparison import run_cat_comparison\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        "same_session_base = Path('/kaggle/working/s6e10_cpu_diversity_v1')\n"
        "prior = PRIOR_BASE_RUN if PRIOR_BASE_RUN is not None else (same_session_base if (same_session_base / 'manifest.json').is_file() else None)\n"
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_cat_comparison(DATA, RUN, config, folds=FOLDS, prior_base=prior)\n'
        'import pandas as pd\n'
        "display(pd.DataFrame(summary['folds'])[['fold','cat_rounds','cat_weight','base_auc','cat_auc','combined_auc','delta','seconds']])\n"
        "print('Status:', summary['status'])\n"
        "print('Nested base/CatBoost/combined:', summary['base_nested_oof_auc'], summary['cat_nested_oof_auc'], summary['combined_nested_oof_auc'])\n"
        "print('Pilot AUC:', summary['partial_auc'])\n"
        "print('Paired nested delta:', summary['pooled_delta'])\n"
        "print('CPU seconds, this invocation:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'catboost')
    return with_oof_handoff(notebook)


def build_cat_finalize():
    notebook = build_catboost()
    notebook['cells'][0] = cell('markdown', '# S6E10: CPU CatBoost混合の提出CSV\n\n'
        'Accelerator=None、Internet=Off。InputはS6E10競技データだけ。07 Outputは不要です。'
        'development内側だけで既存混合比率→CatBoost追加比率と反復数をロックし、'
        '全学習行を使う固定5-foldで提出CSVを生成。07の外側比率の平均・sealed再評価は使いません。'
        'CatBoost比率が0なら最終CatBoost学習を省きます。同じRUNの完了分はhash確認後に再利用。\n\n'
        '提出用は`/kaggle/working/submission.csv`。比較用`submission_base.csv`も追加学習なしで保存します。'
        '過去に提出したCSVとの同一性は保証しません。2つのCSVが同じ場合はログに表示します。自動提出はしません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace('FOLDS = [0]\n', '').replace('PRIOR_BASE_RUN = None  # 任意: 05 Outputのフォルダー\n', '')
    settings = settings.replace('s6e10_cpu_catboost_v1', 's6e10_cpu_catboost_finalize_v1')
    hashes = json.loads((ROOT / 'reports' / 'audits' / 'lgb_raw_seed42_manifest.json').read_text(encoding='utf-8'))['input_sha256']
    notebook['cells'][1] = cell('code', settings + f'EXPECTED_INPUT_SHA256 = {hashes!r}\n', 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('diversity_finalize', 'catboost_finalize'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.catboost_finalize import run_cat_finalize\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        "summary = run_cat_finalize(DATA, RUN, Path('/kaggle/working/submission.csv'), config, expected_hashes=EXPECTED_INPUT_SHA256)\n"
        "print('Status:', summary['status'])\n"
        "print('Locked family weights:', summary['family_weights'])\n"
        "print('Locked LGB/XGB/CatBoost rounds:', summary['lgb_rounds'], summary['xgb_rounds'], summary['cat_rounds'])\n"
        "print('Submission rows:', summary['submission_rows'])\n"
        "print('Submission SHA256:', summary['submission_sha256'])\n"
        "print('Base SHA256:', summary['base_submission_sha256'])\n"
        "print('CSVs identical:', summary['submissions_identical'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'finalize')
    return notebook


def build_interactions():
    notebook = build_nested()
    notebook['cells'][0] = cell('markdown', '# S6E10: 旅客属性×サービス評価\n\n'
        'Accelerator=None、Internet=Off。S6E10競技データだけをInputに追加。'
        '生特徴量と4つの交差カテゴリ追加のLightGBMを比較します。'
        '旅行目的×Online boarding、顧客種別×wifi、Class×Seat comfort、Class×Inflight entertainment。'
        '語彙は各学習foldだけで作り、未知の組合せは欠損。反復数と追加版の採用は内側だけで決めます。\n\n'
        'FOLDS=[0]で収束・時間を確認後、同じSession・RUNでFOLDS=None。'
        '候補・特徴量・モデル設定は外側結果で調整しません。sealedは評価せず、提出CSVも作りません。'
        '現在の混合比率は変更しません。この段階はLightGBM部分の比較で、混合全体への効果は別途確認が必要です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_nested_ratings_v1', 's6e10_cpu_passenger_interactions_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('interaction_features', 'interaction_comparison'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.interaction_comparison import run_interactions\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_interactions(DATA, RUN, config, folds=FOLDS)\n'
        'import pandas as pd\n'
        "display(pd.DataFrame(summary['folds'])[['fold','selected_variant','selected_rounds','raw_auc','selected_auc','delta','seconds']])\n"
        "print('Status:', summary['status'])\n"
        "print('Nested raw/selected:', summary['raw_nested_oof_auc'], summary['selected_nested_oof_auc'])\n"
        "print('Pilot AUC:', summary['partial_auc'])\n"
        "print('Paired nested delta:', summary['pooled_delta'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'interactions')
    return notebook


def build_delays():
    notebook = build_nested()
    notebook['cells'][0] = cell('markdown', '# S6E10: 遅延構造の比較\n\n'
        'Accelerator=None、Internet=Off。S6E10競技データだけをInputに追加。'
        '生特徴量と遅延構造追加のLightGBMを同じnested分割で比較します。'
        '追加は到着−出発の遅延差・出発遅延有無・到着遅延有無・到着遅延欠損の4列。'
        '遅延差は片方でも欠損なら欠損、有無フラグも欠損を0に置き換えません。元の列は保持します。\n\n'
        'FOLDS=[0]で収束・時間を確認後、同じSession・RUNでFOLDS=None。'
        '反復数と採用は内側だけで決め、外側結果で候補や閾値を調整しません。'
        'sealedは評価せず、混合比率は変更せず、提出CSVも作りません。'
        'LightGBM部分の比較で、混合全体への効果は別途確認が必要です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_nested_ratings_v1', 's6e10_cpu_delay_structure_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('delay_features', 'feature_comparison', 'delay_comparison'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.delay_comparison import run_delays\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_delays(DATA, RUN, config, folds=FOLDS)\n'
        'import pandas as pd\n'
        "display(pd.DataFrame(summary['folds'])[['fold','selected_variant','selected_rounds','raw_auc','selected_auc','delta','seconds']])\n"
        "print('Status:', summary['status'])\n"
        "print('Nested raw/selected:', summary['raw_nested_oof_auc'], summary['selected_nested_oof_auc'])\n"
        "print('Pilot AUC:', summary['partial_auc'])\n"
        "print('Paired nested delta:', summary['pooled_delta'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'delays')
    return notebook


def build_distances():
    notebook = build_nested()
    notebook['cells'][0] = cell('markdown', '# S6E10: Flight Distanceの表現比較\n\n'
        'Accelerator=None、Internet=Off。S6E10競技データだけをInputに追加。'
        '生特徴量と距離のカテゴリ・出現頻度の2列追加を同じnested分割で比較。元の距離は保持します。'
        '語彙・頻度は各学習foldだけで作り、頻度は学習行数で割ります。未知の距離はカテゴリ欠損・頻度0、'
        '欠損距離は両列とも欠損。距離の丸めや桁・剰余の追加探索はしません。\n\n'
        'FOLDS=[0]で収束・時間を確認後、同じSession・RUNでFOLDS=None。'
        '採用と反復数は内側だけで決め、候補・閾値・モデル設定は外側結果で調整しません。'
        'sealedは評価せず、混合比率も変更せず、CSVは作りません。'
        'LightGBM部分の比較で、混合全体への効果は未測定です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_nested_ratings_v1', 's6e10_cpu_distance_representation_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('distance_features', 'feature_comparison', 'distance_comparison'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    execution = ''.join(build_delays()['cells'][3]['source'])
    execution = execution.replace('s6e10.delay_comparison import run_delays', 's6e10.distance_comparison import run_distances')
    execution = execution.replace('run_delays(DATA', 'run_distances(DATA')
    notebook['cells'][3] = cell('code', execution, 'distances')
    return notebook


def build_distance_te():
    notebook = build_nested()
    notebook['cells'][0] = cell('markdown', '# S6E10: 距離Target Encodingの比較\n\n'
        'Accelerator=None、Internet=Off。InputはS6E10競技データだけ。元の全特徴量を保持し、'
        '距離TEを1列追加したLightGBMとrawを比較します。平滑化100・内部5-foldを固定。'
        '学習行はそのTE分割のラベルを除外し、検証行は各学習部分だけの統計で符号化します。\n\n'
        'Run AllでFOLDS=[0]の収束・時間を確認後、同じSession/RUNでFOLDS=None。'
        '候補・反復数はinnerだけで選択。モデル設定・比率を変更せず、sealedを評価せず、CSVも作りません。'
        '過去に見たdevelopment行の探索比較で、混合全体や提出スコアへの効果は未測定です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_nested_ratings_v1', 's6e10_cpu_distance_te_v1')
    hashes = json.loads((ROOT / 'reports' / 'audits' / 'lgb_raw_seed42_manifest.json').read_text(encoding='utf-8'))['input_sha256']
    notebook['cells'][1] = cell('code', settings + f'EXPECTED_INPUT_SHA256 = {hashes!r}\n', 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('distance_te_features', 'feature_comparison', 'distance_te_comparison'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    execution = ''.join(build_delays()['cells'][3]['source'])
    execution = execution.replace('from s6e10.audit import find_competition_data\n', '')
    execution = execution.replace('DATA = find_competition_data(override=DATA_OVERRIDE)\n', '')
    execution = execution.replace('s6e10.delay_comparison import run_delays', 's6e10.distance_te_comparison import run_distance_te')
    execution = execution.replace('run_delays(DATA', 'run_distance_te(DATA')
    notebook['cells'][3] = cell('code', execution, 'distance_te')
    notebook['cells'].insert(3, cell('code',
        'from s6e10.audit import find_competition_data, fingerprint\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        "actual = {name: fingerprint(DATA / f'{name}.csv') for name in EXPECTED_INPUT_SHA256}\n"
        'if actual != EXPECTED_INPUT_SHA256:\n'
        "    raise ValueError('Competition data hash differs. No training started.')\n"
        "print('Data identity verified. Frozen distance TE comparison:', RUN)\n", 'preflight'))
    return notebook


def build_diagnostics():
    notebook = build()
    notebook['cells'][0] = cell('markdown', '# S6E10: 保存済みOOFのCPU診断\n\n'
        'Accelerator=None、Internet=Off。InputはS6E10競技データと、完了済み07のNotebook Output。'
        '05 Outputだけでも3モデルを診断できます。08などの提出用Output・CSVはOOFではありません。'
        'データ・コード・分割・選択ロック・予測を照合し、追加学習せず相関と属性別AUC/Brier/log lossを表示します。\n\n'
        '最初にInputの完了状態・不足ファイルを確認。OOF_RUN=Noneで完了済み07を優先し、'
        'なければ完了済み05を検出。複数あれば表示された正確なフォルダーを指定。'
        'Draftの実行ログは保存済みOutputではありません。保存版のOutputタブでファイルを確認してください。'
        '属性群は1,000行以上かつ両クラス100行以上で指標を表示します。出力は集計JSONだけ。'
        '探索診断であり独立評価ではありません。07のnested予測は08の提出モデルと異なります。'
        '重み・モデル・閾値は調整せず、sealedも評価しません。\n', 'intro')
    notebook['cells'][1] = cell('code',
        'from pathlib import Path\n'
        'import sys\n'
        'import importlib\n'
        'import importlib.util\n'
        "assert all(importlib.util.find_spec(x) for x in ['numpy','pandas','sklearn']), 'numpy/pandas/sklearn required'\n"
        'DATA_OVERRIDE = None\n'
        'OOF_RUN = None\n'
        "OUTPUT = Path('/kaggle/working/s6e10_cpu_oof_diagnostics_v3')\n", 'settings')
    source = ("PACKAGE = Path('/kaggle/working/s6e10')\n"
              'PACKAGE.mkdir(parents=True, exist_ok=True)\n'
              "(PACKAGE / '__init__.py').write_text('', encoding='utf-8')\n")
    # Producer text is embedded for source identity only; no training module is imported.
    for name in ('audit', 'data', 'split', 'features', 'models', 'artifacts', 'train',
                 'rating_features', 'nested', 'sealed', 'diversity', 'catboost_comparison', 'oof_outputs', 'diagnostics'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += ("if '/kaggle/working' not in sys.path: sys.path.insert(0, '/kaggle/working')\n"
               'for name in list(sys.modules):\n'
               "    if name == 's6e10' or name.startswith('s6e10.'):\n"
               '        del sys.modules[name]\n'
               'importlib.invalidate_caches()\n')
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.diagnostics import find_oof_run\n'
        'import pandas as pd\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'PRIOR = find_oof_run(override=OOF_RUN, report=True)\n'
        "print('OOF source:', PRIOR)\n", 'preflight')
    notebook['cells'][3] = cell('code',
        'from s6e10.diagnostics import run_diagnostics\n'
        'summary = run_diagnostics(DATA, PRIOR, OUTPUT)\n'
        "display(pd.DataFrame(summary['overall']))\n"
        "display(pd.DataFrame(summary['folds']))\n"
        "for metric in ['prediction_pearson','prediction_spearman','residual_pearson']:\n"
        '    print(metric)\n'
        '    display(pd.DataFrame(summary[metric]))\n'
        "groups = pd.DataFrame(summary['groups'])\n"
        "for feature in groups['feature'].drop_duplicates():\n"
        '    print(feature)\n'
        "    display(groups.loc[groups['feature'].eq(feature), ['group','model','rows','positive','negative','metrics_available','auc','brier','log_loss','auc_delta_vs_reference','brier_delta_vs_reference']])\n"
        "print('Reference:', summary['reference_model'], 'CPU seconds:', summary['seconds'])\n"
        "print('Report:', OUTPUT / 'summary.json')\n"
        "print(summary['note'])\n", 'diagnostics')
    notebook['cells'].insert(3, preflight)
    return notebook


def build_complete_oof():
    notebook = build_catboost()
    notebook['cells'][0] = cell('markdown', '# S6E10: 完全OOFの保存\n\n'
        'Accelerator=None、Internet=Off。InputはS6E10競技データだけ。'
        '既存07と同じ設定・分割で最初から5-foldを完了します。過去Outputの追加・コピーは不要。'
        'データhashを学習前に照合し、sealedは評価せず、提出CSVは作りません。'
        '既存の提出08は変更しません。実行時間は環境に依存します。\n\n'
        'GitHubからこのNotebookを取り込み、Save Version → Save & Run All。'
        '成功後、保存版Outputのs6e10_cpu_catboost_complete_v1/にsummary.json・predictions.npzがあり、'
        'status=complete・completed_folds=5を確認。12のAdd Input → Notebook OutputでそのVersionを追加。'
        '表示ログだけでは保存完了を保証しません。同じSession/RUN内の再実行も、'
        'データ・コード・設定・環境・予測hashが一致するキャッシュだけ再利用します。\n', 'intro')
    hashes = json.loads((ROOT / 'reports' / 'audits' / 'lgb_raw_seed42_manifest.json').read_text(encoding='utf-8'))['input_sha256']
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace('FOLDS = [0]', 'FOLDS = None')
    settings = settings.replace('s6e10_cpu_catboost_v1', 's6e10_cpu_catboost_complete_v1')
    settings = '\n'.join(line for line in settings.splitlines()
                         if not line.startswith('PRIOR_BASE_RUN =')) + '\n'
    notebook['cells'][1] = cell('code', settings + f'EXPECTED_INPUT_SHA256 = {hashes!r}\n', 'settings')
    execution = ''.join(notebook['cells'][3]['source'])
    execution = execution.replace('from s6e10.audit import find_competition_data\n', '')
    execution = execution.replace('DATA = find_competition_data(override=DATA_OVERRIDE)\n', '')
    execution = '\n'.join(line for line in execution.splitlines()
                          if not line.startswith(('same_session_base =', 'prior ='))) + '\n'
    execution = execution.replace('prior_base=prior', 'prior_base=None')
    execution += ("if summary['status'] != 'complete' or summary['completed_folds'] != 5 or not handoff['files_complete']:\n"
                  "    raise RuntimeError('Incomplete OOF: do not pass this Output to diagnostics.')\n")
    notebook['cells'][3] = cell('code', execution, 'complete_oof')
    notebook['cells'].insert(3, cell('code',
        'from s6e10.audit import find_competition_data, fingerprint\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        "actual = {name: fingerprint(DATA / f'{name}.csv') for name in EXPECTED_INPUT_SHA256}\n"
        'if actual != EXPECTED_INPUT_SHA256:\n'
        "    raise ValueError('Competition data hash differs from the frozen S6E10 dataset. No training started.')\n"
        'if FOLDS is not None:\n'
        "    raise ValueError('This handoff Notebook requires all five folds: FOLDS=None.')\n"
        "print('Data identity verified. CPU, unchanged stage07 procedure, all five folds:', RUN)\n", 'preflight'))
    return notebook


def build_distance_te_blend():
    notebook = build_diagnostics()
    notebook['cells'][0] = cell('markdown', '# S6E10: 距離TEの固定比率ブレンド比較\n\n'
        'CPU・Internet不要。Inputは競技データと完了済み13・14のOOF。'
        '同じDraftに両方のworkingファイルが残っていればOutput追加不要。'
        '別Sessionでは両方の保存版Notebook Outputを追加してください。Run Allで全foldを比較します。\n\n'
        '13のinnerで決めたfold別比率を固定し、LGBだけを14のinner選択予測に置き換えます。'
        'データ・コード・分割・ロック・予測を照合。不足や不一致では停止します。'
        '追加学習・重み探索・sealed評価・CSV出力はありません。'
        '08の提出モデルとは異なるnested比較です。過去に見た行の探索評価であり、'
        '独立評価やselection biasゼロは保証しません。結果を見て比率を調整しません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace('OOF_RUN = None', 'REFERENCE_RUN = None\nTE_RUN = None')
    settings = settings.replace('s6e10_cpu_oof_diagnostics_v3', 's6e10_cpu_distance_te_blend_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('distance_te_features', 'feature_comparison', 'distance_te_comparison', 'distance_te_blend'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.distance_te_blend import find_blend_inputs\n'
        'import pandas as pd\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'REFERENCE, TE = find_blend_inputs(reference=REFERENCE_RUN, te=TE_RUN)\n', 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.distance_te_blend import run_distance_te_blend\n'
        'summary = run_distance_te_blend(DATA, REFERENCE, TE, OUTPUT)\n'
        "display(pd.DataFrame(summary['folds'])[['fold','lgb_variant','xgb_weight','cat_weight','reference_auc','replacement_auc','delta']])\n"
        "print('Reference OOF:', summary['reference_nested_oof_auc'])\n"
        "print('Replacement OOF:', summary['replacement_nested_oof_auc'])\n"
        "print('Delta:', summary['pooled_delta'], 'Fold wins:', summary['fold_wins'])\n"
        "print('CPU seconds:', summary['seconds'], 'Report:', OUTPUT / 'summary.json')\n"
        "print(summary['note'])\n", 'blend')
    return notebook


def build_xgb_distance_te():
    notebook = build_distance_te()
    notebook['cells'][0] = cell('markdown', '# S6E10: XGBoostの距離TE比較\n\n'
        'CPU・Internet不要。Inputは競技データ。rawと距離TE1列追加を同じnested分割で比較します。'
        '平滑化100・内部5-fold・XGBoost設定は固定。学習行のTEは当該分割の全ラベルを除外し、'
        '検証・テストのTEは各学習部分だけから作ります。\n\n'
        'FOLDS=[0]で収束・時間を確認後、同じSession/RUNでFOLDS=None。'
        '同じDraftの完了済み13を自動参照し、照合できたraw予測は再利用します。'
        '別Sessionの13/05 Outputを使う場合はREFERENCE_RUNにその正確なフォルダーを指定。'
        '参照なしならrawも学習、不完全・不一致の参照なら学習前に停止します。'
        '候補・反復数はinnerのみで選択。sealed・比率・提出CSVは変更しません。'
        'XGBoost部分の探索比較で、混合全体・提出への効果は未測定です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace('s6e10_cpu_distance_te_v1', 's6e10_cpu_xgb_distance_te_v1')
    settings += ("assert importlib.util.find_spec('xgboost'), 'xgboost required'\n"
                 "_same_draft_reference = Path('/kaggle/working/s6e10_cpu_catboost_complete_v1')\n"
                 'REFERENCE_RUN = _same_draft_reference if _same_draft_reference.is_dir() else None\n')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('diversity', 'catboost_comparison', 'diagnostics', 'oof_outputs', 'xgb_distance_te_comparison'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    execution = ''.join(notebook['cells'][4]['source'])
    execution = execution.replace('s6e10.distance_te_comparison import run_distance_te',
                                  's6e10.xgb_distance_te_comparison import run_xgb_distance_te')
    execution = execution.replace('run_distance_te(DATA, RUN, config, folds=FOLDS)',
                                  'run_xgb_distance_te(DATA, RUN, config, folds=FOLDS, prior_run=REFERENCE_RUN)')
    execution += "print('Raw reference reused:', summary['raw_reference_reused'])\n"
    notebook['cells'][4] = cell('code', execution, 'xgb_distance_te')
    return notebook


def build_dual_distance_te_blend():
    notebook = build_distance_te_blend()
    notebook['cells'][0] = cell('markdown', '# S6E10: LGB・XGB距離TEの固定比率比較\n\n'
        'CPU・Internet不要。Inputは競技データと完了済み13・14・16のOOF。'
        '同じSessionにworkingファイルが残っていれば追加Output不要。別Sessionでは各保存版Outputを追加。'
        'Run Allで元の混合、LGBのみTE、LGB・XGB両方TEを比較します。\n\n'
        '13のfold別inner比率とCatBoostを固定。追加学習・重み探索・sealed評価・CSV出力はありません。'
        '全入力・コード・分割・ロック・予測を照合し、不足・不一致では停止。'
        '08の提出構成とは異なる探索比較です。過去に見たouter行であり、独立評価やselection biasゼロは保証しません。'
        '結果を見て比率を調整せず、3構成から新たな勝者を選ぶ処理もありません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace('TE_RUN = None', 'LGB_TE_RUN = None\nXGB_TE_RUN = None')
    settings = settings.replace('s6e10_cpu_distance_te_blend_v1', 's6e10_cpu_dual_distance_te_blend_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('xgb_distance_te_comparison', 'dual_distance_te_blend'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.dual_distance_te_blend import find_dual_blend_inputs\n'
        'import pandas as pd\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'REFERENCE, LGB_TE, XGB_TE = find_dual_blend_inputs(\n'
        '    reference=REFERENCE_RUN, lgb_te=LGB_TE_RUN, xgb_te=XGB_TE_RUN)\n', 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.dual_distance_te_blend import run_dual_distance_te_blend\n'
        'summary = run_dual_distance_te_blend(DATA, REFERENCE, LGB_TE, XGB_TE, OUTPUT)\n'
        "display(pd.DataFrame(summary['folds'])[['fold','lgb_variant','xgb_variant','xgb_weight','cat_weight','reference_auc','lgb_only_auc','replacement_auc','delta_vs_lgb_only']])\n"
        "print('Original OOF:', summary['reference_nested_oof_auc'])\n"
        "print('LGB-TE only OOF:', summary['lgb_only_nested_oof_auc'])\n"
        "print('LGB/XGB-TE OOF:', summary['replacement_nested_oof_auc'])\n"
        "print('Delta vs original:', summary['pooled_delta'], 'vs LGB-TE only:', summary['delta_vs_lgb_only'])\n"
        "print('Fold wins vs original/LGB-TE only:', summary['fold_wins'], summary['fold_wins_vs_lgb_only'])\n"
        "print('CPU seconds:', summary['seconds'], 'Report:', OUTPUT / 'summary.json')\n"
        "print(summary['note'])\n", 'blend')
    return notebook


def build_distance_te_finalize():
    notebook = build_cat_finalize()
    notebook['cells'][0] = cell('markdown', '# S6E10: CPU 距離TE混合の提出CSV\n\n'
        'Accelerator=None、Internet=Off、InputはS6E10競技データのみ。過去のOutputは不要です。'
        'LGB・XGBのraw/距離TEとraw CatBoostをdevelopment innerだけで比較し、表現・反復数・'
        '混合比率を固定。その後、全学習行の固定5-foldで`/kaggle/working/submission.csv`を生成。'
        '17のOOF比率やスコアは設定に使いません。sealed再評価・自動提出はありません。\n\n'
        'TEは各fit内で5分割cross-fitting、validation/testはそのfitの統計のみ。'
        '同じRUNならhash確認後に完了分を再利用。CSVは提出用1個のみ。'
        '実行時間は未測定です。raw/TE比較分の学習が追加されます。'
        '過去に見たdevelopmentのためselection biasゼロ・Public/Private改善は主張しません。\n', 'intro')
    notebook['cells'][1] = cell('code', ''.join(notebook['cells'][1]['source']).replace(
        's6e10_cpu_catboost_finalize_v1', 's6e10_cpu_distance_te_finalize_v1'), 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('feature_comparison', 'distance_te_features', 'distance_te_finalize'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.distance_te_finalize import run_distance_te_finalize\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        "summary = run_distance_te_finalize(DATA, RUN, Path('/kaggle/working/submission.csv'), config, expected_hashes=EXPECTED_INPUT_SHA256)\n"
        "print('Status:', summary['status'])\n"
        "print('Locked variants:', summary['variants'])\n"
        "print('Locked family weights:', summary['family_weights'])\n"
        "print('Locked rounds:', summary['rounds'])\n"
        "print('Submission rows:', summary['submission_rows'])\n"
        "print('Submission SHA256:', summary['submission_sha256'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'finalize')
    return notebook


def build_cat_distance_te():
    notebook = build_xgb_distance_te()
    notebook['cells'][0] = cell('markdown', '# S6E10: CatBoostの距離TE比較\n\n'
        'CPU・Internet=Off・InputはS6E10競技データ。rawと数値の距離TE1列追加を比較。'
        '平滑化100・label-independentな5-fold TE・CatBoost設定は固定。'
        'innerで表現と反復数を選び、outerは固定学習で評価します。'
        'FOLDS=[0]で時間・収束を確認後、同じSession/RUNでFOLDS=None。'
        'pilotで候補を落としません。sealed評価・比率探索・提出CSVはありません。\n\n'
        '完了済み13/07 Outputがあれば自動検出し、照合済みraw outer予測を再利用。'
        '参照なしでもCatBoostだけ学習します。旧OutputにはCatBoost inner予測がないため、'
        'raw innerは再学習し、反復数・AUCの一致も確認。複数参照はREFERENCE_RUNで指定。'
        '不一致の参照では停止し、黙って再学習しません。各候補のinner予測を保存します。'
        'CatBoost単体の探索比較で、現提出18の混合改善を保証するものではありません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings[:settings.index('_same_draft_reference =')]
    settings = settings.replace('s6e10_cpu_xgb_distance_te_v1', 's6e10_cpu_cat_distance_te_v1')
    settings += "assert importlib.util.find_spec('catboost'), 'catboost required'\nREFERENCE_RUN = None\n"
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    text = (ROOT / 's6e10' / 'cat_distance_te_comparison.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'cat_distance_te_comparison.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    execution = ''.join(notebook['cells'][4]['source'])
    execution = execution.replace('s6e10.xgb_distance_te_comparison import run_xgb_distance_te',
        's6e10.cat_distance_te_comparison import find_raw_reference, run_cat_distance_te')
    execution = execution.replace('summary = run_xgb_distance_te(DATA, RUN, config, folds=FOLDS, prior_run=REFERENCE_RUN)',
        "prior = find_raw_reference(override=REFERENCE_RUN)\n"
        "print('Raw outer reference:', prior)\n"
        'summary = run_cat_distance_te(DATA, RUN, config, folds=FOLDS, prior_run=prior)')
    execution = execution.replace('raw_reference_reused', 'raw_outer_reference_reused')
    execution = execution.replace('Raw reference reused:', 'Raw outer reference reused:')
    notebook['cells'][4] = cell('code', execution, 'cat_distance_te')
    return notebook


def build_cat_te_blend():
    notebook = build_dual_distance_te_blend()
    notebook['cells'][0] = cell('markdown', '# S6E10: 距離TE混合へのCatBoost追加比較\n\n'
        'CPU・Internet=Off。競技Inputと完了済み13・14・16・19のOOF Outputを追加し、Run All。'
        '同じSessionにworkingファイルが残っていればOutput追加不要です。'
        '複数候補がある場合は設定セルで各RUNを指定。欠落・不一致では停止します。\n\n'
        '各foldのinnerだけでLGB/XGB比率を選び、Catなし・raw Cat追加・19で選んだCat追加の'
        '3手順を比較。比率は0/25/50/75/100%の固定候補から選び、新しいouter混合評価前に保存。'
        '追加学習・sealed評価・CSV出力はありません。18の固定提出構成とは別のnested比較です。'
        '過去に見たdevelopmentでの探索評価なので、結果から比率を再調整しません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace('XGB_TE_RUN = None', 'XGB_TE_RUN = None\nCAT_TE_RUN = None')
    settings = settings.replace('s6e10_cpu_dual_distance_te_blend_v1', 's6e10_cpu_cat_te_blend_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('cat_distance_te_comparison', 'cat_te_blend'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.cat_te_blend import find_cat_blend_inputs\n'
        'import pandas as pd\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'REFERENCE, LGB_TE, XGB_TE, CAT_TE = find_cat_blend_inputs(\n'
        '    reference=REFERENCE_RUN, lgb_te=LGB_TE_RUN, xgb_te=XGB_TE_RUN, cat_te=CAT_TE_RUN)\n', 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.cat_te_blend import run_cat_te_blend\n'
        'summary = run_cat_te_blend(DATA, REFERENCE, LGB_TE, XGB_TE, CAT_TE, OUTPUT)\n'
        "display(pd.DataFrame(summary['folds'])[['fold','lgb_variant','xgb_variant','cat_variant','xgb_weight','raw_cat_weight','selected_cat_weight','base_auc','raw_cat_auc','selected_cat_auc','delta_vs_base','delta_vs_raw_cat']])\n"
        "print('TE LGB/XGB OOF:', summary['base_nested_oof_auc'])\n"
        "print('With raw CatBoost OOF:', summary['raw_cat_nested_oof_auc'])\n"
        "print('With inner-selected CatBoost OOF:', summary['selected_cat_nested_oof_auc'])\n"
        "print('Delta vs base/raw Cat:', summary['pooled_delta'], summary['delta_vs_raw_cat'])\n"
        "print('Fold wins vs base/raw Cat:', summary['fold_wins'], summary['fold_wins_vs_raw_cat'])\n"
        "print('CPU seconds:', summary['seconds'], 'Report:', OUTPUT / 'summary.json')\n"
        "print(summary['note'])\n", 'blend')
    return notebook


def build_recover_te_oof():
    notebook = build_cat_distance_te()
    notebook['cells'][0] = cell('markdown', '# S6E10: 未保存の16・19 OOFを復旧\n\n'
        '新しいNotebookとして取り込み、CPU・Internet=Off。競技データと保存済みS6E10 Output'
        '（完了済み13を含むVersion）をInputに追加。Run Allを先にせず、'
        '**Save Version → Save & Run All**で一度だけ実行してください。\n\n'
        '参照を照合後、16・19を同じ設定で5-fold実行。XGB raw inner/outerとCat raw outerは再利用し、'
        '未保存のCat raw innerとTEを学習します。LGB再学習・sealed評価・比率探索・CSV出力はありません。'
        '不足・データ/コード/環境不一致では学習前に停止します。所要時間は未測定です。\n\n'
        '成功後、Outputの2つのRUNにsummary.json（status=complete、completed_folds=5）とpredictions.npzを確認。'
        '20にこの保存版Outputと従来のS6E10 Output（13・14）を追加してRun All。'
        'ログだけでは引き継げません。旧13・14の保存Versionは残してください。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace('FOLDS = [0]', 'FOLDS = None')
    settings += ("N_SPLITS = 5\n"
                 "XGB_RUN = Path('/kaggle/working/s6e10_cpu_xgb_distance_te_v1')\n"
                 "CAT_RUN = Path('/kaggle/working/s6e10_cpu_cat_distance_te_v1')\n")
    settings = '\n'.join(line for line in settings.splitlines() if not line.startswith('RUN = ')) + '\n'
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    text = (ROOT / 's6e10' / 'recover_te_oof.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'recover_te_oof.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data, fingerprint\n'
        'from s6e10.diagnostics import find_oof_run\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        "actual = {name: fingerprint(DATA / f'{name}.csv') for name in EXPECTED_INPUT_SHA256}\n"
        'if actual != EXPECTED_INPUT_SHA256:\n'
        "    raise ValueError('Competition data hash differs. No training started.')\n"
        'REFERENCE = find_oof_run(override=REFERENCE_RUN, report=True)\n', 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.recover_te_oof import run_recovery\n'
        'config = BaselineConfig(n_splits=N_SPLITS, threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_recovery(DATA, REFERENCE, XGB_RUN, CAT_RUN, config, folds=FOLDS)\n'
        "print('Recovery status:', summary['status'])\n"
        "for name, folder in [('xgb', XGB_RUN), ('cat', CAT_RUN)]:\n"
        "    result = summary[name]\n"
        "    print(name, result['status'], 'completed folds:', result['completed_folds'], 'Output:', folder)\n"
        "print('After successful Save & Run All, attach this saved Output and old 13/14 Output to Notebook20.')\n",
        'recover')
    return notebook


def build_cat_te_finalize():
    notebook = build_distance_te_finalize()
    notebook['cells'][0] = cell('markdown', '# S6E10: 距離TE・3モデルの提出CSV\n\n'
        '新しいNotebookに取り込み、CPU（Accelerator=None）・Internet=Off。'
        'InputはS6E10競技データだけ。**Save Version → Save & Run All**で実行します。\n\n'
        'LGB・XGB・CatBoostのraw/距離TE、学習回数、粗い混合比率をdevelopment innerだけで固定。'
        'その後、固定5-foldで`/kaggle/working/submission.csv`を1個生成。'
        'CatBoostはrawや重み0に戻れるため、必ずTEが採用されるとは限りません。'
        'outer・Publicで比率を調整せず、sealedは再評価しません。'
        '20のOOF改善はこの提出手順のスコアを保証しません。\n\n'
        'TEは各fit内の5分割cross-fitting。validation/testはそのfitの統計のみ。'
        '同じRUNはデータ・コード・環境・分割・予測hash一致時だけ再利用します。'
        '完了後はOutputの`submission.csv`を提出。実機時間は未測定です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace(
        's6e10_cpu_distance_te_finalize_v1', 's6e10_cpu_cat_te_finalize_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    text = (ROOT / 's6e10' / 'cat_te_finalize.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'cat_te_finalize.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    finalize = ''.join(notebook['cells'][3]['source']).replace(
        's6e10.distance_te_finalize', 's6e10.cat_te_finalize').replace(
        'run_distance_te_finalize', 'run_cat_te_finalize')
    notebook['cells'][3] = cell('code', finalize, 'finalize')
    return notebook


def build_distance_profiles():
    notebook = build_distance_te()
    notebook['cells'][0] = cell('markdown', '# S6E10: 距離別の乗客構成を比較\n\n'
        'CPU・Internet=Off、InputはS6E10競技データのみ。距離TEを基準に、同じ距離の'
        '平均年齢・Businessクラス比率・Business travel比率の3列追加を比較します。'
        '統計は各fitの行のみ。距離TEの平滑化100・cross-fitting 5-foldとモデル設定は固定。\n\n'
        'まずFOLDS=[0]でRun All。収束・時間を確認後、FOLDS=Noneに変更し、'
        '**Save Version → Save & Run All**で5-fold Outputを保存します。'
        '同じSession/RUN内の再実行では照合済みfoldを再利用します。候補と学習回数はinnerだけで選択。'
        'outerの結果から列や閾値を再調整せず、sealed評価・比率探索・提出CSV生成は行いません。'
        'LightGBM部分の探索比較で、現在の提出全体への効果は未確認です。'
        '完了した5-fold Outputは保存してください。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_cpu_distance_te_v1', 's6e10_cpu_distance_profiles_v1')
    settings = settings.replace('FOLDS = [0]', 'FOLDS = None')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('distance_profiles', 'profile_comparison'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('Frozen distance TE comparison', 'Frozen distance profile comparison')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    execution = ''.join(notebook['cells'][4]['source']).replace('s6e10.distance_te_comparison import run_distance_te',
        's6e10.profile_comparison import run_profile_comparison').replace('run_distance_te(DATA', 'run_profile_comparison(DATA')
    execution = execution.replace('folds=FOLDS)', 'folds=FOLDS, expected_hashes=EXPECTED_INPUT_SHA256)')
    execution = execution.replace('raw_auc', 'reference_auc').replace('raw_nested_oof_auc', 'reference_nested_oof_auc')
    execution = execution.replace('Nested raw/selected:', 'Nested TE/selected:')
    notebook['cells'][4] = cell('code', execution, 'profiles')
    return notebook


def build_profile_blend():
    notebook = build_cat_te_blend()
    notebook['cells'][0] = cell('markdown', '# S6E10: 乗客構成LGBの固定比率比較\n\n'
        'CPU・Internet=Off。Inputは競技データ、保存済み13・14 OOF、16・19 OOF、23の5-fold完了Output。'
        '16・19はprivate Dataset `kukukucode/s6e10-te-oof-v2`でも可。20 Outputは不要です。'
        'ログや提出CSVはOOFの代わりになりません。不足・複数候補・不一致では停止します。\n\n'
        '20の比率を元のinner予測と同じルールから復元し、固定してLGBのみ置換。'
        '新しいLGBで比率を選び直さず、XGB・CatBoost予測は保持。'
        '元の20混合・23の距離TE基準混合・23のinner選択済み乗客構成混合を報告します。'
        '追加学習・GPU・sealed評価・提出CSV生成はありません。'
        '22の固定提出構成とは別の探索比較で、Public/Privateの改善は未確認です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('CAT_TE_RUN = None', 'CAT_TE_RUN = None\nPROFILE_RUN = None')
    settings = settings.replace('s6e10_cpu_cat_te_blend_v1', 's6e10_cpu_profile_blend_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('distance_profiles', 'profile_comparison', 'profile_oof', 'profile_blend'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.profile_blend import find_profile_blend_inputs\n'
        'import pandas as pd\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'REFERENCE, LGB_TE, XGB_TE, CAT_TE, PROFILES = find_profile_blend_inputs(\n'
        '    reference=REFERENCE_RUN, lgb_te=LGB_TE_RUN, xgb_te=XGB_TE_RUN, cat_te=CAT_TE_RUN, profiles=PROFILE_RUN)\n', 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.profile_blend import run_profile_blend\n'
        'summary = run_profile_blend(DATA, REFERENCE, LGB_TE, XGB_TE, CAT_TE, PROFILES, OUTPUT)\n'
        "display(pd.DataFrame(summary['folds'])[['fold','profile_variant','xgb_weight','cat_weight','original_auc','reference_auc','replacement_auc','delta','delta_vs_original']])\n"
        "print('Original stage20 OOF:', summary['original_nested_oof_auc'])\n"
        "print('TE reference/profile OOF:', summary['reference_nested_oof_auc'], summary['replacement_nested_oof_auc'])\n"
        "print('Delta vs TE reference/original:', summary['pooled_delta'], summary['delta_vs_original'])\n"
        "print('Fold wins/losses/ties:', summary['fold_wins'], summary['fold_losses'], summary['fold_ties'])\n"
        "print('Original/reference LGB identical:', summary['reference_lgb_identical'])\n"
        "print('CPU seconds:', summary['seconds'], 'Report:', OUTPUT / 'summary.json')\n"
        "print(summary['note'])\n", 'blend')
    return notebook


def build_profile_finalize():
    notebook = build_cat_te_finalize()
    notebook['cells'][0] = cell('markdown', '# S6E10: 乗客構成を含む提出CSV\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off。InputはS6E10競技データのみ。'
        '**Save Version → Save & Run All**で一度実行します。OOF Outputの追加は不要です。\n\n'
        '既存のraw/距離TE選択にLGBの乗客構成3列を候補追加。特徴量・学習回数・粗い比率を'
        'development innerだけで固定し、固定5-foldで`/kaggle/working/submission.csv`を1個生成。'
        '統計は各fit内のみ、TEは5分割cross-fitting。sealedは再評価しません。'
        '24のOOF改善はこの提出手順のスコアを保証しません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace(
        's6e10_cpu_cat_te_finalize_v1', 's6e10_cpu_profile_finalize_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('distance_profiles', 'profile_finalize'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    finalize = ''.join(notebook['cells'][3]['source']).replace(
        's6e10.cat_te_finalize', 's6e10.profile_finalize').replace('run_cat_te_finalize', 'run_profile_finalize')
    notebook['cells'][3] = cell('code', finalize, 'finalize')
    return notebook


def build_distance_frequency():
    notebook = build_distance_profiles()
    notebook['cells'][0] = cell('markdown', '# S6E10: 距離の出現頻度を比較\n\n'
        'CPU・Internet=Off、Inputは競技データのみ。新しいNotebookに取り込み、'
        '**Save Version → Save & Run All**で5-foldを実行・保存します。'
        '既定はFOLDS=None。過去のOOF Outputの追加は不要です。\n\n'
        '距離TE＋乗客構成3列を固定し、各fit内の距離出現回数のlog1pを1列だけ追加。'
        '検証・テストの回数は使わず、未知距離は0。候補・学習回数はinnerで選び、'
        'outerで比較します。sealed評価・比率変更・提出CSV生成は行いません。'
        '過去に見たdevelopmentの探索比較で、提出全体への効果は未測定です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_cpu_distance_profiles_v1',
                                                             's6e10_cpu_distance_frequency_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('distance_frequency', 'paired_lgb', 'frequency_comparison'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('profile comparison', 'frequency comparison')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    execution = ''.join(notebook['cells'][4]['source']).replace('s6e10.profile_comparison import run_profile_comparison',
        's6e10.frequency_comparison import run_frequency_comparison').replace('run_profile_comparison(DATA',
        'run_frequency_comparison(DATA').replace('Nested TE/selected:', 'Nested profiles/frequency-selected:')
    notebook['cells'][4] = cell('code', execution, 'frequency')
    return notebook


def build_frequency_blend():
    notebook = build_profile_blend()
    notebook['cells'][0] = cell('markdown', '# S6E10: 距離頻度LGBの固定比率比較\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off。Inputは競技データ、'
        '13・14を含む保存済みS6E10 Output、Dataset `kukukucode/s6e10-te-oof-v2`（16・19）、'
        '**S6E10-2 Version 6のOutput**（26）。23・24のOutputは不要です。'
        'Run Allで計算し、Save Versionで結果を保存してください。\n\n'
        '元の20混合、26の乗客構成基準混合、26のinner選択済み頻度混合を比較。'
        '20の比率を元のinner予測と固定ルールから復元し、両方の26予測には同じ比率を適用します。'
        '変えるのはLGB予測だけ。追加学習・比率の再探索・sealed評価・提出CSV生成はありません。'
        '25の固定提出構成とは別の探索比較で、Public/Privateへの効果は未確認です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('PROFILE_RUN = None', 'FREQUENCY_RUN = None')
    settings = settings.replace('s6e10_cpu_profile_blend_v1', 's6e10_cpu_frequency_blend_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('distance_frequency', 'paired_lgb', 'frequency_comparison', 'frequency_oof', 'frequency_blend'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('s6e10.profile_blend import find_profile_blend_inputs',
        's6e10.frequency_blend import find_frequency_blend_inputs').replace('find_profile_blend_inputs(',
        'find_frequency_blend_inputs(').replace('PROFILES', 'FREQUENCY').replace('profiles=PROFILE_RUN', 'frequency=FREQUENCY_RUN')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    execution = ''.join(notebook['cells'][4]['source']).replace('s6e10.profile_blend import run_profile_blend',
        's6e10.frequency_blend import run_frequency_blend').replace('run_profile_blend(',
        'run_frequency_blend(').replace('PROFILES', 'FREQUENCY').replace('profile_variant', 'frequency_variant')
    execution = execution.replace('TE reference/profile OOF:', 'Profile reference/frequency-selected OOF:')
    execution = execution.replace('Delta vs TE reference/original:', 'Delta vs profile reference/original:')
    notebook['cells'][4] = cell('code', execution, 'blend')
    return notebook


def build_frequency_finalize():
    notebook = build_profile_finalize()
    notebook['cells'][0] = cell('markdown', '# S6E10: 距離頻度を含む提出CSV\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off。InputはS6E10競技データのみ。'
        '**Save Version → Save & Run All**で実行・保存します。過去のOOF Outputは不要です。\n\n'
        '25と同じraw/距離TE/乗客構成のinner選択を行い、LGBの距離頻度1列を追加候補として判定。'
        '改善が既存の最小差を超えた場合だけ採用します。統計は各fit内のみ、TEは5分割cross-fitting。'
        '学習回数・粗い比率をinnerで固定し、固定5-foldで`/kaggle/working/submission.csv`を1個生成。'
        'sealedは再評価しません。27の探索OOF改善は提出スコアを保証しません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace(
        's6e10_cpu_profile_finalize_v1', 's6e10_cpu_frequency_finalize_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('distance_frequency', 'frequency_finalize'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    finalize = ''.join(notebook['cells'][3]['source']).replace(
        's6e10.profile_finalize', 's6e10.frequency_finalize').replace('run_profile_finalize', 'run_frequency_finalize')
    notebook['cells'][3] = cell('code', finalize, 'finalize')
    return notebook


def build_capacity():
    notebook = build_distance_frequency()
    notebook['cells'][0] = cell('markdown', '# S6E10: LightGBMの31/63葉を比較\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off、Inputは競技データのみ。'
        '既定の`FOLDS=None`で5-foldを実行。pilotが必要なら`FOLDS=[0]`で収束・時間を確認します。'
        '**Save Version → Save & Run All**でOutputを保存します。過去のOOF Outputは不要です。\n\n'
        '距離TE・乗客構成・頻度を固定し、変えるのはLGBのnum_leaves=31/63だけ。'
        '各fit内の統計と5分割TEを両候補で共有し、innerで容量・学習回数を固定してouterで比較。'
        'pilotのAUCで候補を選別しません。XGB/Cat学習・比率変更・sealed評価・提出CSV生成はありません。'
        '28の提出全体とは別の探索比較です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace(
        's6e10_cpu_distance_frequency_v1', 's6e10_cpu_lgb_capacity_v1')
    settings = settings.replace('FOLDS = [0]', 'FOLDS = None')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('paired_lgb_models', 'capacity_comparison'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('frequency comparison', 'capacity comparison')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    execution = ''.join(notebook['cells'][4]['source']).replace('s6e10.frequency_comparison import run_frequency_comparison',
        's6e10.capacity_comparison import run_capacity_comparison').replace('run_frequency_comparison(DATA',
        'run_capacity_comparison(DATA').replace('Nested profiles/frequency-selected:', 'Nested leaves31/inner-selected:')
    notebook['cells'][4] = cell('code', execution, 'capacity')
    return notebook


def build_capacity_blend():
    notebook = build_frequency_blend()
    notebook['cells'][0] = cell('markdown', '# S6E10: LightGBM容量の固定比率比較\n\n'
        'CPU・Internet=Off。Inputは競技データ、13・14を含む保存済みS6E10 Output、'
        'Dataset `kukukucode/s6e10-te-oof-v2`（16・19）、**29の5-fold完了済みOutput**。'
        '26のOutputは不要です。Run Allで計算し、Save Versionで結果を保存します。\n\n'
        '元の20混合、29の31葉基準混合、29のinner選択済み31/63葉混合を比較。'
        'XGB/Cat予測と20のinnerルールから復元した比率を固定し、LGBだけ差し替えます。'
        '追加学習・新たな比率探索・sealed評価・提出CSV生成はありません。'
        '28の固定提出構成とは別の探索比較です。欠落・不一致では学習せず停止します。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('FREQUENCY_RUN', 'CAPACITY_RUN')
    settings = settings.replace('s6e10_cpu_frequency_blend_v1', 's6e10_cpu_capacity_blend_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('paired_lgb_models', 'capacity_comparison', 'capacity_oof', 'capacity_blend'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('frequency', 'capacity').replace('FREQUENCY', 'CAPACITY')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    execution = ''.join(notebook['cells'][4]['source']).replace('frequency', 'capacity').replace('FREQUENCY', 'CAPACITY')
    execution = execution.replace('Profile reference/capacity-selected OOF:', 'Leaves31 reference/inner-selected OOF:')
    execution = execution.replace('Delta vs profile reference/original:', 'Delta vs leaves31 reference/original:')
    notebook['cells'][4] = cell('code', execution, 'blend')
    return notebook


def build_capacity_finalize():
    notebook = build_frequency_finalize()
    notebook['cells'][0] = cell('markdown', '# S6E10: LightGBM容量を含む提出CSV\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off。InputはS6E10競技データ。'
        '28の保存済みOutputは任意（29・30は不要）。**Save Version → Save & Run All**で実行・保存。\n\n'
        '28のinner選択を維持し、距離TE・乗客構成・頻度を使う63葉LGBを1候補だけ追加。'
        '同じinnerで既存の最小差を超えた場合のみ採用し、回数・粗い比率を固定して5-fold学習します。'
        'TEはfit内5分割cross-fitting。sealed・最終検証スコアは計算しません。\n\n'
        '28のinner予測はデータ・コード・環境・分割の完全一致を確認して再利用。'
        '28の混合済み最終予測は全設定が同じ場合のみ再利用し、容量変更時は各モデルを再学習します。'
        '31ではモデル別に予測を保存して途中再開できます。'
        '提出用は`/kaggle/working/submission.csv`の1個。最後に報告済み28のhashと比較します。'
        '30の探索OOFはこの提出構成を評価した結果ではありません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace(
        's6e10_cpu_frequency_finalize_v1', 's6e10_cpu_capacity_finalize_v1')
    settings += ('BASELINE_RUN = None  # Optional exact saved stage28 output folder\n'
                 "PREVIOUS_SUBMISSION_SHA256 = 'da201fb97f47f2603c4c8b550e3cac736bcfaf9cd23d33b246f28480afd4c329'\n")
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    text = (ROOT / 's6e10' / 'capacity_finalize.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'capacity_finalize.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    finalize = ''.join(notebook['cells'][3]['source']).replace(
        'from s6e10.frequency_finalize import run_frequency_finalize',
        'from s6e10.capacity_finalize import run_capacity_finalize, find_baseline_run')
    finalize = finalize.replace('summary = run_frequency_finalize(',
        "PRIOR = find_baseline_run(BASELINE_RUN)\nprint('Optional stage28 reference:', PRIOR)\nsummary = run_capacity_finalize(")
    finalize = finalize.replace('expected_hashes=EXPECTED_INPUT_SHA256)',
        'expected_hashes=EXPECTED_INPUT_SHA256, baseline_run=PRIOR)')
    finalize += ("print('Locked LGB leaves:', summary['lgb_num_leaves'])\n"
                 "print('Same as reported stage28 CSV:', summary['submission_sha256'] == PREVIOUS_SUBMISSION_SHA256)\n")
    notebook['cells'][3] = cell('code', finalize, 'finalize')
    return notebook


def build_seed_average():
    notebook = build_capacity()
    notebook['cells'][0] = cell('markdown', '# S6E10: LightGBMの固定3-seed平均\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off。InputはS6E10競技データのみ。'
        '既定の`FOLDS=None`で5-fold。時間確認だけなら`FOLDS=[0]`。'
        '**Save Version → Save & Run All**でOOF Outputを保存します。\n\n'
        '63葉・距離TE/乗客構成/頻度を固定し、seed42と42/2026/3407の等重み平均を比較。'
        'TE分割とモデルseedを変え、outer/inner分割は共有します。回数は各seedのinnerで固定。'
        '良いseedだけを選びません。LGB部分の探索比較で、31の提出全体の改善は未検証です。'
        'XGB/Cat学習・sealed評価・提出CSV生成はありません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace(
        's6e10_cpu_lgb_capacity_v1', 's6e10_cpu_lgb_seed_average_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    text = (ROOT / 's6e10' / 'seed_comparison.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'seed_comparison.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('capacity comparison', 'seed average comparison')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.seed_comparison import run_seed_comparison\n'
        'import pandas as pd\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_seed_comparison(DATA, RUN, config, folds=FOLDS, expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "display(pd.DataFrame(summary['folds']))\n"
        "print('Status:', summary['status'])\n"
        "print('Nested seed42/average:', summary['reference_nested_oof_auc'], summary['average_nested_oof_auc'])\n"
        "print('Pilot AUC:', summary['partial_auc'])\n"
        "print('Paired nested delta:', summary['pooled_delta'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'seed-average')
    return notebook


def build_original_audit():
    from s6e10.original_audit import ORIGINAL_SHA256
    hashes = json.loads((ROOT / 'reports/audits/data_audit.json').read_text(encoding='utf-8'))['input_sha256']
    hashes = {name: hashes[name] for name in ('train', 'test', 'sample_submission')}
    notebook = build()
    notebook['cells'][0] = cell('markdown', '# S6E10: 元データの重複・距離分布監査\n\n'
        'CPU・Internet=Off。InputはS6E10競技データとDataset '
        '`arseniyshutko/binary-aviation-satisfaction-129k`。過去のOOF Outputは不要です。'
        'Run Allで診断、Save Versionで結果を保存します。\n\n'
        '元データのhashを固定し、全21列の完全一致と1列違いの候補を調べます。'
        'ラベル対応はdevelopmentのみ。sealed/testは特徴量だけ確認。学習・TE生成・CSV出力はありません。'
        '近い候補は同一人物/路線の証明ではありません。全件の所要時間は未測定です。\n', 'intro')
    notebook['cells'][1] = cell('code',
        'from pathlib import Path\nimport sys\nimport importlib\nimport importlib.util\n'
        "assert all(importlib.util.find_spec(x) for x in ['numpy','pandas','sklearn']), 'numpy/pandas/sklearn required'\n"
        'DATA_OVERRIDE = None\nORIGINAL_OVERRIDE = None\n'
        "OUTPUT = Path('/kaggle/working/s6e10_cpu_original_audit_v1')\n"
        f'EXPECTED_INPUT_SHA256 = {hashes!r}\n'
        f'EXPECTED_ORIGINAL_SHA256 = {ORIGINAL_SHA256!r}\n', 'settings')
    source = "PACKAGE = Path('/kaggle/working/s6e10')\nPACKAGE.mkdir(parents=True, exist_ok=True)\n"
    source += "(PACKAGE / '__init__.py').write_text('', encoding='utf-8')\n"
    source += "if '/kaggle/working' not in sys.path: sys.path.insert(0, '/kaggle/working')\n"
    for name in ('audit','artifacts','original_audit'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += "for name in list(sys.modules):\n    if name == 's6e10' or name.startswith('s6e10.'):\n        del sys.modules[name]\nimportlib.invalidate_caches()\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.original_audit import find_original_data, run_original_audit\nimport pandas as pd\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'ORIGINAL = find_original_data(override=ORIGINAL_OVERRIDE, expected_sha256=EXPECTED_ORIGINAL_SHA256)\n'
        "print('Data:', DATA, 'Original:', ORIGINAL)\n"
        'summary = run_original_audit(DATA, ORIGINAL, OUTPUT, expected_hashes=EXPECTED_INPUT_SHA256, expected_original=EXPECTED_ORIGINAL_SHA256)\n'
        "display(pd.DataFrame(summary['overlaps']['exact']).T)\n"
        "display(pd.DataFrame(summary['overlaps']['one_field']).T)\n"
        "print('Original rows:', summary['original_rows'])\n"
        "print('Distance coverage:', summary['distance'])\n"
        "print('CPU seconds:', summary['seconds'], 'Report:', OUTPUT / 'summary.json')\n"
        "print(summary['note'])\n", 'audit')
    return notebook


def build_original_prior():
    from s6e10.original_audit import ORIGINAL_SHA256
    notebook = build_capacity()
    notebook['cells'][0] = cell('markdown', '# S6E10: 重複除外後の元データ距離統計を比較\n\n'
        'CPU・Internet=Off。Inputは競技データとDataset '
        '`arseniyshutko/binary-aviation-satisfaction-129k`。過去のOOF Outputは不要です。'
        '既定`FOLDS=None`で5-foldを比較。収束・時間だけを確認する場合は`FOLDS=[0]`にします。'
        'pilotのAUCで候補は選別しません。Save VersionでOutputを保存してください。\n\n'
        '競技train/testの全21特徴量に完全一致・1列違いする元データ行を、ラベルを使わず先に除外。'
        'sealed/testの特徴量は除外だけに使用します。残りの元データから距離別の平滑化平均と件数の2列を追加。'
        'LGB63葉・既存のfit内TE/乗客構成/頻度は固定し、innerで特徴量・学習回数を決めます。'
        '学習行追加・ラベルの転記・sealed評価・提出CSV生成はありません。実機時間・精度改善は未検証です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_cpu_lgb_capacity_v1', 's6e10_cpu_original_distance_prior_v1')
    settings += f'ORIGINAL_OVERRIDE = None\nEXPECTED_ORIGINAL_SHA256 = {ORIGINAL_SHA256!r}\n'
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('original_audit', 'original_distance', 'original_comparison'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += "for name in list(sys.modules):\n    if name == 's6e10' or name.startswith('s6e10.'):\n        del sys.modules[name]\nimport importlib\nimportlib.invalidate_caches()\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source'])
    preflight = preflight.replace('Frozen distance capacity comparison:', 'Frozen original-distance comparison:')
    preflight += ('from s6e10.original_audit import find_original_data\n'
        'ORIGINAL = find_original_data(override=ORIGINAL_OVERRIDE, expected_sha256=EXPECTED_ORIGINAL_SHA256)\n'
        "print('Pinned original:', ORIGINAL)\n")
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    notebook['cells'][4] = cell('code',
        'import pandas as pd\nfrom s6e10.models import BaselineConfig\n'
        'from s6e10.original_comparison import run_original_comparison\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_original_comparison(DATA, ORIGINAL, RUN, config, folds=FOLDS, '
        'expected_hashes=EXPECTED_INPUT_SHA256, expected_original=EXPECTED_ORIGINAL_SHA256)\n'
        "display(pd.DataFrame(summary['folds'])[['fold','selected_variant','selected_rounds','reference_auc','selected_auc','delta','seconds']])\n"
        "print('Status:', summary['status'])\n"
        "print('Nested reference/selected:', summary['reference_nested_oof_auc'], summary['selected_nested_oof_auc'])\n"
        "print('Pilot AUC:', summary['partial_auc'], 'Paired delta:', summary['pooled_delta'])\n"
        "print('Source exclusion:', summary['original_source'])\n"
        "print('CPU seconds including source screening:', summary['total_invocation_seconds'])\n"
        "print(summary['note'])\n", 'original_prior')
    return notebook


def build_original_model():
    from s6e10.original_audit import ORIGINAL_SHA256
    notebook = build_capacity()
    notebook['cells'][0] = cell('markdown', '# S6E10: 元データモデルの予測確率を比較\n\n'
        'CPU・Internet=Off。Inputは競技データとDataset '
        '`arseniyshutko/binary-aviation-satisfaction-129k`。過去のOOFは不要です。'
        '既定`FOLDS=None`で5-fold。pilotは`[0]`で確認後、同じRUNで`None`へ戻します。'
        'Save VersionでOutputを保存してください。\n\n'
        '35と同じ完全一致・1列違いの元データ行を除外し、残りだけで固定LGB63葉・500回を学習。'
        '元データ由来の予測確率を1列追加し、innerで採否・競技モデルの学習回数を固定してouterで比較します。'
        '元データモデルは実行ごとに1回学習し、カテゴリ辞書も元データだけで作ります。'
        'pilotのAUCで候補は選別せず、ラベル転記・sealed評価・提出CSV生成は行いません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_cpu_lgb_capacity_v1', 's6e10_cpu_original_model_probability_v1')
    settings += f'ORIGINAL_OVERRIDE = None\nEXPECTED_ORIGINAL_SHA256 = {ORIGINAL_SHA256!r}\n'
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('original_audit', 'original_distance', 'original_model', 'original_model_comparison'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += "for name in list(sys.modules):\n    if name == 's6e10' or name.startswith('s6e10.'):\n        del sys.modules[name]\nimport importlib\nimportlib.invalidate_caches()\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('Frozen distance capacity comparison:', 'Frozen source-model comparison:')
    preflight += ('from s6e10.original_audit import find_original_data\n'
        'ORIGINAL = find_original_data(override=ORIGINAL_OVERRIDE, expected_sha256=EXPECTED_ORIGINAL_SHA256)\n'
        "print('Pinned original:', ORIGINAL)\n")
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    notebook['cells'][4] = cell('code',
        'import pandas as pd\nfrom s6e10.models import BaselineConfig\n'
        'from s6e10.original_model_comparison import run_original_model_comparison\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_original_model_comparison(DATA, ORIGINAL, RUN, config, folds=FOLDS, '
        'expected_hashes=EXPECTED_INPUT_SHA256, expected_original=EXPECTED_ORIGINAL_SHA256)\n'
        "display(pd.DataFrame(summary['folds'])[['fold','selected_variant','selected_rounds','reference_auc','selected_auc','delta','seconds']])\n"
        "print('Status:', summary['status'])\n"
        "print('Nested reference/selected:', summary['reference_nested_oof_auc'], summary['selected_nested_oof_auc'])\n"
        "print('Pilot AUC:', summary['partial_auc'], 'Paired delta:', summary['pooled_delta'])\n"
        "print('Source recipe:', summary['original_source'])\n"
        "print('Source model seconds:', summary['source_model_seconds'])\n"
        "print('CPU seconds including source preparation:', summary['total_invocation_seconds'])\n"
        "print(summary['note'])\n", 'original_model')
    return notebook


def build_compound():
    notebook = build_capacity()
    notebook['cells'][0] = cell('markdown', '# S6E10: 距離×属性の複合TEを比較\n\n'
        'CPU・Internet=Off。Inputは競技データのみ。元データ・過去のOOFは不要です。'
        '既定`FOLDS=[0]`で収束・時間を確認し、その後`None`で5-foldへ。'
        'Save Version → Save & Run AllでOutputを保存します。\n\n'
        'LGB63葉・距離TE/乗客構成/頻度を固定し、距離×Class・距離×Type of TravelのTEを2列追加。'
        '少数の組み合わせは距離平均へ、距離平均は全体平均へ平滑化（両方100固定）。'
        '各学習行のTEと事前平均は5分割で自身のラベルを除外。innerで特徴量・学習回数を固定し、outerで比較。'
        'pilotは候補選別に使いません。sealed評価・比率変更・提出CSV生成はありません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_cpu_lgb_capacity_v1', 's6e10_cpu_compound_distance_te_v1')
    notebook['cells'][1] = cell('code', settings.replace('FOLDS = None', 'FOLDS = [0]'), 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('compound_distance', 'compound_comparison'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += "for name in list(sys.modules):\n    if name == 's6e10' or name.startswith('s6e10.'):\n        del sys.modules[name]\nimport importlib\nimportlib.invalidate_caches()\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('Frozen distance capacity comparison:', 'Frozen compound distance comparison:')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    notebook['cells'][4] = cell('code',
        'import pandas as pd\nfrom s6e10.models import BaselineConfig\n'
        'from s6e10.compound_comparison import run_compound_comparison\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_compound_comparison(DATA, RUN, config, folds=FOLDS, expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "display(pd.DataFrame(summary['folds'])[['fold','selected_variant','selected_rounds','reference_auc','selected_auc','delta','seconds']])\n"
        "print('Status:', summary['status'])\n"
        "print('Nested reference/selected:', summary['reference_nested_oof_auc'], summary['selected_nested_oof_auc'])\n"
        "print('Pilot AUC:', summary['partial_auc'], 'Paired delta:', summary['pooled_delta'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\nprint(summary['note'])\n", 'compound')
    return notebook


def build_seed_blend():
    notebook = build_cat_te_blend()
    notebook['cells'][0] = cell('markdown', '# S6E10: 固定3-seed平均とCatBoostの混合比較\n\n'
        'CPU・Internet=Off。Inputは競技データ、13を含む保存済みS6E10 Output、'
        '19のOOF（Dataset `kukukucode/s6e10-te-oof-v2`でも可）、**32の5-fold完了済みOutput**。'
        '14・16のOutputは不要です。ログだけでは引き継げません。\n\n'
        'seed42+Cat、固定3seed平均+同じCat比率、固定3seed平均+innerで選んだCat比率を比較。'
        '比率は既存の0/25/50/75/100%を使用。追加学習・GPU・sealed評価・提出CSV生成はありません。'
        '31の固定提出構成とは別の探索比較です。欠落・不一致では停止します。\n', 'intro')
    notebook['cells'][1] = cell('code',
        'from pathlib import Path\nimport sys\nimport importlib.util\n'
        "assert all(importlib.util.find_spec(x) for x in ['numpy','pandas','sklearn']), 'numpy/pandas/sklearn required'\n"
        'DATA_OVERRIDE = None\nREFERENCE_RUN = None\nCAT_TE_RUN = None\nSEED_RUN = None\n'
        "OUTPUT = Path('/kaggle/working/s6e10_cpu_seed_average_blend_v1')\n", 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    # Embed the producer files for hash verification; do not import their training code.
    source += '\n'.join(line for line in ''.join(build_seed_average()['cells'][2]['source']).splitlines()
                        if line.startswith('(PACKAGE / ')) + '\n'
    for name in ('profile_oof', 'frequency_oof', 'capacity_oof', 'seed_oof', 'seed_blend'):
        text = (ROOT / 's6e10' / f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.seed_blend import find_seed_blend_inputs\nimport pandas as pd\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'REFERENCE, CAT_TE, SEEDS = find_seed_blend_inputs(\n'
        '    reference=REFERENCE_RUN, cat_te=CAT_TE_RUN, seeds=SEED_RUN)\n', 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.seed_blend import run_seed_blend\n'
        'summary = run_seed_blend(DATA, REFERENCE, CAT_TE, SEEDS, OUTPUT)\n'
        "display(pd.DataFrame(summary['folds'])[['fold','cat_variant','reference_cat_weight','average_cat_weight','reference_auc','frozen_weight_auc','inner_weight_auc','frozen_delta','inner_delta']])\n"
        "print('OOF reference / fixed-weight / inner-weight:', summary['reference_nested_oof_auc'], summary['frozen_weight_nested_oof_auc'], summary['inner_weight_nested_oof_auc'])\n"
        "print('Delta fixed-weight / inner-weight:', summary['frozen_delta'], summary['inner_delta'])\n"
        "print('Fold counts:', summary['fold_counts'])\n"
        "print('CPU seconds:', summary['seconds'], 'Report:', OUTPUT / 'summary.json')\n"
        "print(summary['note'])\n", 'blend')
    return notebook


def build_original_model_blend():
    notebook = build_seed_blend()
    notebook['cells'][0] = cell('markdown', '# S6E10: 元データモデル特徴量の混合効果\n\n'
        'CPU・Internet=Off。競技データと**13・19・32・37の5-fold完了済みOutput**を追加してRun All。'
        '13は保存済みS6E10、19はDataset `kukukucode/s6e10-te-oof-v2`でも可。'
        '元データDatasetと34のOutputは不要です。\n\n'
        '32のseed42 LGB＋19のCatBoostを基準に、LGBだけ37のinner選択済み予測へ置き換えます。'
        'Cat比率は元のinner予測から再現し、両方で固定。基準予測の不一致・Output不足では停止。'
        '追加学習・新しい比率探索・sealed評価・提出CSV生成はありません。31の提出構成への効果は未検証です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace(
        "OUTPUT = Path('/kaggle/working/s6e10_cpu_seed_average_blend_v1')",
        "ORIGINAL_MODEL_RUN = None\nOUTPUT = Path('/kaggle/working/s6e10_cpu_original_model_blend_v1')")
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('original_audit', 'original_distance', 'original_model', 'original_model_comparison',
                 'original_model_oof', 'original_model_blend'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\nimport pandas as pd\n'
        'from s6e10.original_model_blend import find_original_model_blend_inputs\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'REFERENCE, CAT_TE, SEEDS, ORIGINAL_MODEL = find_original_model_blend_inputs(\n'
        '    reference=REFERENCE_RUN, cat_te=CAT_TE_RUN, seeds=SEED_RUN, original_model=ORIGINAL_MODEL_RUN)\n', 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.original_model_blend import run_original_model_blend\n'
        'summary = run_original_model_blend(DATA, REFERENCE, CAT_TE, SEEDS, ORIGINAL_MODEL, OUTPUT)\n'
        "display(pd.DataFrame(summary['folds'])[['fold','lgb_variant','cat_variant','cat_weight','reference_auc','replacement_auc','delta']])\n"
        "print('OOF reference / replacement:', summary['reference_nested_oof_auc'], summary['replacement_nested_oof_auc'])\n"
        "print('Delta:', summary['pooled_delta'], 'Fold counts:', summary['fold_counts'])\n"
        "print('CPU seconds:', summary['seconds'], 'Report:', OUTPUT / 'summary.json')\n"
        "print(summary['note'])\n", 'blend')
    return notebook


def build_original_model_finalize():
    from s6e10.original_audit import ORIGINAL_SHA256
    hashes = json.loads((ROOT / 'reports' / 'audits' / 'lgb_raw_seed42_manifest.json').read_text(encoding='utf-8'))['input_sha256']
    notebook = build_original_model()
    notebook['cells'][0] = cell('markdown', '# S6E10: 元データモデル特徴量を含む提出CSV\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off。Inputは競技データと '
        '`arseniyshutko/binary-aviation-satisfaction-129k`。過去のOOF Outputは不要です。'
        '**Save Version → Save & Run All**で実行・保存します。\n\n'
        'LGB63葉の距離TE/乗客構成/頻度を基準に、元データモデルの予測1列を追加する候補を比較。'
        'CatBoostはraw/距離TEを比較し、innerで採用・回数・比率を固定して5-fold学習。'
        '元データの完全一致・1列違い行を除外し、固定500回で学習します。'
        'sealedは再評価しません。検証済みキャッシュは再利用、提出CSVは1個です。\n', 'intro')
    notebook['cells'][1] = cell('code',
        'from pathlib import Path\nimport sys\nimport importlib.util\n'
        "assert all(importlib.util.find_spec(x) for x in ['numpy','pandas','sklearn','lightgbm','catboost','xgboost']), 'Required libraries missing'\n"
        'DATA_OVERRIDE = None\nORIGINAL_OVERRIDE = None\n'
        f'EXPECTED_ORIGINAL_SHA256 = {ORIGINAL_SHA256!r}\n'
        f'EXPECTED_INPUT_SHA256 = {hashes!r}\n'
        'THREADS = 4\nMAX_ROUNDS = 5000\nEARLY_STOPPING = 100\n'
        "RUN = Path('/kaggle/working/s6e10_cpu_original_model_finalize_v1')\n", 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('diversity', 'catboost_comparison', 'original_model_finalize'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += "for name in list(sys.modules):\n    if name == 's6e10' or name.startswith('s6e10.'):\n        del sys.modules[name]\nimport importlib\nimportlib.invalidate_caches()\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.original_audit import find_original_data\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'ORIGINAL = find_original_data(override=ORIGINAL_OVERRIDE, expected_sha256=EXPECTED_ORIGINAL_SHA256)\n'
        "print('Competition:', DATA, 'Original:', ORIGINAL)\n", 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.original_model_finalize import run_original_model_finalize\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        "summary = run_original_model_finalize(DATA, ORIGINAL, RUN, Path('/kaggle/working/submission.csv'), config,\n"
        '    expected_hashes=EXPECTED_INPUT_SHA256, expected_original=EXPECTED_ORIGINAL_SHA256)\n'
        "print('Status:', summary['status'])\n"
        "print('Locked variants:', summary['variants'])\n"
        "print('Locked family weights:', summary['family_weights'])\n"
        "print('Locked rounds:', summary['rounds'])\n"
        "print('Submission rows:', summary['submission_rows'])\n"
        "print('Submission SHA256:', summary['submission_sha256'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'finalize')
    return notebook


def build_seed_finalize():
    hashes = json.loads((ROOT / 'reports' / 'audits' / 'lgb_raw_seed42_manifest.json').read_text(encoding='utf-8'))['input_sha256']
    notebook = build_seed_average()
    notebook['cells'][0] = cell('markdown', '# S6E10: 固定3-seed平均の提出CSV\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off。Inputは競技データのみ。'
        '**Save Version → Save & Run All**で実行・保存します。過去のOOF Outputは不要です。\n\n'
        '63葉・距離TE/乗客構成/頻度のLGBをseed42/2026/3407で必ず等しく平均。'
        '共有innerで各seedの回数、CatBoostのraw/距離TE、粗い混合比率を固定して5-fold学習します。'
        '最終学習は検証スコア・early stoppingなし。sealedは再評価しません。'
        'モデルごとに保存し、一致するキャッシュから再開できます。提出CSVは1個です。'
        '34の探索OOFはこの提出全体の改善を保証しません。\n', 'intro')
    notebook['cells'][1] = cell('code',
        'from pathlib import Path\nimport sys\nimport importlib.util\n'
        "assert all(importlib.util.find_spec(x) for x in ['numpy','pandas','sklearn','lightgbm','catboost','xgboost']), 'Required libraries missing'\n"
        'DATA_OVERRIDE = None\n'
        f'EXPECTED_INPUT_SHA256 = {hashes!r}\n'
        'THREADS = 4\nMAX_ROUNDS = 5000\nEARLY_STOPPING = 100\n'
        "RUN = Path('/kaggle/working/s6e10_cpu_seed_average_finalize_v1')\n", 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('diversity', 'catboost_comparison', 'seed_finalize'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += "for name in list(sys.modules):\n    if name == 's6e10' or name.startswith('s6e10.'):\n        del sys.modules[name]\nimport importlib\nimportlib.invalidate_caches()\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        "print('Competition:', DATA)\n", 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.seed_finalize import run_seed_finalize\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        "summary = run_seed_finalize(DATA, RUN, Path('/kaggle/working/submission.csv'), config,\n"
        '    expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "print('Status:', summary['status'])\n"
        "print('Equal seeds / weights:', summary['seeds'], summary['seed_weights'])\n"
        "print('Locked variants:', summary['variants'])\n"
        "print('Locked family weights:', summary['family_weights'])\n"
        "print('Locked rounds:', summary['rounds'])\n"
        "print('Submission rows:', summary['submission_rows'])\n"
        "print('Submission SHA256:', summary['submission_sha256'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'finalize')
    return notebook


def build_cat_rating_comparison():
    notebook = build_seed_average()
    notebook['cells'][0] = cell('markdown', '# S6E10: CatBoost ratingカテゴリ化の比較\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off。Inputは競技データのみ。'
        '**Save Version → Save & Run All**で完全なOutputを保存します。'
        '既定の`FOLDS=[0]`は収束・時間確認用。候補はpilotスコアで落とさず、'
        '確認後に`FOLDS=None`で5-foldへ進めます。RUNとその他の設定が同一なら保存済みモデルを再利用します。\n\n'
        '対照はrating数値＋距離TE、候補は13 ratingをfit語彙のカテゴリへ置換＋同じ距離TE。'
        '数値コピーと39交差は加えません。LGB63葉・距離TE/乗客構成/頻度の固定3seed等重み平均を共有。'
        '各foldのinnerで全5モデルの回数、各Cat viewの粗い混合比率と表現を固定してからouterを学習。'
        'innerの混合AUC差が0.00005以下なら数値viewを残します。\n\n'
        'Cat単体の差、Cat比率0.25固定時の差、inner選択手順の差とモデル別時間を保存。'
        '過去のOOFは不要。sealed評価・提出CSV・公開TFMの利用はありません。'
        '繰り返し見たdevelopmentの探索比較であり、40の全データlockや最終testのfold平均を評価するものではありません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace(
        's6e10_cpu_lgb_seed_average_v1', 's6e10_cpu_cat_rating_category_v1').replace('FOLDS = None', 'FOLDS = [0]')
    settings = settings.replace("required = ['numpy', 'pandas', 'lightgbm', 'sklearn']",
                                "required = ['numpy', 'pandas', 'lightgbm', 'sklearn', 'catboost', 'xgboost']")
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('diversity', 'catboost_comparison', 'cat_rating_features', 'cat_rating_comparison'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += "for name in list(sys.modules):\n    if name == 's6e10' or name.startswith('s6e10.'): del sys.modules[name]\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('distance seed average comparison', 'CatBoost rating comparison')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.cat_rating_comparison import run_cat_rating_comparison\n'
        'import pandas as pd\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_cat_rating_comparison(DATA, RUN, config, folds=FOLDS, expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "display(pd.DataFrame(summary['folds']))\n"
        "print('Status:', summary['status'])\n"
        "print('Pooled AUC:', summary['pooled_auc'])\n"
        "print('Pilot AUC (runtime/convergence only):', summary['partial_auc'])\n"
        "print('Cat / fixed0.25 blend / selected blend delta:', summary['cat_delta'], summary['fixed_blend_delta'], summary['selected_blend_delta'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'rating-comparison')
    return notebook


def build_cat_cross_comparison(full_folds=False):
    notebook = build_seed_average()
    notebook['cells'][0] = cell('markdown', '# S6E10: CatBoost 39 rating交差特徴の比較\n\n'
        '新しいNotebookに取り込み、CPU・Internet=Off。Inputは競技データのみ。'
        '**Save Version → Save & Run All**でOutputを保存します。'
        '既定の`FOLDS=[0]`で収束・時間を確認し、他の設定を変えず`FOLDS=None`で5-foldへ進めます。'
        'pilotのスコアでは候補を落としません。保存済みモデルの再利用には同じRUNの実ファイルが必要です。\n\n'
        '対照は数値rating＋距離TE。候補には13 rating×{Class, Type of Travel, Customer Type}の'
        '39カテゴリ交差だけを追加し、数値ratingは保持します。語彙は各fit内で作り、欠損・未知組は-1。'
        'LGB63葉・距離TE/乗客構成/頻度の3seed等重み平均を共有します。各foldの共通innerで'
        '全5モデルの回数、各Cat viewの粗い混合比率と交差の採用を固定してからouterを学習。'
        'inner混合AUCの差が0.00005以下なら交差なしを残します。\n\n'
        'Cat単体、Cat比率0.25固定混合、inner選択手順の差とモデル別時間を保存。'
        'sealed評価・提出CSVはありません。繰り返し見たdevelopmentの探索比較です。'
        '41のOOFは読み込みません。40の全データlock・最終test平均を評価するものではありません。\n\n'
        '[公開の39交差比較](https://www.kaggle.com/competitions/playground-series-s6e10/discussion/745892)は'
        'カテゴリrating＋4数値カテゴリコピーの対照、GPU、L2=3です。本比較は数値ratingのCPU対照、'
        '距離TE、L2=5を維持し、交差の追加だけを調べます。公開スコアの再現とは異なります。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace(
        's6e10_cpu_lgb_seed_average_v1', 's6e10_cpu_cat_rating_crosses_v1').replace('FOLDS = None', 'FOLDS = [0]')
    settings = settings.replace("required = ['numpy', 'pandas', 'lightgbm', 'sklearn']",
                                "required = ['numpy', 'pandas', 'lightgbm', 'sklearn', 'catboost', 'xgboost']")
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('diversity', 'catboost_comparison', 'cat_cross_features', 'cat_cross_comparison'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += "for name in list(sys.modules):\n    if name == 's6e10' or name.startswith('s6e10.'): del sys.modules[name]\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('distance seed average comparison', 'CatBoost cross comparison')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.cat_cross_comparison import run_cat_cross_comparison\n'
        'import pandas as pd\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_cat_cross_comparison(DATA, RUN, config, folds=FOLDS, expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "display(pd.DataFrame(summary['folds']))\n"
        "print('Status:', summary['status'])\n"
        "print('Pooled AUC:', summary['pooled_auc'])\n"
        "print('Pilot AUC (runtime/convergence only):', summary['partial_auc'])\n"
        "print('Cat / fixed0.25 blend / selected blend delta:', summary['cat_delta'], summary['fixed_blend_delta'], summary['selected_blend_delta'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'cross-comparison')
    if full_folds:
        # Stage42 now has a completed Kaggle producer. Keep its saved logs intact.
        notebook['cells'][1]['source'] = [s.replace('FOLDS = [0]', 'FOLDS = None')
                                          for s in notebook['cells'][1]['source']]
    return notebook


def build_stack_comparison(full_folds=False):
    notebook = build_cat_cross_comparison()
    notebook['metadata']['kaggle'].update(accelerator='gpu', isGpuEnabled=True)
    notebook['cells'][0] = cell('markdown', '# S6E10: regularized logit LR stacking\n\n'
        '新しいNotebookに取り込み、**GPU T4・Internet=Off**。Inputは競技データのみ。'
        'CatBoostはGPUのdevice0、LGBとLRはCPU。2台のT4を並列では使いません。'
        '最初に4/43カテゴリ列の合成データでGPU動作を確認し、GPUが使えなければ停止します。'
        '既定の`FOLDS=[0]`は動作・収束・時間確認用。候補をpilotスコアで落とさず、'
        '確認後に同じ設定で`FOLDS=None`へ進みます。**Save Version → Save & Run All**でOutputを保存。'
        '保存実行は新しい環境から始まることがあります。再利用は実ファイルが必要です。'
        '保存済み43 OutputをInputに追加した場合は`RESUME_RUN`をその実フォルダに指定できます。\n\n'
        '共有ベースはLGB63葉・距離TE/乗客構成/頻度の3seed等重み平均とCatの数値rating/39交差view。'
        'その3確率をclipしてlogitへ変換し、meta学習側だけで標準化してL2 LRを学習します。'
        'C候補は0.01/0.1/1/10。同じinner予測で粗いCat比率・viewも選び、'
        'LRが粗い混合より0.00005を超えて改善した場合だけLRを選択します。\n\n'
        'innerのfit内とouterのfit内で、それぞれ3-foldのベースOOFを新規生成。'
        '各meta検証行を除いた学習範囲の中でさらに回数を選び、固定回数で再fitします。'
        '語彙・TE・事前平均・統計・回数学習からmeta検証ラベルを除外。'
        'inner fit全体/outer fit全体のベース回数はinner-meta局所回数の整数中央値。'
        'LRのC・粗い比率・採用をlockしてからouter学習を始めます。'
        '**新規outer foldごとに70ベースfit**（うちCat28、LGB42）が必要です。\n\n'
        'GPU Catはborder128・Borders CTR、CPU設定はborder254・SkipTest。'
        'GPUは浮動小数点計算が非決定的です。CPUへ変更する場合は新しいRUNを使い、混在させません。'
        '42のログや通常OOFをstack学習へ流用しません。42のCPUスコアとの直接差は採用判断に使えません。'
        'sealed評価・提出CSV・公開OOFはありません。繰り返し評価したdevelopmentの探索比較で、'
        '40の最終提出構成への効果は未検証です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_cpu_cat_rating_crosses_v1', 's6e10_gpu_logit_lr_stack_v1')
    settings += "CAT_DEVICE = 'GPU'\nRESUME_RUN = None  # Exact saved stage43 folder, optional\n"
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('logit_stack', 'stack_comparison'):
        text = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({text!r}, encoding='utf-8')\n"
    source += "for name in list(sys.modules):\n    if name == 's6e10' or name.startswith('s6e10.'): del sys.modules[name]\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('CatBoost cross comparison', 'nested logit LR comparison')
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.stack_comparison import run_stack_comparison\n'
        'import pandas as pd\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_stack_comparison(DATA, RUN, config, cat_device=CAT_DEVICE, folds=FOLDS,\n'
        '    expected_hashes=EXPECTED_INPUT_SHA256, resume_run=RESUME_RUN)\n'
        "display(pd.DataFrame(summary['folds']))\n"
        "print('Status:', summary['status'])\n"
        "print('Pooled AUC:', summary['pooled_auc'])\n"
        "print('Pilot AUC (runtime/convergence only):', summary['partial_auc'])\n"
        "print('Stack / selected delta:', summary['stack_delta'], summary['selected_delta'])\n"
        "print('Base seconds / invocation seconds:', summary['sum_base_seconds'], summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'stack-comparison')
    if full_folds:
        notebook['cells'][1]['source'] = [s.replace('FOLDS = [0]', 'FOLDS = None')
                                          for s in notebook['cells'][1]['source']]
    return notebook


def build_capacity127_comparison(full_folds=False):
    notebook = build_stack_comparison()
    notebook['cells'][0] = cell('markdown', '# S6E10: LGB 63/127葉の比較\n\n'
        '新しいNotebookで **GPU T4・Internet=Off**、Inputは競技データのみ。'
        'CatはGPU device0、LGBは既存のCPU設定を維持します。GPU合成smoke後、'
        '`FOLDS=[0]`で動作・収束・時間を確認し、設定を変えず`FOLDS=None`で5-foldへ。'
        'pilotのスコアで候補を落としません。**Save Version → Save & Run All**でOutputを保存。'
        'Draftで実行した場合はQuick SaveでOutputも保存してください。\n\n'
        'LGBの特徴量・正則化・学習率・3seed等重みを固定し、num_leavesだけ63/127で変更。'
        'Catの数値rating/39交差viewは43と同じGPU設定で学習し、両容量で予測を共有します。'
        '各モデルの回数は共通innerで選択。63葉のinnerでCat比率・viewを選び、'
        '127葉にも同じ比率・viewを使います。127葉のinner混合AUC差が0.00005を超えた'
        '場合だけ採用し、その他は63葉。lock後にouterを固定回数でfitします。\n\n'
        'LGB単体・同じCatを25%混ぜた診断・共通比率の混合・inner選択手順を保存。'
        '**新規outer foldあたり16fit（CPU LGB12、GPU Cat4）**。LR/meta OOFはありません。'
        '43と回数選択が異なるので直接のスコア差には意味を持たせません。'
        '43/42 Outputは読み込まず、新しいRUNを使います。保存済み44の再開だけ'
        '`RESUME_RUN`に実フォルダを指定できます。同じRUN内のpilotは検査して再利用。\n\n'
        'GPU不在・回数上限・不整合cacheでは停止し、自動CPU変更や暗黙の再学習はしません。'
        'GPU計算は非決定的です。sealed評価・提出CSVはありません。'
        '繰り返し見たdevelopmentの探索比較で、提出性能への効果は未検証です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_gpu_logit_lr_stack_v1', 's6e10_gpu_lgb_capacity127_v1')
    notebook['cells'][1] = cell('code', settings.replace('stage43', 'stage44'), 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    text = (ROOT/'s6e10'/'capacity127_comparison.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'capacity127_comparison.py').write_text({text!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code', ''.join(notebook['cells'][3]['source']).replace(
        'nested logit LR comparison', 'LGB63/127 shared Cat comparison'), 'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.capacity127_comparison import run_capacity127_comparison\n'
        'import pandas as pd\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_capacity127_comparison(DATA, RUN, config, cat_device=CAT_DEVICE, folds=FOLDS,\n'
        '    expected_hashes=EXPECTED_INPUT_SHA256, resume_run=RESUME_RUN)\n'
        "display(pd.DataFrame(summary['folds']))\n"
        "print('Status:', summary['status'])\n"
        "print('Pooled AUC:', summary['pooled_auc'])\n"
        "print('Pilot AUC (runtime/convergence only):', summary['partial_auc'])\n"
        "print('LGB / fixed25% / shared blend / selected delta:', summary['lgb_delta'], summary['fixed_blend_delta'], summary['blend_delta'], summary['selected_delta'])\n"
        "print('Model seconds / invocation seconds:', summary['sum_model_seconds'], summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'capacity127-comparison')
    if full_folds:
        notebook['cells'][1]['source'] = [s.replace('FOLDS = [0]', 'FOLDS = None')
                                          for s in notebook['cells'][1]['source']]
    return notebook


def build_regularization_comparison():
    notebook = build_capacity127_comparison(full_folds=True)
    notebook['metadata'] = build_seed_average()['metadata']
    notebook['cells'][0] = cell('markdown', '# S6E10: LGB63の正則化比較\n\n'
        'CPU・Internet=Off、競技データのみ。`FOLDS=None`で5fold。時間確認は`FOLDS=[0]`。'
        'Save Version → Save & Run AllでOutputを保存します。\n\n'
        '63葉・学習率0.05・特徴量・42/2026/3407の等重みを固定。controlはchild100/lambda1、'
        'child300は最小葉件数だけ300、lambda5はL2だけ5に変更します。'
        '各モデルの回数と採用はinnerだけで決め、最大改善が0.00005を超える場合だけ候補を採用。'
        'outerは固定回数。各fold18fit、全5fold90fit。pilotで候補は落としません。\n\n'
        'LGB部分の探索比較です。Cat混合・sealed評価・提出CSVはなく、提出性能は未検証。'
        '同じRUNは全foldを監査して再利用、保存済み45の別Input再開は`RESUME_RUN`で指定。'
        '不整合や回数上限では停止します。\n', 'intro')
    settings = ''.join(build_seed_average()['cells'][1]['source']).replace(
        's6e10_cpu_lgb_seed_average_v1','s6e10_cpu_lgb_regularization_v1')
    settings = settings.replace("required = ['numpy', 'pandas', 'lightgbm', 'sklearn']",
                                "required = ['numpy', 'pandas', 'lightgbm', 'sklearn', 'catboost', 'xgboost']")
    notebook['cells'][1] = cell('code',settings+'RESUME_RUN = None\n','settings')
    source = ''.join(notebook['cells'][2]['source'])
    module = (ROOT/'s6e10/regularization_comparison.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'regularization_comparison.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code',source,'source')
    notebook['cells'][3] = cell('code',''.join(build_seed_average()['cells'][3]['source']).replace(
        'seed average comparison','regularization comparison'),'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.regularization_comparison import run_regularization_comparison\n'
        'import pandas as pd\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_regularization_comparison(DATA, RUN, config, folds=FOLDS,\n'
        '    expected_hashes=EXPECTED_INPUT_SHA256, resume_run=RESUME_RUN)\n'
        "display(pd.DataFrame(summary['folds']))\n"
        "print('Status:', summary['status'])\n"
        "print('Pooled AUC:', summary['pooled_auc'])\n"
        "print('Pilot AUC (runtime/convergence only):', summary['partial_auc'])\n"
        "print('Variant / selected delta:', summary['variant_deltas'], summary['selected_delta'])\n"
        "print('CPU seconds:', summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n", 'regularization-comparison')
    return notebook


def build_regularization_blend():
    notebook = build_regularization_comparison()
    notebook['cells'][0] = cell('markdown', '# S6E10: 正則化と共通Cat予測の混合比較\n\n'
        'CPU・Internet=Off。Inputは競技データ、完全な45 Output、完全な44 Output。'
        '学習は行いません。別の実行環境で作成された予測を、分割・hash・回数・選択lock・'
        '全OOF集計まで検査してから算術的に混ぜます。学習キャッシュは取り込みません。\n\n'
        '45のLGB63基準でinnerのCat view/比率を選び、正則化3候補に同じCatを共有。'
        'inner混合差が0.00005を超える最良候補だけ採用し、その他は基準です。'
        'outerから比率や設定は選びません。sealed評価・提出CSVはなく、最終提出構成は別のglobal innerで固定します。'
        '既に何度も見たdevelopmentの探索比較です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_cpu_lgb_regularization_v1','s6e10_regularization_shared_cat_v1')
    settings += 'REGULARIZATION_RUN = None\nCAPACITY_RUN = None\n'
    notebook['cells'][1] = cell('code',settings,'settings')
    source = ''.join(notebook['cells'][2]['source'])
    module = (ROOT/'s6e10/regularization_blend.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'regularization_blend.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code',source,'source')
    preflight = ''.join(notebook['cells'][3]['source'])
    preflight += 'import json\n'
    preflight += 'def find_run(experiment, override):\n'
    preflight += '    if override is not None: return Path(override)\n'
    preflight += "    candidates = [p.parent for p in Path('/kaggle/input').rglob('manifest.json') if json.loads(p.read_text()) .get('experiment') == experiment]\n"
    preflight += "    if len(candidates) != 1: raise FileNotFoundError(f'Add complete saved {experiment} Output or set its RUN override; found {len(candidates)}')\n"
    preflight += '    return candidates[0]\n'
    preflight += "REGULARIZATION_RUN = find_run('cpu_lgb63_regularization_nested_v1', REGULARIZATION_RUN)\n"
    preflight += "CAPACITY_RUN = find_run('lgb63_127_shared_cat_nested_v1', CAPACITY_RUN)\n"
    notebook['cells'][3] = cell('code',preflight,'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.regularization_blend import run_regularization_blend\n'
        'import pandas as pd\n'
        'summary = run_regularization_blend(DATA, REGULARIZATION_RUN, CAPACITY_RUN, RUN, EXPECTED_INPUT_SHA256)\n'
        "display(pd.DataFrame(summary['folds']))\n"
        "print('Pooled AUC:',summary['pooled_auc'])\n"
        "print('Variant / selected delta:',summary['variant_deltas'],summary['selected_delta'])\n"
        "print('Arithmetic seconds:',summary['current_invocation_seconds'])\n"
        "print(summary['note'])\n",'regularization-blend')
    return notebook


def build_learning_rate_comparison():
    notebook = build_regularization_comparison()
    notebook['cells'][0] = cell('markdown', '# S6E10: LGB63の学習率比較\n\n'
        'CPU・Internet=Off、競技データのみ。control=0.05とlr025=0.025を比較。'
        '63葉・child100・lambda1・特徴量・3seed等重み・patience100を固定します。'
        '各モデルの回数はinnerで決め、inner平均の差が0.00005を超える場合だけ候補を採用。'
        'outerは固定回数。全5foldで60fit、完全一致を監査した45のcontrolを使う場合は新規30fit。\n\n'
        '既定FOLDS=None。時間確認はFOLDS=[0]で、候補の足切りはしません。'
        'REFERENCE_RUNは完全な45の保存Outputのみ。同じsource/config/runtime/分割を要求し、'
        '予測だけを照合して再利用します。学習モデルや別環境のcacheは取り込みません。'
        'RESUME_RUNは同一48の再開専用。不整合や回数上限では停止。'
        'Cat混合・sealed評価・提出CSVはなく、提出への効果は未検証です。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_cpu_lgb_regularization_v1','s6e10_cpu_lgb_learning_rate_v1')
    notebook['cells'][1] = cell('code', settings+'REFERENCE_RUN = None\n', 'settings')
    source = ''.join(build_regularization_blend()['cells'][2]['source'])
    module = (ROOT/'s6e10/learning_rate_comparison.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'learning_rate_comparison.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code', ''.join(notebook['cells'][3]['source']).replace('regularization comparison','learning-rate comparison'), 'preflight')
    training = ''.join(notebook['cells'][4]['source']).replace('regularization_comparison','learning_rate_comparison')
    training = training.replace('resume_run=RESUME_RUN)', 'resume_run=RESUME_RUN, reference_run=REFERENCE_RUN)')
    notebook['cells'][4] = cell('code', training, 'learning-rate-comparison')
    return notebook


def build_learning_rate_blend():
    notebook = build_regularization_blend()
    notebook['cells'][0] = cell('markdown', '# S6E10: 学習率と共通Catの混合比較\n\n'
        'CPU・Internet=Off。競技データ、完全な48 Output、完全な44 OutputをInputに追加。'
        '48が45の基準予測を再利用した場合は完全な45 Outputも必要です。'
        '全producerのsource・hash・分割・回数・lock・OOFと基準参照を監査してから混合します。\n\n'
        '基準0.05のinnerでCat view/比率を決め、0.05/0.025の両方に共有。'
        'inner混合差が0.00005を超える場合だけ0.025を採用します。学習・sealed評価・提出CSVはありません。'
        'outerやPublicから再調整しません。最終提出は別のglobal innerで構成を固定します。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_regularization_shared_cat_v1','s6e10_learning_rate_shared_cat_v1')
    settings = settings.replace('REGULARIZATION_RUN', 'LEARNING_RATE_RUN') + 'REFERENCE_RUN = None\n'
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(build_learning_rate_comparison()['cells'][2]['source'])
    module = (ROOT/'s6e10/learning_rate_blend.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'learning_rate_blend.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('REGULARIZATION_RUN', 'LEARNING_RATE_RUN')
    preflight = preflight.replace('cpu_lgb63_regularization_nested_v1','cpu_lgb63_learning_rate_nested_v1')
    preflight += "if json.loads((LEARNING_RATE_RUN / 'manifest.json').read_text()).get('control_reference') is not None:\n"
    preflight += "    REFERENCE_RUN = find_run('cpu_lgb63_regularization_nested_v1', REFERENCE_RUN)\n"
    notebook['cells'][3] = cell('code', preflight, 'preflight')
    training = ''.join(notebook['cells'][4]['source']).replace('regularization_blend', 'learning_rate_blend').replace('REGULARIZATION_RUN', 'LEARNING_RATE_RUN')
    training = training.replace('RUN, EXPECTED_INPUT_SHA256)', 'RUN, EXPECTED_INPUT_SHA256, reference_run=REFERENCE_RUN)')
    notebook['cells'][4] = cell('code', training, 'learning-rate-blend')
    return notebook



def build_profile_expansion_comparison():
    notebook = build_learning_rate_comparison()
    notebook['cells'][0] = cell('markdown', '# S6E10: Fit-local distance profile expansion\n\n'
        'CPU / Internet Off. Competition Input only; optional complete stage45 Output. '
        'Control: distance TE/profile/frequency. Challenger: 45 additional columns: '
        'mean/population std/row residual for all13 ratings and both delays by Flight Distance. '
        'Every statistic uses current fit predictors only; no held row aggregation. '
        'Unknown groups use fit-wide observed mean/std; missing values remain missing.\n\n'
        'All parameters equal: learning rate0.05,63 leaves,child100,lambda1; three fixed seeds. '
        'Independent inner rounds, challenger average gain>0.00005 else control. '
        'Outer fixed fits; no sealed scoring/test prediction/CSV. FOLDS=None for full5fold. '
        'Pilot [0] checks runtime/cap only. 60 fits fresh or30 new fits using fully checked '
        'identical-runtime stage45 controls. RESUME_RUN is same-stage50 only. '
        'Historical development exploratory; Cat contribution/deployment separate.\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_cpu_lgb_learning_rate_v1', 's6e10_cpu_lgb_profile_expansion_v1')
    notebook['cells'][1] = cell('code', settings, 'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('expanded_profiles', 'profile_expansion_comparison'):
        module = (ROOT/'s6e10'/f'{name}.py').read_text(encoding='utf-8')
        source += f"(PACKAGE / '{name}.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code', source, 'source')
    training = ''.join(notebook['cells'][4]['source']).replace('learning_rate_comparison', 'profile_expansion_comparison')
    notebook['cells'][4] = cell('code', training, 'profile-expansion-comparison')
    return notebook



def build_profile_expansion_blend():
    notebook = build_learning_rate_blend()
    notebook['cells'][0] = cell('markdown', '# S6E10: Expanded profiles with shared Cat predictions\n\n'
        'CPU arithmetic / Internet Off. Input: competition, complete stage50 and stage44 Output, '
        'plus complete stage45 if stage50 declares its control reference. Every producer and '
        'control reference is checked before consumer writes. No model fitting.\n\n'
        'Control inner LGB selects Cat view/weight shared by both feature arms. '
        'Expanded profiles adopted only for inner blended gain>0.00005, otherwise control. '
        'No outer/Public retuning, sealed scoring, test predictions or CSV. '
        'Different producer runtimes cross only at arithmetic. Development exploratory; '
        'new global inner lock required before deployment.\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_learning_rate_shared_cat_v1','s6e10_profile_expansion_shared_cat_v1').replace('LEARNING_RATE_RUN','PROFILE_EXPANSION_RUN')
    notebook['cells'][1] = cell('code',settings,'settings')
    source = ''.join(build_profile_expansion_comparison()['cells'][2]['source'])
    module = (ROOT/'s6e10/profile_expansion_blend.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'profile_expansion_blend.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code',source,'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('LEARNING_RATE_RUN','PROFILE_EXPANSION_RUN').replace('cpu_lgb63_learning_rate_nested_v1','cpu_lgb63_profile_expansion_nested_v1')
    notebook['cells'][3] = cell('code',preflight,'preflight')
    training = ''.join(notebook['cells'][4]['source']).replace('learning_rate_blend','profile_expansion_blend').replace('LEARNING_RATE_RUN','PROFILE_EXPANSION_RUN')
    notebook['cells'][4] = cell('code',training,'profile-expansion-blend')
    return notebook


def build_regularization_finalize():
    notebook = build_capacity127_comparison()
    notebook['cells'][0] = cell('markdown', '# S6E10: 正則化とGPU Catの提出用学習\n\n'
        'GPU T4・Internet=Off、Inputは競技データのみ。CPU LGBとGPU Catを使います。'
        '`FOLDS=[0]`で動作・時間を確認後、設定を変えず`FOLDS=None`で全5foldへ。'
        'Save Version → Save & Run AllでOutputを保存してください。\n\n'
        '46で固定した手順をglobal development innerで再実行し、control/child300/lambda5の'
        '選択、Cat numeric/cross viewと比率、各モデルの回数を固定します。'
        '基準LGBのinnerでCatを選び、同じCatを全正則化候補に共有。'
        '最良候補のinner混合差が0.00005を超えた場合だけ採用します。'
        'LGBは42/2026/3407の等重み。outerの設定を平均したり、lambda5を強制しません。\n\n'
        'global innerはsealedを除外。lock後、全競技trainの固定5foldで選択モデルを学習し、'
        'test予測を平均します。各fitのheld foldは早期停止・特徴量集計・評価に使いません。'
        'global innerは11fit、finalは最大20fit。比率0のモデルはfinal学習を省略。'
        '47独自の新しいRUNを使い、45/44の学習cacheを取り込みません。'
        '同じRUNの再開は全cacheを検査し、不整合・回数上限・GPU不在では停止します。\n\n'
        '全5foldが揃った時だけ`/kaggle/working/submission.csv`を作成。pilotは提出できません。'
        'sealed評価やfinal OOF評価は行いません。46は探索的development比較であり、'
        'Publicの改善は未確認です。CSVの作成は自動提出を行いません。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source']).replace('s6e10_gpu_lgb_capacity127_v1','s6e10_gpu_regularization_finalize_v1')
    settings = ''.join(line for line in settings.splitlines(keepends=True) if not line.startswith('RESUME_RUN ='))
    settings += "SUBMISSION = Path('/kaggle/working/submission.csv')\n"
    notebook['cells'][1] = cell('code',settings,'settings')
    source = ''.join(build_regularization_blend()['cells'][2]['source'])
    module = (ROOT/'s6e10/regularization_finalize.py').read_text(encoding='utf-8')
    source += f"(PACKAGE / 'regularization_finalize.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2] = cell('code',source,'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('LGB63/127 shared Cat comparison','regularization final fitting')
    notebook['cells'][3] = cell('code',preflight,'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.models import BaselineConfig\n'
        'from s6e10.regularization_finalize import run_regularization_finalize\n'
        'import pandas as pd\n'
        'config = BaselineConfig(threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'summary = run_regularization_finalize(DATA, RUN, SUBMISSION, config, cat_device=CAT_DEVICE,\n'
        '    folds=FOLDS, expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "display(pd.DataFrame(summary['folds']))\n"
        "print('Status:',summary['status'])\n"
        "print('Locked variant / Cat view / weight:',summary['selected_variant'],summary['cat_view'],summary['cat_weight'])\n"
        "print('Locked rounds:',summary['rounds'])\n"
        "print('Submission rows / SHA256:',summary['submission_rows'],summary['submission_sha256'])\n"
        "print(summary['note'])\n",'regularization-finalize')
    return notebook


def build_tabm_pilot():
    notebook = build_seed_average()
    notebook['metadata'] = build_capacity127_comparison()['metadata']
    notebook['cells'][0] = cell('markdown', '# S6E10: GPU TabM resource pilot\n\n'
        '新しいNotebookでGPU T4 / Internet Off、Inputは競技データのみ。'
        'TabM0.0.3と数値埋め込み0.0.12のApache2.0ソースとライセンスを同梱。'
        'PyTorch2.3..<3が必要です。GPU不在は停止し、CPUへ切り替えません。\n\n'
        'sealedを除いたdevelopmentのouter0内側学習区間だけを使用。'
        'TE事前平均・cross-fitting・プロフィール・頻度・中央値・欠損フラグ・'
        '定数列除外・正規化・カテゴリ辞書・PLE区切りは全てfit内です。'
        'TabM32heads/width512/2blocks、PLE16/max48bins、AdamW0.002/weight decay0.0003。'
        'AMP fp16、batch2048で固定3epoch。inner validation先頭最大8192行で推論を確認。\n\n'
        '学習loss・epoch時間・推論時間・GPU peak allocated/reservedを保存します。'
        '候補採否、AUC、outer/sealed評価、test予測、提出CSVはありません。'
        'この学習済みpilotを後の比較に流用せず、別のnested比較で性能を測ります。'
        '完全Outputは再学習せず監査、途中・不整合は停止。'
        'Save Version → Save & Run AllでOutputを保存してください。\n', 'intro')
    settings = ''.join(notebook['cells'][1]['source'])
    settings = settings.replace('s6e10_cpu_lgb_seed_average_v1','s6e10_gpu_tabm_resource_pilot_v1')
    settings = ''.join(line for line in settings.splitlines(keepends=True)
                       if not line.startswith(('FOLDS =','MAX_ROUNDS =','EARLY_STOPPING =')))
    settings += "DEVICE = 'cuda:0'\nTEST_ONLY_CPU = False\nEPOCHS = 3\nBATCH_SIZE = 2048\nN_SPLITS = 5\n"
    notebook['cells'][1] = cell('code',settings,'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('tabm_features.py','tabm_pilot.py'):
        module = (ROOT/'s6e10'/name).read_text(encoding='utf-8')
        source += f"(PACKAGE / {name!r}).write_text({module!r}, encoding='utf-8')\n"
    source += "VENDOR = PACKAGE / '_tabm_vendor'\nVENDOR.mkdir(exist_ok=True)\n"
    for name in ('__init__.py','tabm.py','rtdl_num_embeddings.py','PROVENANCE.json','LICENSE.tabm','LICENSE.rtdl'):
        module = (ROOT/'s6e10/_tabm_vendor'/name).read_text(encoding='utf-8')
        source += f"(VENDOR / {name!r}).write_text({module!r}, encoding='utf-8', newline='\\n')\n"
    notebook['cells'][2] = cell('code',source,'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace('seed average comparison','TabM resource pilot')
    preflight += ('from s6e10.tabm_pilot import TabMPilotConfig, torch_preflight\n'
                  'config = TabMPilotConfig(device=DEVICE, test_only_cpu=TEST_ONLY_CPU, epochs=EPOCHS,\n'
                  '    batch_size=BATCH_SIZE, n_splits=N_SPLITS, threads=THREADS)\n'
                  "print('GPU/runtime:', torch_preflight(config)[3:])\n")
    notebook['cells'][3] = cell('code',preflight,'preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.tabm_pilot import run_tabm_pilot\n'
        'import pandas as pd\n'
        'summary = run_tabm_pilot(DATA, RUN, config, expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "display(pd.DataFrame(summary['epochs']))\n"
        "print('Status:',summary['status'])\n"
        "print('Fit / inference rows:',summary['fit_rows'],summary['inference_rows'])\n"
        "print('GPU allocated / reserved bytes:',summary['peak_allocated_bytes'],summary['peak_reserved_bytes'])\n"
        "print('Processing / inference seconds:',summary['resource_processing_seconds'],summary['inference_seconds'])\n"
        "print(summary['note'])\n",'tabm-pilot')
    return notebook


def build_tabm_comparison():
    notebook=build_tabm_pilot()
    notebook['cells'][0]=cell('markdown','# S6E10: GPU TabM nested performance comparison\n\n'
        'GPU T4 / Internet Off、競技データのみ。全5foldを実行します。52と同じ32heads/512/2blocks/PLE16、'
        'AdamW0.002/0.0003、batch2048、AMP fp16。pilot重みは流用しません。'
        '各fit内でTE・プロフィール・頻度・正規化・辞書・PLEを作り直します。\n\n'
        'inner AUCで最大80epoch、patience10、最初の厳密な最良epochを選びます。'
        '収束しない上限到達では停止。epoch lockを保存後、outerを固定epochで新規学習。'
        'outerラベル・sealed・testは学習や選択に使いません。全32head sigmoid確率を等重み平均。\n\n'
        '完全なfitのキャッシュは全fold監査後に再利用。途中fitは停止し、optimizer再開や自動再学習はありません。'
        'Save Version → Save & Run AllでOutputを保存。性能採否とLGB/Cat混合は事前固定した54で検証します。\n','intro')
    settings=''.join(notebook['cells'][1]['source']).replace('s6e10_gpu_tabm_resource_pilot_v1','s6e10_gpu_tabm_nested_comparison_v1')
    settings=settings.replace('EPOCHS = 3\n','MAX_EPOCHS = 80\nPATIENCE = 10\n')
    notebook['cells'][1]=cell('code',settings,'settings')
    source=''.join(notebook['cells'][2]['source'])
    module=(ROOT/'s6e10/tabm_comparison.py').read_text(encoding='utf-8')
    source+=f"(PACKAGE / 'tabm_comparison.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2]=cell('code',source,'source')
    preflight=''.join(build_seed_average()['cells'][3]['source'])
    preflight+=('from s6e10.tabm_comparison import TabMConfig\nfrom s6e10.tabm_pilot import torch_preflight\n'
        'config = TabMConfig(device=DEVICE, test_only_cpu=TEST_ONLY_CPU, max_epochs=MAX_EPOCHS, patience=PATIENCE,\n'
        '    batch_size=BATCH_SIZE, n_splits=N_SPLITS, threads=THREADS)\n'
        "print('GPU/runtime:', torch_preflight(config)[3:])\n")
    notebook['cells'][3]=cell('code',preflight,'preflight')
    notebook['cells'][4]=cell('code','from s6e10.tabm_comparison import run_tabm_comparison\nimport pandas as pd\n'
        'summary = run_tabm_comparison(DATA, RUN, config, expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "display(pd.DataFrame(summary['folds']))\nprint('Pooled AUC:', summary['pooled_auc'])\n"
        "print('Training seconds:', summary['training_seconds'])\nprint(summary['note'])\n",'tabm-comparison')
    return notebook


def build_tabm_blend():
    notebook=build_regularization_blend()
    notebook['cells'][0]=cell('markdown','# S6E10: TabMと共通LGB/Catの混合比較\n\n'
        'CPU / Internet Off。完全な53・45・44保存Outputと競技データが必要です。PyTorchは保存重みのCPU監査のみ。'
        '全producerのsource・hash・分割・前処理・epoch/round lock・予測・集計を確認し、学習せず算術比較します。'
        '異なるruntimeの予測を明示して扱います。\n\n'
        '45のLGB63 controlでinner Cat view/比率を選ぶ46と同じ基準を共有。'
        'TabM比率0/0.1/0.25/0.5/1はinner AUCのみ、改善が0.00005超の場合に採用。'
        '同点は0と先の候補を優先。単体・固定25%診断・inner選択の全OOFを報告します。'
        'outerから比率を調整しません。sealed・test予測・提出CSVはありません。\n','intro')
    settings=''.join(notebook['cells'][1]['source']).replace('s6e10_regularization_shared_cat_v1','s6e10_tabm_shared_core_v1')
    notebook['cells'][1]=cell('code',settings+'TABM_RUN = None\n','settings')
    source=''.join(notebook['cells'][2]['source'])
    # Include the exact pilot package/vendor literals once, without executing its settings or fit.
    pilot=''.join(build_tabm_comparison()['cells'][2]['source'])
    source+=pilot[pilot.index("(PACKAGE / 'tabm_features.py')"):]
    module=(ROOT/'s6e10/tabm_blend.py').read_text(encoding='utf-8')
    source+=f"(PACKAGE / 'tabm_blend.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2]=cell('code',source,'source')
    preflight=''.join(notebook['cells'][3]['source'])
    preflight+="TABM_RUN = find_run('gpu_tabm_nested_comparison_v1', TABM_RUN)\n"
    notebook['cells'][3]=cell('code',preflight,'preflight')
    notebook['cells'][4]=cell('code','from s6e10.tabm_blend import run_tabm_blend\nimport pandas as pd\n'
        'summary = run_tabm_blend(DATA, TABM_RUN, REGULARIZATION_RUN, CAPACITY_RUN, RUN, EXPECTED_INPUT_SHA256)\n'
        "display(pd.DataFrame(summary['folds']))\nprint('Pooled AUC:',summary['pooled_auc'])\n"
        "print('Standalone / fixed25 / selected delta:',summary['standalone_delta'],summary['fixed_delta'],summary['selected_delta'])\n"
        "print(summary['note'])\n",'tabm-blend')
    return notebook


def build_tabm_deployment(mode='development'):
    if mode not in ('development','final_test'):
        raise ValueError('Unknown deployment mode')
    notebook=build_tabm_comparison()
    final=mode=='final_test'
    notebook['cells'][0]=cell('markdown',
        '# S6E10: GPU TabM '+('ensemble finalize' if final else 'fold-average development PoC')+'\n\n'
        'GPU T4 / Internet Off、Inputは競技データのみ。53と同じTabM32/512/2+PLE16、'
        'AMP fp16/batch2048。CPU LGB63の3seed等重みとGPU Cat numeric/crossを併用します。\n\n'
        'calibrationの単一innerだけで全round/epoch、Cat view/比率とTabM比率を固定。'
        '55と56は同じcontrollerを使います。既存53/54のモデルや予測キャッシュを流用しません。'
        'NNはmax80/patience10、最初の厳密な最良epoch。未収束なら停止。\n\n'
        + ('development内だけで選択後、sealedを含む全trainの5foldで固定学習。'
           'held/sealedの採点は行わず、全5memberのtest確率平均でsubmission.csvを作成。'
           '途中結果ではCSVを作りません。\n\n' if final else
           '事前固定のdevelopment outer fold0を、選択・全member学習から完全に除外。'
           '残りのcalibrationを5foldに分け、各memberで同じ評価行を予測します。'
           '共通LGB/Catとinner選択TabM追加の5平均、個別memberを診断。'
           '既に観測したdevelopmentなので探索的な診断であり、独立な再確認ではありません。'
           '評価行から比率やepochを調整せず、sealed/test採点やCSVはありません。\n\n')
        + '全保存fitのhash・分割・ラベル・モデル・前処理・lockを不足fitの学習前に監査。'
          '完全fitのみ同一runtimeで再利用。途中fit、途中出版、不整合は停止し、自動再学習しません。'
          'Save Version → Save & Run AllでOutputを保存してください。\n','intro')
    settings=''.join(notebook['cells'][1]['source']).replace('s6e10_gpu_tabm_nested_comparison_v1',
        f's6e10_tabm_fold_average_{mode}_v1')
    settings+=f"MODE = {mode!r}\nMAX_ROUNDS = 5000\nEARLY_STOPPING = 100\nFOLDS = None\n"
    settings+="SUBMISSION = RUN / 'submission.csv'\n" if final else 'SUBMISSION = None\n'
    notebook['cells'][1]=cell('code',settings,'settings')
    source=''.join(build_tabm_blend()['cells'][2]['source'])
    module=(ROOT/'s6e10/tabm_deployment.py').read_text(encoding='utf-8')
    source+=f"(PACKAGE / 'tabm_deployment.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2]=cell('code',source,'source')
    preflight=''.join(build_seed_average()['cells'][3]['source'])
    preflight+=('from s6e10.models import BaselineConfig\nfrom s6e10.tabm_comparison import TabMConfig\n'
        'config = BaselineConfig(n_splits=N_SPLITS, threads=THREADS, max_rounds=MAX_ROUNDS, early_stopping=EARLY_STOPPING)\n'
        'nn_config = TabMConfig(device=DEVICE, test_only_cpu=TEST_ONLY_CPU, max_epochs=MAX_EPOCHS, patience=PATIENCE,\n'
        '    batch_size=BATCH_SIZE, n_splits=N_SPLITS, threads=THREADS)\n')
    notebook['cells'][3]=cell('code',preflight,'preflight')
    notebook['cells'][4]=cell('code',
        'from s6e10.tabm_deployment import run_tabm_deployment\n'
        'summary = run_tabm_deployment(DATA, RUN, MODE, SUBMISSION, config, nn_config,\n'
        '    folds=FOLDS, expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "print('Status:',summary['status'])\nprint('Completed members:',summary['completed_members'])\n"
        "print('Cat / TabM weights:',summary['cat_weight'],summary['tabm_weight'])\n"
        "print('Average AUC:',summary.get('averaged_auc'))\nprint('Selected delta:',summary.get('selected_delta'))\n"
        "print('Submission:',summary['submission_sha256'])\nprint(summary['note'])\n",'tabm-deployment')
    return notebook


def build_tabm_seed_diagnostic():
    notebook=build_tabm_deployment()
    notebook['cells'][0]=cell('markdown',
        '# S6E10: TabM member seed diagnostic\n\n'
        'GPU T4 / Internet Off。Inputに競技データと55のVersion3保存Outputを追加してください。'
        '55の全保存モデル・前処理・分割・lockを監査後、同じruntimeでTabMのみ5本学習します。\n\n'
        'モデルseedだけ9001〜9005に変更。前処理seed42〜46、38 epoch、'
        '55の分割・混合比率は固定。tree予測は監査済み55から算術利用し、再学習しません。'
        '全5member平均で比較し、途中ではAUCを表示しません。\n\n'
        '探索的な診断であり、評価AUCからseed・比率を調整したり採用を決めません。'
        'sealed/test採点・提出CSVはありません。途中fit・不整合・runtime差は停止します。'
        'Save Version → Save & Run Allで保存してください。\n','intro')
    hashes=json.loads((ROOT/'reports/plans/tabm_fold_average_development_plan_v1.json').read_text(encoding='utf-8'))['input_sha256']
    notebook['cells'][1]=cell('code',
        'from pathlib import Path\nimport sys\nimport importlib\nDATA_OVERRIDE = None\nREFERENCE_OVERRIDE = None\n'
        "RUN = Path('/kaggle/working/s6e10_tabm_member_seed_diagnostic_v1')\nFOLDS = None\n"
        f'EXPECTED_INPUT_SHA256 = {hashes!r}\n','settings')
    module=(ROOT/'s6e10/tabm_seed_diagnostic.py').read_text(encoding='utf-8')
    source=''.join(notebook['cells'][2]['source'])
    source+=f"(PACKAGE / 'tabm_seed_diagnostic.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2]=cell('code',source,'source')
    notebook['cells'][3]=cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.tabm_seed_diagnostic import find_reference\n'
        'DATA = find_competition_data(override=DATA_OVERRIDE)\n'
        'REFERENCE = find_reference(REFERENCE_OVERRIDE)\n'
        "print('Exact stage55 reference:',REFERENCE)\n",'preflight')
    notebook['cells'][4]=cell('code',
        'from s6e10.tabm_seed_diagnostic import run_seed_diagnostic\n'
        'summary = run_seed_diagnostic(DATA, REFERENCE, RUN, folds=FOLDS, expected_hashes=EXPECTED_INPUT_SHA256)\n'
        "print('Status:',summary['status'])\nprint('Completed members:',summary['completed_members'])\n"
        "print('Average AUC:',summary.get('averaged_auc'))\nprint('Blend delta:',summary.get('blend_delta'))\n"
        "print('Member seconds:',summary['member_seconds'])\nprint(summary['note'])\n",'seed-diagnostic')
    return notebook


def build_tabm_seed_finalize(gpu=False):
    notebook=build_tabm_deployment()
    notebook['metadata']['kaggle']['isGpuEnabled']=gpu
    notebook['metadata']['kaggle']['accelerator']='gpu' if gpu else 'none'
    title='GPU seed selection and submission' if gpu else 'CPU seed ensemble common LGB core'
    notebook['cells'][0]=cell('markdown',
        '# S6E10: '+title+'\n\n'
        '現行のLGB37.5%・numeric Cat12.5%・TabM50%を固定。developmentの選択用行を、'
        '全calibration memberの学習・前処理・round/epoch調整から除外します。'
        'さらに内側の分割で回数を固定し、seed42と9001〜9005の実際の5モデル平均を比較。'
        '混合AUC差が0.00005を厳密に超えた場合だけ分散seedを選択し、それ以外はseed42。'
        '同じdevelopmentは探索的であり、独立な再確認とは呼びません。\n\n'
        + ('GPU T4×2 / Internet Off。Inputは競技データと58の完全保存Output。'
           'TabMは別プロセスで2GPUに分け、乱数状態を分離。新しい選択lock後に全trainで'
           'GPU Cat/TabMを固定回数学習し、全5member完了時のみsubmission.csvを作成します。'
           'GPU時間制限では不足fit開始前に停止し、途中CSVはありません。\n\n' if gpu else
           'CPU / Internet Off。Inputは競技データのみ。3seedのLGBを内側で調整し、'
           'calibration5memberとtest用の共通5memberを固定回数学習。test用LGBはseed選択に'
           '依存しない共通部分であり、そのモデルやtest予測を選択に使いません。'
           'AUC・CSVは出力せず、59へ完全保存Outputを渡します。\n\n')
        + '旧55/56/57の学習cache・epoch・予測は取り込みません。全保存モデル・分割・'
          '前処理・lockを不足fitの学習前に監査。不整合・途中fitは停止し、自動再学習や'
          'optimizer resumeは行いません。Save Version → Save & Run Allで保存してください。\n','intro')
    hashes=json.loads((ROOT/'reports/plans/tabm_member_seed_diagnostic_plan_v1.json').read_text(encoding='utf-8'))['input_sha256']
    run='s6e10_tabm_seed_selection_finalize_v1' if gpu else 's6e10_tabm_seed_selection_cpu_core_v1'
    settings='from pathlib import Path\nimport sys\nimport importlib\nDATA_OVERRIDE = None\n'
    settings+=f"RUN = Path('/kaggle/working/{run}')\nEXPECTED_INPUT_SHA256 = {hashes!r}\n"
    settings+='CPU_REFERENCE_OVERRIDE = None\nPREVIOUS_RUN_OVERRIDE = None\nGPU_BUDGET_SECONDS = 3600\n' if gpu else 'FOLDS = None\n'
    notebook['cells'][1]=cell('code',settings,'settings')
    module=(ROOT/'s6e10/tabm_seed_finalize.py').read_text(encoding='utf-8')
    source=''.join(notebook['cells'][2]['source'])
    source+=f"(PACKAGE / 'tabm_seed_finalize.py').write_text({module!r}, encoding='utf-8')\n"
    notebook['cells'][2]=cell('code',source,'source')
    preflight='from s6e10.audit import find_competition_data\nDATA = find_competition_data(override=DATA_OVERRIDE)\n'
    if gpu:preflight+='from s6e10.tabm_seed_finalize import find_cpu_reference\nCPU_REFERENCE = find_cpu_reference(CPU_REFERENCE_OVERRIDE)\nprint(CPU_REFERENCE)\n'
    notebook['cells'][3]=cell('code',preflight,'preflight')
    operation=('from s6e10.tabm_seed_finalize import run_gpu_finalize\n'
        'summary = run_gpu_finalize(DATA, CPU_REFERENCE, RUN, expected_hashes=EXPECTED_INPUT_SHA256, gpu_budget_seconds=GPU_BUDGET_SECONDS, previous_run=PREVIOUS_RUN_OVERRIDE)\n') if gpu else (
        'from s6e10.tabm_seed_finalize import run_cpu_core\n'
        'summary = run_cpu_core(DATA, RUN, folds=FOLDS, expected_hashes=EXPECTED_INPUT_SHA256)\n')
    operation+="print('Status:',summary['status'])\nprint(summary)\n"
    notebook['cells'][4]=cell('code',operation,'seed-finalize')
    return notebook


def same_notebook_sources(actual, expected):
    # Kaggle exports also replace cell ids; only ordered source and policy
    # determine whether regeneration is needed.
    # Preserve them while checking every generated cell and execution policy.
    if actual.get('nbformat') != expected['nbformat']:
        return False
    cells, wanted = actual.get('cells',[]), expected['cells']
    if len(cells) != len(wanted) or any(
        a.get('cell_type') != b['cell_type']
        or ''.join(a.get('source',[])) != ''.join(b['source']) for a,b in zip(cells,wanted)):
        return False
    metadata = actual.get('metadata',{})
    for key,field in (('kernelspec','name'),('language_info','name')):
        if metadata.get(key,{}).get(field) != expected['metadata'][key][field]:
            return False
    kaggle,wanted = metadata.get('kaggle',{}),expected['metadata'].get('kaggle',{})
    if any(kaggle.get(k) != v for k,v in wanted.items() if k != 'dataSources'):
        return False
    return all(item in kaggle.get('dataSources',[]) for item in wanted.get('dataSources',[]))


def build_realmlp_pilot():
    from s6e10.realmlp_pilot import DEPENDENCIES
    hashes = json.loads((ROOT/'reports/plans/realmlp_resource_pilot_plan_v1.json').read_text(encoding='utf-8'))['input_sha256']
    pins = [f'{name}=={version}' for name, version in DEPENDENCIES.items()]
    source = "from pathlib import Path\nimport sys, importlib\nPACKAGE=Path('/kaggle/working/s6e10')\nPACKAGE.mkdir(exist_ok=True)\n"
    source += "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n"
    for name in ('audit.py', 'artifacts.py', 'data.py', 'split.py', 'realmlp_pilot.py'):
        module = (ROOT/'s6e10'/name).read_text(encoding='utf-8')
        source += f"(PACKAGE/{name!r}).write_text({module!r},encoding='utf-8',newline='\\n')\n"
    source += "sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    return dict(nbformat=4, nbformat_minor=5, metadata={
        'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
        'language_info': {'name':'python'},
        'kaggle': {'accelerator':'gpu','isGpuEnabled':True,'isInternetEnabled':True,
                   'language':'python','sourceType':'notebook','dataSources':[]}}, cells=[
        cell('markdown', '# S6E10: RealMLP GPU resource pilot\n\n'
             'GPU T4・Internet On・競技データのみ。RealMLP-TD単一モデル、3層256、'
             'batch1024、固定3epoch、900秒上限。sealedを除くdevelopment outer0のinner fitだけで学習。'
             '欠損処理・辞書・内部正規化もfit内。別区間の最大8192行で推論と保存モデル再生を確認。'
             'AUC・候補採否・test予測・提出CSVはありません。CPU代替なし。'
             'Save Version → Save & Run Allで実行し、完全Outputを保存します。\n', 'intro'),
        cell('code', "import sys, subprocess\nfrom pathlib import Path\n"
             "DEPENDENCY_DIR=Path('/kaggle/working/realmlp_dependencies')\n"
             f"PINS={pins!r}\n"
             "subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(DEPENDENCY_DIR),*PINS],check=True)\n"
             "sys.path.insert(0,str(DEPENDENCY_DIR))\n", 'dependencies'),
        cell('code', source, 'source'),
        cell('code', "from s6e10.audit import find_competition_data\n"
             "from s6e10.realmlp_pilot import run_realmlp_pilot, preflight\n"
             "DATA=find_competition_data()\n"
             "EXPECTED_INPUT_SHA256="+repr(hashes)+"\n"
             "RUN=Path('/kaggle/working/s6e10_gpu_realmlp_resource_pilot_v1')\n"
             "print(preflight()[2])\n", 'preflight'),
        cell('code', "summary=run_realmlp_pilot(DATA,RUN,EXPECTED_INPUT_SHA256)\nprint(summary)\n", 'realmlp-pilot')])


def build_realmlp_poc():
    notebook = build_realmlp_pilot()
    plan = json.loads((ROOT/'reports/plans/realmlp_fixed_submission_poc_plan_v1.json').read_text(encoding='utf-8'))
    notebook['cells'][0] = cell('markdown', '# S6E10: RealMLP fixed64 submission PoC\n\n'
        'GPU T4×2・Internet On。Inputは競技データと59の保存Output。'
        'RealMLP単一モデル×5memberをcalibration・全trainで各5個、計10個学習します。'
        '64epoch・seed42・batch1024を事前固定。学習・欠損処理・辞書・内部前処理はfit内。'
        '過去に見た共通Hは全calibration fitから除外し、結果は探索的として扱います。'
        'sealedは最終学習にだけ使用し、採点しません。\n\n'
        '全10モデル完了後、現行59の確率90%＋RealMLPの5モデル平均10%でsubmission.csvを作成。'
        'HやPublicによるepoch・比率・seedの調整はありません。提出前にOutputを監査します。'
        '66のモデルは流用しません。想定30〜60分、全体2時間上限、不足fit開始前に停止。'
        'CUDA不在・不整合・途中cacheは停止します。実行はユーザーがSave & Run Allで行います。\n', 'intro')
    source = ''.join(notebook['cells'][2]['source'])
    module = (ROOT/'s6e10/realmlp_poc.py').read_text(encoding='utf-8')
    source += f"(PACKAGE/'realmlp_poc.py').write_text({module!r},encoding='utf-8',newline='\\n')\n"
    notebook['cells'][2] = cell('code',source,'source')
    preflight = ''.join(notebook['cells'][3]['source']).replace(
        "RUN=Path('/kaggle/working/s6e10_gpu_realmlp_resource_pilot_v1')",
        "from s6e10.realmlp_poc import run_realmlp_poc, find_baseline\nBASELINE=find_baseline()\nRUN=Path('/kaggle/working/s6e10_gpu_realmlp_fixed64_submission_poc_v1')")
    preflight += ("from s6e10.realmlp_poc import source_fingerprint\n"
                  f"if source_fingerprint() != {plan['source_sha256']!r}: raise ValueError('Frozen67 source differs')\n")
    notebook['cells'][3] = cell('code',preflight,'preflight')
    notebook['cells'][4] = cell('code',
        'summary=run_realmlp_poc(DATA,BASELINE,RUN,EXPECTED_INPUT_SHA256)\nprint(summary)\n', 'realmlp-poc')
    return notebook


def build_realmlp_short_recipe():
    from s6e10.realmlp_short_recipe import DEPENDENCIES, MODULES, EXPERIMENT
    plan = json.loads((ROOT/'reports/plans/realmlp_short_recipe_plan_v1.json').read_text(encoding='utf-8'))
    source = "from pathlib import Path\nimport sys, importlib\nPACKAGE=Path('/kaggle/working/s6e10_72')\nPACKAGE.mkdir(exist_ok=True)\n"
    source += "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n"
    for name in MODULES:
        module = (ROOT/'s6e10'/name).read_text(encoding='utf-8')
        source += f"(PACKAGE/{name!r}).write_text({module!r},encoding='utf-8',newline='\\n')\n"
    source += "sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    notebook = build_realmlp_pilot()
    notebook['cells'][0] = cell('markdown', '# S6E10-72: RealMLP short recipe\n\n'
        'GPU T4・Internet On。Inputは競技データと69の保存Output（script359790676）。'
        '69からは59の対照予測だけを使用します。実行はユーザーが行います。\n\n'
        '6epoch・内部8モデル確率平均・batch512・lin_cos_log_15・3層512/256/128・'
        '17数値列のカテゴリ版を固定。公開版と紹介記事は設定が一致しないため、'
        '著者スコアの完全再現ではなく、変更点を明記した独立レシピです。'
        'カテゴリ辞書・欠損処理・内部正規化は各fit内。calibrationではH/testをfitへ渡しません。\n\n'
        'calibration5回＋最終5回、各内部8モデルで合計80ネットワーク。'
        '59と同じ過去のHを全calibration fitから除外し、全最終fit完了後にだけ比較します。'
        'Hは反復使用した探索的評価で、独立5-fold OOFではありません。'
        'Stage67とはHが異なるため、そのH差との直接比較はしません。'
        'sealedは最終学習のみ、採点なし。\n\n'
        '全完了後に59の確率90%＋新RealMLPの5モデル平均10%でsubmission.csvを1つ作成。'
        'H/Publicでepoch・seed・比率を調整せず、提出前にOutputを監査します。'
        '最終2枠は変更しません。CUDAなし・不整合・途中cacheは停止。'
        '1fit30分/呼出6時間上限。GPU時間は未実測です。Save Version → Save & Run All。\n', 'intro')
    pins = [f'{name}=={version}' for name, version in DEPENDENCIES.items()]
    notebook['cells'][1] = cell('code', "import sys, subprocess\nfrom pathlib import Path\n"
        "DEPENDENCY_DIR=Path('/kaggle/working/realmlp72_dependencies')\n"
        f"PINS={pins!r}\n"
        "if any(n=='pytabkit' or n.startswith(('pytabkit.','pytorch_lightning.','torchmetrics.')) for n in sys.modules):\n"
        "    raise RuntimeError('Start a fresh session before installing72 dependencies')\n"
        "subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(DEPENDENCY_DIR),*PINS],check=True)\n"
        "sys.path.insert(0,str(DEPENDENCY_DIR))\n", 'dependencies')
    notebook['cells'][2] = cell('code', source, 'source')
    notebook['cells'][3] = cell('code',
        "from s6e10_72.audit import find_competition_data\n"
        "from s6e10_72.realmlp_short_recipe import run, preflight, find_baseline, source_fingerprint\n"
        f"PLAN={plan!r}\n"
        "if source_fingerprint()!=PLAN['source_sha256']: raise ValueError('Frozen72 source differs')\n"
        "DATA=find_competition_data()\nBASELINE=find_baseline()\n"
        f"RUN=Path('/kaggle/working/{EXPERIMENT}')\n"
        "print('Source, inputs and59 control will be checked before fitting.')\n"
        "print(preflight()[2])\n", 'preflight')
    notebook['cells'][4] = cell('code', 'summary=run(DATA,BASELINE,RUN,PLAN)\nprint(summary)\n', 'realmlp72')
    return notebook


def build_integrated_methods():
    notebook = build_tabm_seed_finalize(True)
    plan = json.loads((ROOT/'reports/plans/integrated_methods_plan_v1.json').read_text(encoding='utf-8'))
    notebook['cells'][0] = cell('markdown', '# S6E10: 有効手法の統合検証\n\n'
        '過去の提出CSVの平均ではなく、特徴量と学習レシピを統合して再学習します。'
        'LGB63＋距離TE/プロフィール/頻度＋3seed平均に元データモデルの予測特徴を追加。'
        'numeric Cat＋距離TEに39個のrating×乗客区分の交差カテゴリを追加。'
        'TabMは監査済み59のmember予測を保持し、LGB37.5%・Cat12.5%・TabM50%を固定。\n\n'
        'Inputは競技データ、58の完全保存Output、59の完全保存Output、'
        'arseniyshutko/binary-aviation-satisfaction-129k。GPU T4・Internet Off。'
        '新規学習は元データLGB1本、inner LGB3/Cat1、calibrationと最終用各LGB15/Cat5の計45本。'
        'LGBはCPU4threads、CatはGPU0、TabMの再学習はありません。\n\n'
        '元データは競技全予測行との21/20項目一致を除外し、元データのラベルだけで固定500round学習。'
        '全てのTE・統計・カテゴリ辞書は各fit内。59と同じH111942行を全calibration学習から除外。'
        'roundはさらに内側のtuneだけで調整し、H/Publicで手法・比率を選びません。'
        '過去の小改善を組み合わせる新仮説であり、改善確定・独立CVとは扱いません。'
        'sealedは最終学習にだけ使い、採点しません。最終2枠も維持します。\n\n'
        '全モデル・保存再生確認後のみsubmission.csvを作成。Output監査後に固定案を1件提出予定。'
        '実測時間は未確定。3時間の予算で不足fit開始前に残り900秒を確認します。'
        '途中fit・不整合は停止し、自動再学習しません。ユーザーがSave Version → Save & Run Allで実行してください。\n','intro')
    notebook['cells'][1] = cell('code',
        "from pathlib import Path\nimport sys, importlib\nDATA_OVERRIDE=None\nORIGINAL_OVERRIDE=None\n"
        "RUN=Path('/kaggle/working/s6e10_integrated_source_probability_cat_crosses_v1')\n",'settings')
    source = ''.join(notebook['cells'][2]['source'])
    for name in ('original_audit.py','original_distance.py','original_model.py','tabm_blend_poc.py','integrated_methods.py'):
        module = (ROOT/'s6e10'/name).read_text(encoding='utf-8')
        source += f"(PACKAGE/{name!r}).write_text({module!r},encoding='utf-8',newline='\\n')\n"
    notebook['cells'][2] = cell('code',source,'source')
    notebook['cells'][3] = cell('code',
        'from s6e10.audit import find_competition_data\n'
        'from s6e10.original_audit import find_original_data\n'
        'from s6e10.integrated_methods import find_run,source_fingerprint\n'
        f'PLAN={plan!r}\n'
        "if source_fingerprint()!=PLAN['source_sha256']:raise ValueError('Frozen69 source differs')\n"
        'DATA=find_competition_data(override=DATA_OVERRIDE)\n'
        'ORIGINAL=find_original_data(override=ORIGINAL_OVERRIDE)\n'
        "CPU_REFERENCE=find_run('tabm_seed_selection_cpu_core_v1')\n"
        "GPU_REFERENCE=find_run('tabm_seed_selection_finalize_v1')\n"
        'print(DATA,ORIGINAL,CPU_REFERENCE,GPU_REFERENCE)\n','preflight')
    notebook['cells'][4] = cell('code',
        'from s6e10.integrated_methods import run\n'
        'summary=run(DATA,ORIGINAL,CPU_REFERENCE,GPU_REFERENCE,RUN,PLAN)\n'
        "print('Status:',summary['status'])\nprint(summary)\n",'integrated-methods')
    return notebook


def build_tabr_pilot():
    plan = json.loads((ROOT/'reports/plans/tabr_resource_pilot_plan_v1.json').read_text(encoding='utf-8'))
    source = "from pathlib import Path\nimport sys, importlib\nPACKAGE=Path('/kaggle/working/s6e10')\nPACKAGE.mkdir(exist_ok=True)\n"
    source += "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n"
    for name in ('audit.py','artifacts.py','data.py','tabr_model.py','tabr_pilot.py'):
        module = (ROOT/'s6e10'/name).read_text(encoding='utf-8')
        source += f"(PACKAGE/{name!r}).write_text({module!r},encoding='utf-8',newline='\\n')\n"
    source += "for name in list(sys.modules):\n    if name=='s6e10' or name.startswith('s6e10.'):del sys.modules[name]\n"
    source += "sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    return dict(nbformat=4,nbformat_minor=5,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},
        'kaggle':{'accelerator':'gpu','isGpuEnabled':True,'isInternetEnabled':False,
                  'language':'python','sourceType':'notebook','dataSources':[]}},cells=[
        cell('markdown','# S6E10: TabR GPU resource pilot\n\n'
             '公式TabRのE/R/P・ラベルattentionを移植。Faissの代わりにPyTorchの分割厳密L2検索を使う別レシピです。'
             'GPU T4・Internet Off・Inputは競技データのみ。追加pipインストールはありません。\n\n'
             '固定16,384行・3epoch、メモリも同じfit行。近傍32、幅128、batch256、CUDA0 FP32。'
             '59と同じ深いtune分割内から抽出し、H・sealed・query・testを学習/辞書/参照メモリから除外。'
             '学習中も自己IDを検索から除外します。最大2,048行の推論・保存モデル再生を確認します。\n\n'
             '900秒の学習予算は各minibatch開始前に確認し、実行中stepは強制中断しません。'
             '途中Outputは自動再学習しません。AUC・採否判断・提出CSVはありません。GPU時間は未実測です。'
             'ユーザーがSave Version → Save & Run Allで実行し、完全Outputを保存してください。\n','intro'),
        cell('code',"from pathlib import Path\nDATA_OVERRIDE=None\nRUN=Path('/kaggle/working/s6e10_gpu_tabr_resource_pilot_v1')\n",'settings'),
        cell('code',source,'source'),
        cell('code','from s6e10.audit import find_competition_data\n'
             'from s6e10.tabr_pilot import run,source_fingerprint,preflight\n'
             f'PLAN={plan!r}\n'
             "if source_fingerprint()!=PLAN['source_sha256']:raise ValueError('Frozen70 source differs')\n"
             'DATA=find_competition_data(override=DATA_OVERRIDE)\nprint(preflight()[2:])\n','preflight'),
        cell('code',"summary=run(DATA,RUN,PLAN)\nprint('Status:',summary['status'])\nprint(summary)\n",'tabr-pilot')])



def build_qft_pilot():
    from s6e10.qft_pilot import MODULES,DEPENDENCIES,EXPERIMENT
    plan=json.loads((ROOT/'reports/plans/qft_resource_pilot_plan_v1.json').read_text(encoding='utf-8'))
    source="from pathlib import Path\nimport sys,importlib\nPACKAGE=Path('/kaggle/working/s6e10_73')\nPACKAGE.mkdir(exist_ok=True)\n(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n"
    for name in MODULES:
        source+=f"(PACKAGE/{name!r}).write_text({(ROOT/'s6e10'/name).read_text(encoding='utf-8')!r},encoding='utf-8',newline='\\n')\n"
    source+="sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    deps=[f'{k}=={v}' for k,v in DEPENDENCIES.items()]
    return dict(nbformat=4,nbformat_minor=5,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},
        'language_info':{'name':'python'},
        'kaggle':{'accelerator':'gpu','isGpuEnabled':True,'isInternetEnabled':True,
                  'language':'python','sourceType':'notebook','dataSources':[]}},cells=[
        cell('markdown','# S6E10-73: QFT GPU resource pilot\n\n'
             'GPU T4・Internet On、Inputは競技データのみ。ユーザーがSave Version → Save & Run Allで実行します。\n\n'
             '公開Q-FT v2に着想を得た独立実装の動作確認版です。著者スコアの再現ではありません。'
             'ModernBERT22層・幅768をランダム初期化。語彙入力を使わないため不要な言語語彙は2へ縮小。'
             '21特徴＋CLS＋2要約の24token、位置は全て0。列・値・周期数値embedding、fit内9補助値と28/17値の要約を使用。'
             '元データ・21個の補助モデル・言語checkpointは使いません。\n\n'
             '固定16,384行だけで入れ替え検出RTD3epoch→満足度2epoch。micro64×累積8＝実効512、CUDA0 FP16/SDPA。'
             '2GPU並列版ではありません。H・sealed・query・testは辞書・統計・RTDの交換元を含め全学習から除外。'
             '入れ替え後に補助値・要約を再計算し、実際に値が変わったセルだけをRTDの正例にします。\n\n'
             'AUC・採否判断・提出CSVはありません。pilotモデルを精度比較へ流用しません。'
             '学習予算20分を各microbatch前に確認します（step中の強制中断ではありません）。GPU時間は未実測。'
             '保存モデルの再予測を照合し、完全Outputを保存してください。途中Outputの自動再学習・CPUfallbackはしません。\n','intro'),
        cell('code',"import sys,subprocess\nfrom pathlib import Path\n"
             "if any(n=='transformers' or n.startswith('transformers.') for n in sys.modules):raise RuntimeError('Start a fresh session')\n"
             "DEPS=Path('/tmp/s6e10_73_dependencies')\n"
             f"PINS={deps!r}\n"
             "subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(DEPS),*PINS],check=True)\n"
             "sys.path.insert(0,str(DEPS))\n",'dependencies'),
        cell('code',source,'source'),
        cell('code','from s6e10_73.audit import find_competition_data\n'
             'from s6e10_73.qft_pilot import run,source_fingerprint,preflight\n'
             f'PLAN={plan!r}\n'
             "if source_fingerprint()!=PLAN['source_sha256']:raise ValueError('Frozen73 source differs')\n"
             f"DATA=find_competition_data()\nRUN=Path('/kaggle/working/{EXPERIMENT}')\n"
             'print(preflight()[2])\n','preflight'),
        cell('code',"summary=run(DATA,RUN,PLAN)\nprint('Status:',summary['status'])\nprint(summary)\n",'qft-pilot')])


def build_qft_assessment():
    from s6e10.qft_assessment import MODULES, DEPENDENCIES, EXPERIMENT
    plan = json.loads((ROOT/'reports/plans/qft_single_fit_assessment_plan_v1.json').read_text(encoding='utf-8'))
    source = ("from pathlib import Path\nimport sys,importlib\n"
              "PACKAGE=Path('/kaggle/working/s6e10_74')\nPACKAGE.mkdir(exist_ok=True)\n"
              "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n")
    for name in MODULES:
        source += f"(PACKAGE/{name!r}).write_text({(ROOT/'s6e10'/name).read_text(encoding='utf-8')!r},encoding='utf-8',newline='\\n')\n"
    source += "sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    deps = [f'{k}=={v}' for k, v in DEPENDENCIES.items()]
    return dict(nbformat=4, nbformat_minor=5, metadata={
        'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
        'language_info': {'name':'python'},
        'kaggle': {'accelerator':'gpu','isGpuEnabled':True,'isInternetEnabled':True,
                   'language':'python','sourceType':'notebook','dataSources':[]}}, cells=[
        cell('markdown', '# S6E10-74: QFT single-model accuracy assessment\n\n'
             'ユーザーがSave Version → Save & Run Allで実行します。GPU T4・Internet On・No persistence。'
             'Inputはコンペデータと69の保存Output（script359790676、59の監査済みcontrol）です。\n\n'
             '73と同じモデルを新規初期化し、fit pool447,766行の全体でRTD3→教師あり2epochsを1回学習。'
             'CUDA0 FP16、micro64×累積8、24token、22層・幅768。'
             'H111,942・sealed139,927・testは、辞書・統計・RTD donorも含め全fitから除外。'
             'pilot重み・元データ・追加teacher・TEは使いません。\n\n'
             '保存モデルのH全行再推論をatol1e-5/rtol0で照合した後、既使用Hで59・QFT単体・'
             '固定59prob90%＋QFTprob10%を報告します。主比較は固定10%と59の差。'
             'Hは探索用の既使用評価であり、独立検証・最終5モデル平均の性能評価ではありません。'
             'epoch・比率・seedをHやPublicから選び直しません。\n\n'
             '学習予算7,200秒はmicrobatch前に確認し、進行中演算を強制中断しません。'
             '全データ規模の所要時間・VRAMは未測定。OOM・非有限値・途中出力・replay不一致で停止し、'
             'CPUや別batchへのfallback・自動resumeはしません。failure.jsonも保存してください。'
             'test予測・最終学習・提出CSV・Public照会・最終2枠変更はありません。\n', 'intro'),
        cell('code', "import sys,subprocess\nfrom pathlib import Path\n"
             "if any(n=='transformers' or n.startswith('transformers.') for n in sys.modules):raise RuntimeError('Start a fresh session')\n"
             "DEPS=Path('/tmp/s6e10_74_dependencies')\n"
             f"PINS={deps!r}\n"
             "subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(DEPS),*PINS],check=True)\n"
             "sys.path.insert(0,str(DEPS))\n", 'dependencies'),
        cell('code', source, 'source'),
        cell('code', 'from s6e10_74.audit import find_competition_data\n'
             'from s6e10_74.qft_assessment import run,source_fingerprint,find_baseline,validate_plan,core\n'
             f'PLAN={plan!r}\nvalidate_plan(PLAN)\n'
             "DATA=find_competition_data()\nBASELINE=find_baseline()\n"
             f"RUN=Path('/kaggle/working/{EXPERIMENT}')\n"
             "print('Control:',BASELINE)\nprint(core.preflight()[2])\n", 'preflight'),
        cell('code', "summary=run(DATA,BASELINE,RUN,PLAN)\nprint('Status:',summary['status'])\nprint(summary)\n", 'qft-assessment')])


def build_auxiliary_realmlp_pilot():
    from s6e10.auxiliary_realmlp import MODULES, DEPENDENCIES, EXPERIMENT
    plan = json.loads((ROOT/'reports/plans/auxiliary_realmlp_resource_pilot_plan_v1.json').read_text(encoding='utf-8'))
    source = ("from pathlib import Path\nimport sys,importlib\n"
              "PACKAGE=Path('/kaggle/working/s6e10_75')\nPACKAGE.mkdir(exist_ok=True)\n"
              "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n")
    for name in MODULES:
        source += f"(PACKAGE/{name!r}).write_text({(ROOT/'s6e10'/name).read_text(encoding='utf-8')!r},encoding='utf-8',newline='\\n')\n"
    source += "sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    deps = [f'{k}=={v}' for k, v in DEPENDENCIES.items()]
    return dict(nbformat=4, nbformat_minor=5, metadata={
        'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
        'language_info': {'name':'python'},
        'kaggle': {'accelerator':'gpu','isGpuEnabled':True,'isInternetEnabled':True,
                   'language':'python','sourceType':'notebook','dataSources':[]}}, cells=[
        cell('markdown', '# S6E10-75: Auxiliary features + RealMLP resource pilot\n\n'
             'GPU T4・Internet On・No persistence。Inputはコンペデータのみ。'
             'ユーザーがSave Version → Save & Run Allで実行します。\n\n'
             '他の20入力から評価13列と乗客区分3列を予測し、観測値の確率・評価期待値・'
             'log確率和の30特徴を作る独立実装です。公開版の精度再現ではありません。'
             '16,384fit行内を3分割し、16targets×3folds＝48個のXGBoostをCUDA0で各200round固定学習。'
             '学習行は自分を除外したモデル、queryは3モデル平均。平均後にlog確率和を計算します。'
             '対象列自身・satisfaction・idは補助モデルの入力にしません。'
             '各foldの辞書もそのfoldのfitだけで作ります。未知targetの確率は0、logでは1e-6へclip。\n\n'
             'H・sealed・query2,048行・testは、無ラベル補助学習や辞書を含めfitから除外。'
             '元データ・公開OOF・距離TEは使いません。RealMLPは72の固定6epoch/内部8モデルの設定を使い、'
             'raw38 controlとraw38＋aux30を新規に各1回、計16ネットワーク学習します。'
             'validation行もqueryラベルも渡しません。\n\n'
             '全48補助モデルは保存後に同一GPUでheld＋query全行を再推論。'
             'RealMLP2モデルは保存後CPUでquery全行を再推論しatol1e-5/rtol0で照合します。'
             'VRAMはNN用torch計測と、nvidia-smiのGPU全体1秒サンプルを区別します。'
             '後者は他プロセスを含み、厳密なプロセス最大値ではありません。\n\n'
             '資源確認だけでAUC・混合率選択・提出CSV・Public照会・最終枠変更はありません。'
             'pilot重みは本評価に流用しません。全体1,800秒をround/処理区間の間で確認し、'
             '進行中演算を強制中断しません。GPU所要時間・VRAMは未測定。'
             '不整合・単一クラスfold・未完了epoch・OOM・replay不一致はfailure.jsonを残して停止。'
             'CPUへのfallbackや途中Outputの自動resumeはしません。\n', 'intro'),
        cell('code', "import sys,subprocess\nfrom pathlib import Path\n"
             "if any(n.split('.')[0] in {'pytabkit','xgboost','pytorch_lightning','torchmetrics','probmetrics'} for n in sys.modules):raise RuntimeError('Start a fresh session')\n"
             "DEPS=Path('/tmp/s6e10_75_dependencies')\n"
             f"PINS={deps!r}\n"
             "subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(DEPS),*PINS],check=True)\n"
             "sys.path.insert(0,str(DEPS))\n", 'dependencies'),
        cell('code', source, 'source'),
        cell('code', 'from s6e10_75.audit import find_competition_data\n'
             'from s6e10_75.auxiliary_realmlp import run,validate_plan,preflight\n'
             f'PLAN={plan!r}\nvalidate_plan(PLAN)\n'
             "DATA=find_competition_data()\n"
             f"RUN=Path('/kaggle/working/{EXPERIMENT}')\n"
             "print(preflight()[2])\nprint('48 auxiliary tasks +2 RealMLP fits; no AUC or submission.')\n", 'preflight'),
        cell('code', "summary=run(DATA,RUN,PLAN)\nprint('Status:',summary['status'])\nprint(summary)\n", 'auxiliary-realmlp-pilot')])


def build_priority_realmlp():
    from s6e10.priority_realmlp import MODULES, DEPENDENCIES, EXPERIMENT
    plan = json.loads((ROOT/'reports/plans/priority_realmlp_batch76_plan_v1.json').read_text(encoding='utf-8'))
    source = ("from pathlib import Path\nimport sys,importlib\n"
              "PACKAGE=Path('/kaggle/working/s6e10_76')\nPACKAGE.mkdir(exist_ok=True)\n"
              "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n")
    for name in MODULES:
        source += f"(PACKAGE/{name!r}).write_text({(ROOT/'s6e10'/name).read_text(encoding='utf-8')!r},encoding='utf-8',newline='\\n')\n"
    source += "sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    deps = [f'{k}=={v}' for k, v in DEPENDENCIES.items()]
    return dict(nbformat=4, nbformat_minor=5, metadata={
        'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
        'language_info': {'name':'python'},
        'kaggle': {'accelerator':'gpu','isGpuEnabled':True,'isInternetEnabled':True,
                   'language':'python','sourceType':'notebook','dataSources':[]}}, cells=[
        cell('markdown', '# S6E10-76: Fixed priority RealMLP batch\n\n'
             'GPU T4×2 / CUDA0、Internet On、No persistence。Inputはコンペ＋Stage69保存Output(script359790676)。'
             '2026-10-30のユーザー指示に基づき、検証から提出までエージェントが実行します。\n\n'
             '3構成：72の6epoch＋fit内cross-fit補助30特徴、公開Version10由来の3epoch raw38、'
             '同3epoch＋fit内頻度6/カテゴリ交差2/5fold平滑化TE4（50列）。'
             '公開版の再現ではなく、fit-local辞書と前処理、空のvalidation、固定epochを使う独立実装です。'
             '各構成5calibration＋5final＝RealMLP30fit/内部240ネットワーク、'
             '補助XGBoost16targets×3auxfolds×10scopes＝480個。pilot重みは再利用しません。\n\n'
             'calibrationの全依存からH/sealedを除外。Hは反復使用済みの探索用で、'
             '共有Hへの5平均を独立OOFと呼びません。最終学習ではsealedを学習だけに使用し採点しません。'
             '全学習後にHを記録し、結果にかかわらず3構成と等確率平均を各59prob90/new10で出力。'
             '提出は整合性監査後に4件まで。H/Publicから比率・epoch・seedを選ばず、最終59/V18枠は維持。\n\n'
             '各補助モデルはfirst4096held＋first4096queryを保存・再推論。'
             '各NNはfirst8192queryをCPU保存・復元してGPU予測と照合（atol1e-5/rtol0）。'
             '75の全query replayから変更した有限監査範囲であり、独立ローカル再推論とは区別します。'
             '全体4時間・NN各1800秒の処理間チェック。CPUfallback/partial resumeなし。'
             '失敗時はfailure.jsonを保存し、不完全なCSVは提出しません。\n', 'intro'),
        cell('code', "import sys,subprocess\nfrom pathlib import Path\n"
             "if any(n.split('.')[0] in {'pytabkit','xgboost','pytorch_lightning','torchmetrics','probmetrics'} for n in sys.modules):raise RuntimeError('Start a fresh session')\n"
             "DEPS=Path('/tmp/s6e10_76_dependencies')\n"
             f"PINS={deps!r}\n"
             "subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(DEPS),*PINS],check=True)\n"
             "sys.path.insert(0,str(DEPS))\n", 'dependencies'),
        cell('code', source, 'source'),
        cell('code', 'from s6e10_76.audit import find_competition_data\n'
             'from s6e10_76.priority_realmlp import run,validate_plan,aux\n'
             'from s6e10_76.realmlp_short_recipe import find_baseline\n'
             f'PLAN={plan!r}\nvalidate_plan(PLAN)\n'
             "DATA=find_competition_data()\nBASELINE=find_baseline()\n"
             f"RUN=Path('/kaggle/working/{EXPERIMENT}')\n"
             "print(aux.preflight()[2])\nprint('30 fresh NN fits +480 auxiliary boosters;4 fixed CSVs.')\n", 'preflight'),
        cell('code', "summary=run(DATA,BASELINE,RUN,PLAN)\nprint('Status:',summary['status'])\nprint(summary)\n", 'priority-batch')])


def build_soft_label_trees():
    from s6e10.soft_label_trees import MODULES, DEPENDENCIES, EXPERIMENT
    plan = json.loads((ROOT/'reports/plans/soft_label_trees77_plan_v1.json').read_text(encoding='utf-8'))
    source = ("from pathlib import Path\nimport sys,importlib\n"
              "PACKAGE=Path('/kaggle/working/s6e10_77')\nPACKAGE.mkdir(exist_ok=True)\n"
              "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n")
    for name in MODULES:
        source += f"(PACKAGE/{name!r}).write_text({(ROOT/'s6e10'/name).read_text(encoding='utf-8')!r},encoding='utf-8',newline='\\n')\n"
    source += "sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    return dict(nbformat=4, nbformat_minor=5, metadata={
        'kernelspec': {'display_name':'Python 3','language':'python','name':'python3'},
        'language_info': {'name':'python'},
        'kaggle': {'accelerator':'gpu','isGpuEnabled':True,'isInternetEnabled':True,
                   'language':'python','sourceType':'notebook','dataSources':[]}}, cells=[
        cell('markdown', '# S6E10-77: Fixed soft-label trees + leaf500\n\n'
             'GPU T4×2 / CUDA0、Internet On、No persistence。Inputはコンペ＋Stage69保存Output(script359790676)。'
             'ユーザーの2026-10-30指示により実学習・監査・提出までエージェントが実行します。\n\n'
             'transductive手法：各scopeの真のfit行だけでXGB/Cat/LGB教師を学習し、'
             '全testのsoft予測を等logit平均。学生XGB/Catは真fit＋test擬似ラベル（各test行weight0.5）を学習。'
             'test入力を学生学習に使うことを明示し、厳密なfit-only手法とは区別します。'
             'H入力を擬似学習には使いません。calibrationの全前処理/教師/擬似ラベルからH/sealedを除外。'
             '最終fitではsealedを学習だけに使用し、sealedは採点しません。\n\n'
             'fit-local raw21＋距離crossfitTE/3profile/log頻度の26特徴。'
             'XGB1500/Cat2000/LGB1500回固定、早期終了・Hによる回数選択なし。'
             'LGB min_child_samples500は100対照と対比較。'
             '5calibration＋5finalで計60モデル。全学習後だけHを記録。'
             '共有Hは過去に反復使用した探索評価であり、独立OOFとは呼びません。\n\n'
             '学生2種類/その等確率平均/leaf500を各59prob90/new10で4件出力し、H/Publicにかかわらず整合性監査後に提出。'
             '比率・seed・反復数の事後調整、最終59/V18枠変更なし。'
             '教師のreplay対象は連結したtest＋queryの先頭8192行、学生/leafはquery先頭8192行。'
             'CPU保存復元atol1e-5/rtol0。全体6時間の処理間予算確認、XGBは反復ごとにも確認。'
             'Catの学習途中は中断しません。CPUfallback/partial resumeなし。'
             '参照MathsOnChain script362548585はApache2.0。固定回数/fit-local特徴への独立適応であり公開スコア再現ではありません。\n', 'intro'),
        cell('code', "import sys,subprocess\nfrom pathlib import Path\n"
             "if any(n.split('.')[0] in {'xgboost','catboost','lightgbm'} for n in sys.modules):raise RuntimeError('Start a fresh session')\n"
             "DEPS=Path('/tmp/s6e10_77_dependencies')\n"
             f"PINS={[f'{k}=={v}' for k,v in DEPENDENCIES.items()]!r}\n"
             "subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(DEPS),*PINS],check=True)\n"
             "sys.path.insert(0,str(DEPS))\n", 'dependencies'),
        cell('code', source, 'source'),
        cell('code', 'from s6e10_77.audit import find_competition_data\n'
             'from s6e10_77.soft_label_trees import run,validate_plan,preflight\n'
             'from s6e10_77.realmlp_short_recipe import find_baseline\n'
             f'PLAN={plan!r}\nvalidate_plan(PLAN)\n'
             "DATA=find_competition_data()\nBASELINE=find_baseline()\n"
             f"RUN=Path('/kaggle/working/{EXPERIMENT}')\n"
             "print(preflight())\nprint('60fresh tree models; declared transductive TEST input;4fixed CSVs.')\n", 'preflight'),
        cell('code', "summary=run(DATA,BASELINE,RUN,PLAN)\nprint('Status:',summary['status'])\nprint(summary)\n", 'soft-label-batch')])


def build_priority_batch_audit():
    from s6e10.priority_batch_audit import MODULES, DEPENDENCIES, source_fingerprint
    plans={stage:json.loads((ROOT/f'reports/plans/{name}').read_text(encoding='utf-8')) for stage,name in
           [(76,'priority_realmlp_batch76_plan_v1.json'),(77,'soft_label_trees77_plan_v1.json')]}
    source=("from pathlib import Path\nimport sys,importlib\n"
            "PACKAGE=Path('/kaggle/working/s6e10_78')\nPACKAGE.mkdir(exist_ok=True)\n"
            "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n")
    for name in MODULES:
        source+=f"(PACKAGE/{name!r}).write_text({(ROOT/'s6e10'/name).read_text(encoding='utf-8')!r},encoding='utf-8',newline='\\n')\n"
    source+="sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    return dict(nbformat=4,nbformat_minor=5,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},
        'kaggle':{'accelerator':'none','isGpuEnabled':False,'isInternetEnabled':True,
                  'language':'python','sourceType':'notebook','dataSources':[]}},cells=[
        cell('markdown','# S6E10-78: Saved priority batch artifact audit\n\n'
             'CPU / Internet On / No persistence。新たな学習・調整・sealed採点は行いません。'
             'コンペデータとStage76保存Output(script363788438)を入力に追加してください。'
             'Stage77の完了後はSTAGEを77に固定した別保存版で、Stage77保存Outputに同じ監査を適用できます。\n\n'
             '全ファイル集合/hash、source/plan/input/split/ID、fit内辞書/TE/aux donor、'
             '全保存モデルの事前指定行CPU再推論、メンバー平均、固定90/10式、4CSVの全byte/行順を照合します。'
             'Stage76は480補助モデルのfirst4096held＋4096query、30NNのfirst8192queryを確認。'
             'Stage77は60モデルのfirst8192query（教師はtest＋query連結順）を確認します。'
             '元の許容値atol1e-5/rtol0を維持。Kaggleの別CPU実行による保存モデル検証であり、'
             '補助特徴の期待値/log和はfloat64参照とfloat32の演算回数から導くgamma_n境界で確認し、'
             'BLASのbatch形状による丸め差をbit完全一致とは要求しません。実確率は完全一致、モデル再推論許容値は変更しません。'
             '独立ローカル推論や独立した精度検証とは区別します。'
             'ブラウザのダウンロード制限は回避しません。\n','intro'),
        cell('code',"import sys,subprocess\nfrom pathlib import Path\n"
             "DEPS=Path('/tmp/s6e10_78_dependencies')\n"
             f"PINS={[f'{k}=={v}' for k,v in DEPENDENCIES.items()]!r}\n"
             "subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(DEPS),*PINS],check=True)\n"
             "sys.path.insert(0,str(DEPS))\n",'dependencies'),
        cell('code',source,'source'),
        cell('code','from s6e10_78.priority_batch_audit import audit,source_fingerprint,read,write_json,nn,trees\n'
             'from s6e10_78.audit import find_competition_data\n'
             f'assert source_fingerprint()=={source_fingerprint()!r}\n'
             f'PLANS={plans!r}\nSTAGE=76\n'
             "module=nn if STAGE==76 else trees\n"
             "matches=[p for p in Path('/kaggle/input').rglob('summary.json') if p.parent.name==module.EXPERIMENT]\n"
             "if len(matches)!=1:raise FileNotFoundError('Attach exactly one matching complete saved Output')\n"
             "ROOT=matches[0].parent\nDATA=find_competition_data()\n"
             "nn.aux.preflight(test_only_cpu=True)\ntrees.preflight(test_only_cpu=True)\n"
             "print('Saved-output CPU audit only; zero model fits. Stage',STAGE)\n",'preflight'),
        cell('code',"result=audit(ROOT,DATA,PLANS[STAGE],STAGE)\n"
             "write_json(Path(f'/kaggle/working/stage78_audit{STAGE}.json'),result)\n"
             "print('AUDIT_RESULT_JSON',__import__('json').dumps(result,sort_keys=True))\n",'artifact-audit')])


def build_tabicl_resource():
    from s6e10.tabicl_resource import MODULES, DEPENDENCIES, WHEEL_SHA, EXPERIMENT
    plan=json.loads((ROOT/'reports/plans/tabicl_resource79_plan_v1.json').read_text(encoding='utf-8'))
    source=("from pathlib import Path\nimport sys,importlib\n"
            "PACKAGE=Path('/kaggle/working/s6e10_79')\nPACKAGE.mkdir(exist_ok=True)\n"
            "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n")
    for name in MODULES:
        source+=f"(PACKAGE/{name!r}).write_text({(ROOT/'s6e10'/name).read_text(encoding='utf-8')!r},encoding='utf-8',newline='\\n')\n"
    source+="sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    return dict(nbformat=4,nbformat_minor=5,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},
        'kaggle':{'accelerator':'gpu','isGpuEnabled':True,'isInternetEnabled':True,
                  'language':'python','sourceType':'notebook','dataSources':[]}},cells=[
        cell('markdown','# S6E10-79: Official TabICLv2 resource pilot\n\n'
             'GPU T4×2 / CUDA0 / Internet On / No persistence。入力はコンペのみ。'
             '公式PyPI tabicl2.2.0と公式TabICLv2 classifier20260212のBSD3公開重みをSHA256固定で使用。'
             'コンペの公開OOF・教師予測は使いません。\n\n'
             'calibration_0内だけから固定16384context＋非重複1024query、H/sealed/testを除外。'
             'raw21、context内カテゴリ辞書/unknown0、数値欠損0。2estimators、batch1、KVcache、'
             'AMP、FA3無効、CPU offload、seed42固定。'
             'fit/1024queryの時間・GPUメモリ・全1024行の保存cache復元推論atol1e-5/rtol0を確認します。'
             '資源のみ、AUC・CSV・提出・採用判断なし。30分の処理間予算、fallback/resumeなし。\n\n'
             '資源監査後に別の固定精度/提出計画を作り、新しいcontext/cacheを使用。'
             'pilotの予測精度でcontext数や重みを調整しません。最終59/V18枠は維持。'
             '公式参照：github.com/soda-inria/tabicl、huggingface.co/jingang/TabICL。\n','intro'),
        cell('code',"import sys,subprocess,hashlib\nfrom pathlib import Path\n"
             "DEPS=Path('/tmp/s6e10_79_dependencies')\nWHEELS=Path('/tmp/s6e10_79_wheels')\nWHEELS.mkdir(exist_ok=True)\n"
             "subprocess.run([sys.executable,'-m','pip','download','--no-deps','--dest',str(WHEELS),'tabicl==2.2.0'],check=True)\n"
             "wheel=WHEELS/'tabicl-2.2.0-py3-none-any.whl'\n"
             f"assert hashlib.sha256(wheel.read_bytes()).hexdigest()=={WHEEL_SHA!r}\n"
             f"PINS={[f'{k}=={v}' for k,v in DEPENDENCIES.items() if k!='tabicl']!r}\n"
             "subprocess.run([sys.executable,'-m','pip','install','--no-deps','--target',str(DEPS),str(wheel),*PINS],check=True)\n"
             "sys.path.insert(0,str(DEPS))\n",'dependencies'),
        cell('code',source,'source'),
        cell('code','from s6e10_79.tabicl_resource import run,validate_plan,download_checkpoint\n'
             'from s6e10_79.audit import find_competition_data\n'
             f'PLAN={plan!r}\nvalidate_plan(PLAN)\n'
             "DATA=find_competition_data()\nCHECKPOINT=download_checkpoint('/kaggle/working/tabicl_weights')\n"
             f"RUN=Path('/kaggle/working/{EXPERIMENT}')\n"
             "print('Resource only:16384context/1024query; no AUC/CSV/submission.')\n",'preflight'),
        cell('code',"summary=run(DATA,RUN,PLAN,CHECKPOINT)\nprint('RESOURCE_RESULT_JSON',__import__('json').dumps(summary,sort_keys=True))\n",'resource-pilot')])


def build_tabicl_submission():
    from s6e10.tabicl_submission import MODULES
    plan=json.loads((ROOT/'reports/plans/tabicl_fixed_submission80_plan_v1.json').read_text(encoding='utf-8'))
    notebook=build_tabicl_resource()
    notebook['cells'][0]=cell('markdown','# S6E10-80: Fixed raw TabICLv2 context ensemble\n\n'
        'GPU T4×2 / CUDA0 / Internet On / No persistence。Inputはコンペ＋Stage69保存Output(script359790676)'
        '＋Stage79保存Output(script364086483)。最初に79の全artifact/source/input/行IDと保存cache再推論を確認し、'
        'pilot cacheは破棄。精度評価には新しい10contextを作ります。\n\n'
        'raw21、各fit scope内からstratified16384行/seed2042固定。辞書・内部変換はcontextだけでfit。'
        '公開synthetic事前学習TabICLv2の重みは固定、2estimators、KVcache、AMP、FA3無効、CPU offload。'
        'queryを1024行ずつ処理し、5calibration＋5finalを等確率平均。'
        'calibrationの全contextからH/sealedを除外。finalはsealedを学習に含み得ますが採点しません。\n\n'
        '全context完了後、全保存ファイル/hash/fit・query行/前処理/平均/CSV全byteを監査。'
        '各保存contextはfirst8192queryを同GPUへ復元して再推論（atol1e-5/rtol0）。'
        'その後だけhistoricalHの単体平均・固定10%を報告し、成績にかかわらず59prob90/new10を1件提出。'
        '共有Hは探索評価であり独立OOFではありません。比率/context/seedの後付け調整と最終59/V18枠変更なし。'
        '全体3時間、context後・query chunkごとに予算確認。CPUfallback/partial resumeなし。\n','intro')
    notebook['cells'][1]['source']=[s.replace('_79_','_80_') for s in notebook['cells'][1]['source']]
    source=("from pathlib import Path\nimport sys,importlib\n"
            "PACKAGE=Path('/kaggle/working/s6e10_80')\nPACKAGE.mkdir(exist_ok=True)\n"
            "(PACKAGE/'__init__.py').write_text('',encoding='utf-8')\n")
    for name in MODULES:
        source+=f"(PACKAGE/{name!r}).write_text({(ROOT/'s6e10'/name).read_text(encoding='utf-8')!r},encoding='utf-8',newline='\\n')\n"
    source+="sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    notebook['cells'][2]=cell('code',source,'source')
    notebook['cells'][3]=cell('code','from s6e10_80.tabicl_submission import run,validate_plan,resource\n'
        'from s6e10_80.audit import find_competition_data\n'
        'from s6e10_80.realmlp_short_recipe import find_baseline\n'
        f'PLAN={plan!r}\nvalidate_plan(PLAN)\n'
        "DATA=find_competition_data()\nBASELINE=find_baseline()\n"
        "pilots=[p.parent for p in Path('/kaggle/input').rglob('summary.json') if p.parent.name==resource.EXPERIMENT]\n"
        "if len(pilots)!=1:raise FileNotFoundError('Attach exactly one Stage79 saved Output')\nPILOT=pilots[0]\n"
        "CHECKPOINT=resource.download_checkpoint('/kaggle/working/tabicl_weights')\n"
        "RUN=Path('/kaggle/working/gpu_tabiclv2_fixed10pct80_v1')\n"
        "print('10fresh contexts,20transformed estimators;1fixed CSV after complete saved artifact audit.')\n",'preflight')
    notebook['cells'][4]=cell('code',"summary=run(DATA,BASELINE,RUN,PLAN,CHECKPOINT,PILOT)\n"
        "print('TFM_RESULT_JSON',__import__('json').dumps(summary,sort_keys=True))\n",'fixed-submission')
    return notebook


def build_deep_regularized_xgb():
    from s6e10.deep_regularized_xgb import MODULES
    plan=json.loads((ROOT/'reports/plans/deep_regularized_xgb81_plan_v1.json').read_text(encoding='utf8'))
    notebook=build_soft_label_trees()
    notebook['cells'][0]=cell('markdown','# S6E10-81: Fixed deep regularized XGBoost\n\n'
        'GPU T4×2 / CUDA0 / Internet On / No persistence。コンペ＋Stage77保存Output(script364082234)を入力に追加。'
        'discussion753959のjoint parameter bundleを独立適応。公開スコア再現・純粋な深さablationではありません。'
        '事前固定4000rounds、depth9、eta.019、colsample.37、lambda15.7、min_child_weight20。'
        'Stage77と同じfit-local26特徴、5calibration＋5final、計10新規モデル。original teacher追加なし。'
        '対照は正確な保存77 teacher_xgb、再学習なし。全77入力hash/source/splitを検証し、'
        'fit/query/test全特徴と行IDを再構成照合、保存対照の元replay範囲をCPU再推論。'
        'calibrationからH/sealedを除外、finalでsealedは学習だけに利用、採点なし。'
        '10新規モデルの保存CPU first8192query再推論atol1e-5/rtol0と全artifact/平均/CSV byte監査を通過後だけHを記録。'
        'Hは反復利用した探索評価であり独立OOFではありません。成績にかかわらず59prob90/new10を1件提出。'
        '後付け調整・最終59/V18枠変更なし。全体2時間、XGB反復ごと予算確認、CPUfallback/resumeなし。\n','intro')
    notebook['cells'][1]['source']=[s.replace('_77_','_81_') for s in notebook['cells'][1]['source']]
    source=("from pathlib import Path\nimport sys,importlib\nPACKAGE=Path('/kaggle/working/s6e10_81')\n"
            "PACKAGE.mkdir(exist_ok=True)\n(PACKAGE/'__init__.py').write_text('',encoding='utf8')\n")
    for name in MODULES:
        source+=f"(PACKAGE/{name!r}).write_text({(ROOT/'s6e10'/name).read_text(encoding='utf8')!r},encoding='utf8',newline='\\n')\n"
    source+="sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
    notebook['cells'][2]=cell('code',source,'source')
    notebook['cells'][3]=cell('code','from s6e10_81.deep_regularized_xgb import run,validate_plan,control\n'
        'from s6e10_81.audit import find_competition_data\n'
        f'PLAN={plan!r}\nvalidate_plan(PLAN)\nDATA=find_competition_data()\n'
        "roots=[p.parent for p in Path('/kaggle/input').rglob('summary.json') if p.parent.name==control.EXPERIMENT]\n"
        "if len(roots)!=1:raise FileNotFoundError('Attach exactly one Stage77 saved Output')\nCONTROL=roots[0]\n"
        "RUN=Path('/kaggle/working/gpu_deep_regularized_xgb81_v1')\n"
        "print('10fresh XGB fits; exact cached77 control;1fixed CSV after saved-artifact audit.')\n",'preflight')
    notebook['cells'][4]=cell('code',"summary=run(DATA,CONTROL,RUN,PLAN)\n"
        "print('DEEP_RESULT_JSON',__import__('json').dumps(summary,sort_keys=True))\n",'deep-xgb')
    return notebook


def build_audited_submission_files(plan=None):
    from s6e10.audited_submission_files import source_fingerprint
    if plan is None:
        plan=json.loads((ROOT/'reports/plans/audited_submission_files82_plan_v1.json').read_text(encoding='utf8'))
    source=(ROOT/'s6e10/audited_submission_files.py').read_text(encoding='utf8')
    return dict(nbformat=4,nbformat_minor=5,metadata={
        'kernelspec':{'display_name':'Python 3','language':'python','name':'python3'},'language_info':{'name':'python'},
        'kaggle':{'accelerator':'none','isGpuEnabled':False,'isInternetEnabled':False,
                  'language':'python','sourceType':'notebook','dataSources':[]}},cells=[
        cell('markdown','# S6E10-82: Audited submission CSV files\n\n'
             'CPU / No persistence。コンペと対象stageの保存Outputを入力に追加。'
             'モデルファイルの多いNotebookから監査済みCSVだけをKaggle内でbyte変更なしにコピーし、'
             '提出画面で選択できる少数のファイルへまとめます。'
             '全source audit anchor/hash、CSV hash、sampleのID/行順、有限0–1確率を先に検証。'
             'コピー前後SHA256一致を必須とします。学習・予測値変更・sealed採点・自動提出・最終枠変更なし。'
             'package_complete.json成功を確認してから各CSVを提出。ダウンロード制限を回避しません。\n','intro'),
        cell('code','from pathlib import Path\nimport sys,importlib\n'
             f"Path('/kaggle/working/s6e10_submission_packager.py').write_text({source!r},encoding='utf8',newline='\\n')\n"
             "sys.path.insert(0,'/kaggle/working')\nimportlib.invalidate_caches()\n"
             'from s6e10_submission_packager import publish,source_fingerprint,fingerprint\n'
             f'assert source_fingerprint()=={source_fingerprint()!r}\n','source'),
        cell('code',f'PLAN={plan!r}\n'
             "samples=[p for p in Path('/kaggle/input').rglob('sample_submission.csv') if fingerprint(p)==PLAN['sample_sha256']]\n"
             "if len(samples)!=1:raise FileNotFoundError('Attach competition sample and immutable saved Outputs')\n"
             "SAMPLE=samples[0]\nOUTPUT=Path('/kaggle/working')\n"
             "print('Audited byte-preserving CSV copies:',len(PLAN['targets']))\n",'preflight'),
        cell('code',"result=publish(SAMPLE,Path('/kaggle/input'),OUTPUT,PLAN)\n"
             "print('PACKAGE_RESULT_JSON',__import__('json').dumps(result,sort_keys=True))\n",'package')])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    if not args.check:
        NOTEBOOK_ROOT.mkdir(parents=True, exist_ok=True)
    for output, notebook in ((OUTPUT, build()), (TRAIN_OUTPUT, build_training()),
                             (NESTED_OUTPUT, build_nested()), (SEALED_OUTPUT, build_sealed()),
                             (DIVERSITY_OUTPUT, build_diversity()), (BLEND_OUTPUT, build_blend_finalize()),
                             (CAT_OUTPUT, build_catboost()), (CAT_FINAL_OUTPUT, build_cat_finalize()),
                             (INTERACTION_OUTPUT, build_interactions()), (DELAY_OUTPUT, build_delays()),
                             (DISTANCE_OUTPUT, build_distances()), (DIAGNOSTICS_OUTPUT, build_diagnostics()),
                             (COMPLETE_OOF_OUTPUT, build_complete_oof()), (DISTANCE_TE_OUTPUT, build_distance_te()),
                             (DISTANCE_TE_BLEND_OUTPUT, build_distance_te_blend()),
                             (XGB_DISTANCE_TE_OUTPUT, build_xgb_distance_te()),
                             (DUAL_DISTANCE_TE_BLEND_OUTPUT, build_dual_distance_te_blend()),
                             (DISTANCE_TE_FINALIZE_OUTPUT, build_distance_te_finalize()),
                             (CAT_DISTANCE_TE_OUTPUT, build_cat_distance_te()),
                             (CAT_TE_BLEND_OUTPUT, build_cat_te_blend()),
                             (RECOVERY_OUTPUT, build_recover_te_oof()),
                             (CAT_TE_FINALIZE_OUTPUT, build_cat_te_finalize()),
                             (PROFILE_OUTPUT, build_distance_profiles()),
                             (PROFILE_BLEND_OUTPUT, build_profile_blend()),
                             (PROFILE_FINALIZE_OUTPUT, build_profile_finalize()),
                             (FREQUENCY_OUTPUT, build_distance_frequency()),
                             (FREQUENCY_BLEND_OUTPUT, build_frequency_blend()),
                             (FREQUENCY_FINALIZE_OUTPUT, build_frequency_finalize()),
                             (CAPACITY_OUTPUT, build_capacity()),
                             (CAPACITY_BLEND_OUTPUT, build_capacity_blend()),
                             (CAPACITY_FINALIZE_OUTPUT, build_capacity_finalize()),
                             (SEED_AVERAGE_OUTPUT, build_seed_average()),
                             (ORIGINAL_AUDIT_OUTPUT, build_original_audit()),
                             (SEED_BLEND_OUTPUT, build_seed_blend()),
                             (ORIGINAL_PRIOR_OUTPUT, build_original_prior()),
                             (COMPOUND_OUTPUT, build_compound()),
                             (ORIGINAL_MODEL_OUTPUT, build_original_model()),
                             (ORIGINAL_MODEL_BLEND_OUTPUT, build_original_model_blend()),
                             (ORIGINAL_MODEL_FINALIZE_OUTPUT, build_original_model_finalize()),
                             (SEED_FINALIZE_OUTPUT, build_seed_finalize()),
                             (CAT_RATING_OUTPUT, build_cat_rating_comparison()),
                             (CAT_CROSS_OUTPUT, build_cat_cross_comparison(full_folds=True)),
                             (STACK_OUTPUT, build_stack_comparison(full_folds=True)),
                             (CAPACITY127_OUTPUT, build_capacity127_comparison(full_folds=True)),
                             (REGULARIZATION_OUTPUT, build_regularization_comparison()),
                             (REGULARIZATION_BLEND_OUTPUT, build_regularization_blend()),
                             (REGULARIZATION_FINALIZE_OUTPUT, build_regularization_finalize()),
                             (LEARNING_RATE_OUTPUT, build_learning_rate_comparison()),
                             (notebook_path('49_Learning_Rate_Shared_Cat_Blend.ipynb'), build_learning_rate_blend()),
                             (notebook_path('50_CPU_LGB_Profile_Expansion.ipynb'), build_profile_expansion_comparison()),
                             (notebook_path('51_Profile_Expansion_Shared_Cat_Blend.ipynb'), build_profile_expansion_blend()),
                             (notebook_path('52_GPU_TabM_Resource_Pilot.ipynb'), build_tabm_pilot()),
                             (notebook_path('53_GPU_TabM_Nested_Comparison.ipynb'), build_tabm_comparison()),
                             (notebook_path('54_TabM_Shared_Core_Blend.ipynb'), build_tabm_blend()),
                             (notebook_path('55_GPU_TabM_Fold_Average_PoC.ipynb'), build_tabm_deployment()),
                             (notebook_path('56_GPU_TabM_Ensemble_Finalize.ipynb'), build_tabm_deployment('final_test')),
                             (notebook_path('57_GPU_TabM_Member_Seed_Diagnostic.ipynb'), build_tabm_seed_diagnostic()),
                             (notebook_path('58_CPU_TabM_Seed_Ensemble_Core.ipynb'), build_tabm_seed_finalize()),
                             (notebook_path('59_GPU_TabM_Seed_Selection_Finalize.ipynb'), build_tabm_seed_finalize(True)),
                             (notebook_path('66_GPU_RealMLP_Resource_Pilot.ipynb'), build_realmlp_pilot()),
                             (notebook_path('67_GPU_RealMLP_Fixed_Submission_PoC.ipynb'), build_realmlp_poc()),
                             (notebook_path('69_GPU_Integrated_Methods.ipynb'), build_integrated_methods()),
                             (notebook_path('70_GPU_TabR_Resource_Pilot.ipynb'), build_tabr_pilot()),
                             (notebook_path('72_GPU_RealMLP_Short_Recipe_PoC.ipynb'), build_realmlp_short_recipe()),
                             (notebook_path('73_GPU_QFT_Resource_Pilot.ipynb'), build_qft_pilot()),
                             (notebook_path('74_GPU_QFT_Single_Model_Assessment.ipynb'), build_qft_assessment()),
                             (notebook_path('75_GPU_Auxiliary_RealMLP_Resource_Pilot.ipynb'), build_auxiliary_realmlp_pilot()),
                             (notebook_path('76_GPU_Priority_RealMLP_Batch.ipynb'), build_priority_realmlp()),
                             (notebook_path('77_GPU_Soft_Label_Trees.ipynb'), build_soft_label_trees()),
                             (notebook_path('78_CPU_Priority_Batch_Artifact_Audit.ipynb'), build_priority_batch_audit()),
                             (notebook_path('79_GPU_TabICLv2_Resource_Pilot.ipynb'), build_tabicl_resource()),
                             (notebook_path('80_GPU_TabICLv2_Fixed_Submission.ipynb'), build_tabicl_submission()),
                             (notebook_path('81_GPU_Deep_Regularized_XGB.ipynb'), build_deep_regularized_xgb()),
                             (notebook_path('82_CPU_Audited_Submission_Files.ipynb'), build_audited_submission_files())):
        current = False
        if output.is_file():
            try:
                current = same_notebook_sources(json.loads(output.read_text(encoding='utf-8')), notebook)
            except (ValueError, TypeError, KeyError, AttributeError):
                current = False
        if args.check:
            if not current:
                if output.is_file():
                    actual = json.loads(output.read_text(encoding='utf-8'))
                    for a, b in zip(actual.get('cells', []), notebook['cells']):
                        left, right = ''.join(a.get('source', [])).splitlines(), ''.join(b['source']).splitlines()
                        if left != right:
                            for line, (old, new) in enumerate(zip(left, right), 1):
                                if old != new:
                                    print(f"{output.name} cell {b['id']} line {line}: actual={old[:180]!r}; expected={new[:180]!r}")
                                    break
                            else:
                                print(f"{output.name} cell {b['id']}: source line counts {len(left)}/{len(right)}")
                raise SystemExit(f'{output.name} is stale. Run python build_notebooks.py.')
        else:
            output.parent.mkdir(parents=True, exist_ok=True)
            if not current:
                output.write_text(json.dumps(notebook, ensure_ascii=False, indent=1) + '\n', encoding='utf-8')
            print(output.name)
    if args.check:
        print('Notebook sources are current.')


if __name__ == '__main__':
    main()
