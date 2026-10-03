"""Build self-contained CPU notebooks from the tested package sources."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / '01_Data_Audit.ipynb'
TRAIN_OUTPUT = ROOT / '02_CPU_Baseline.ipynb'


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    for output, notebook in ((OUTPUT, build()), (TRAIN_OUTPUT, build_training())):
        text = json.dumps(notebook, ensure_ascii=False, indent=1) + '\n'
        if args.check:
            if not output.is_file() or output.read_text(encoding='utf-8') != text:
                raise SystemExit(f'{output.name} is stale. Run python build_notebooks.py.')
        else:
            output.write_text(text, encoding='utf-8')
            print(output.name)
    if args.check:
        print('Notebook sources are current.')


if __name__ == '__main__':
    main()
