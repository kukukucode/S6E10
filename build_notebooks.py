"""Build the self-contained CPU audit notebook from the tested package source."""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / '01_Data_Audit.ipynb'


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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    text = json.dumps(build(), ensure_ascii=False, indent=1) + '\n'
    if args.check:
        if not OUTPUT.is_file() or OUTPUT.read_text(encoding='utf-8') != text:
            raise SystemExit('Notebook is stale. Run python build_notebooks.py.')
        print('Notebook source is current.')
    else:
        OUTPUT.write_text(text, encoding='utf-8')
        print(OUTPUT.name)


if __name__ == '__main__':
    main()
