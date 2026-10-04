"""Inspect saved comparison outputs without loading predictions or training libraries."""
import json
from pathlib import Path

BASE_EXPERIMENT = 'cpu_raw_lgb_xgb_nested_v1'
CAT_EXPERIMENT = 'cpu_catboost_nested_addition_v1'
EXPERIMENTS = (CAT_EXPERIMENT, BASE_EXPERIMENT)


def read_document(path):
    value = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(value, dict):
        raise ValueError(f'Expected JSON object: {path}')
    return value


def inspect_oof_output(folder):
    """Check completeness/file presence only; diagnostics still verifies all identities."""
    folder = Path(folder).resolve()
    result = dict(folder=str(folder), experiment=None, status='unavailable',
                  completed_folds=None, n_splits=None, files_complete=False, issues=[])
    try:
        manifest = read_document(folder / 'manifest.json')
        experiment = result['experiment'] = manifest.get('experiment')
        if experiment not in EXPERIMENTS:
            result['issues'].append('Not stage05/07 OOF; finalize/submission outputs cannot be used.')
            return result
        summary = read_document(folder / 'summary.json')
        result.update(status=summary.get('status'), completed_folds=summary.get('completed_folds'),
                      n_splits=manifest.get('config', {}).get('n_splits'))
        n = result['n_splits']
        if type(n) is not int or n < 2:
            result['issues'].append('Invalid configured fold count.')
            return result
        if (result['status'] != 'complete' or result['completed_folds'] != n
                or summary.get('n_splits') != n):
            result['issues'].append(f"OOF is partial or inconsistent: {result['completed_folds']}/{n} folds.")
        required = ['split.npz', 'predictions.npz']
        for fold in range(n):
            required += [f'fold_{fold}.npz', f'fold_{fold}.json', f'lock_{fold}.json']
            if experiment == BASE_EXPERIMENT:
                required.append(f'inner_{fold}.npz')
        missing = [name for name in required if not (folder / name).is_file()]
        if missing:
            result['issues'].append('Missing files: ' + ', '.join(missing))
        if experiment == CAT_EXPERIMENT:
            base = inspect_oof_output(folder / 'base')
            if base['experiment'] != BASE_EXPERIMENT or not base['files_complete']:
                result['issues'].append('Stage07 base/ is not complete stage05 OOF: ' + '; '.join(base['issues']))
        result['files_complete'] = not result['issues']
    except (OSError, ValueError, AttributeError) as error:
        result['issues'].append(f'{type(error).__name__}: {error}')
    return result


def inventory_oof_outputs(roots=('/kaggle/input', '/kaggle/working')):
    folders = set()
    for root in map(Path, roots):
        if root.is_dir():
            for path in root.rglob('manifest.json'):
                try:
                    if read_document(path).get('experiment') in EXPERIMENTS:
                        folders.add(path.parent.resolve())
                except (OSError, ValueError):
                    continue
    return [inspect_oof_output(folder) for folder in sorted(folders)]


def format_inventory(items):
    if not items:
        return 'No stage05/07 OOF manifest found in the searched Input/working folders.'
    return '\n'.join(
        f"{item['folder']} | {item['status']} | {item['completed_folds']}/{item['n_splits']} folds"
        f" | files_complete={item['files_complete']}"
        + ('\n  ' + '; '.join(item['issues']) if item['issues'] else '') for item in items)


def print_oof_handoff(folder):
    item = inspect_oof_output(folder)
    print(format_inventory([item]))
    if not item['files_complete']:
        print('次の診断へ進む前に、同じSession/RUNでFOLDS=Noneにして完了させてください。')
    else:
        print('このSession内には必要ファイルがあります。保存済みKaggle Versionの存在は未確認です。')
        print('Session終了・別Notebookへの移動前にOutputを保存し、保存版のOutputタブで'
              'このフォルダー・summary.json・predictions.npzを確認してください。')
        print('12のAdd Input → Notebook Outputで、その完了済みVersionを追加してください。'
              '学習ログやGitHubのipynbだけではOOFは引き継げません。')
    return item
