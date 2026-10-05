"""Rebuild unsaved stage16/19 OOF, requiring a checked stage13 control first."""
from pathlib import Path

from . import cat_distance_te_comparison as cat
from . import xgb_distance_te_comparison as xgb
from .data import load_data
from .models import BaselineConfig
from .nested import SelectionProtocol, sealed_split
from .split import make_splits


def prepare_recovery(data, reference, xgb_output, cat_output, config=None, protocol=None):
    """Validate both legacy references before either component can start fitting."""
    if reference is None:
        raise FileNotFoundError('Recovery requires saved complete stage13/07 OOF. '
                                'Add its Notebook Output; logs and submission CSV are insufficient. '
                                'No training started.')
    reference = cat.find_raw_reference(override=reference).resolve()
    paths = list(map(lambda p: Path(p).resolve(), (data, reference, xgb_output, cat_output)))
    for index, output in enumerate(paths[2:], start=2):
        for other in paths[:index]:
            if output == other or other in output.parents or output in other.parents:
                raise ValueError('Recovery outputs must be separate from Input, reference and each other.')
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    train, _, _, y, _ = load_data(data)
    development, _ = sealed_split(y, protocol)
    train, y = train.iloc[development].reset_index(drop=True), y.iloc[development].reset_index(drop=True)
    _, fold_id = make_splits(y, config.n_splits, protocol.outer_seed)
    # CatBoost has no legacy inner predictions; its raw inner fit is still necessary.
    xgb.load_raw_reference(data, reference, config, protocol, train, y, fold_id)
    cat.load_raw_reference(data, reference, config, protocol, train, y, fold_id)
    print('Both raw controls verified. Only stage16/19 CPU fitting will run.', flush=True)
    return reference


def run_recovery(data, reference, xgb_output, cat_output, config=None, protocol=None, folds=None):
    config, protocol = config or BaselineConfig(), protocol or SelectionProtocol()
    if folds is not None:
        folds = list(folds)
        if (not folds or len(set(folds)) != len(folds)
                or any(type(f) is not int or not 0 <= f < config.n_splits for f in folds)):
            raise ValueError('Select distinct valid folds before recovery')
    reference = prepare_recovery(data, reference, xgb_output, cat_output, config, protocol)
    sx = xgb.run_xgb_distance_te(data, xgb_output, config, protocol, folds, prior_run=reference)
    sc = cat.run_cat_distance_te(data, cat_output, config, protocol, folds, prior_run=reference)
    return {'status': 'complete' if sx['status'] == sc['status'] == 'complete' else 'partial',
            'xgb': sx, 'cat': sc, 'sealed_evaluated': False, 'submission_written': False}
