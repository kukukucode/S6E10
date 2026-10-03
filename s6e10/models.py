from dataclasses import asdict, dataclass

import lightgbm as lgb


@dataclass(frozen=True)
class BaselineConfig:
    n_splits: int = 5
    seed: int = 42
    threads: int = 4
    max_rounds: int = 5000
    early_stopping: int = 100
    log_period: int = 100

    def __post_init__(self):
        if min(self.threads, self.max_rounds, self.early_stopping) < 1:
            raise ValueError('Threads, rounds and early stopping must be positive')

    def to_dict(self):
        return asdict(self)


def model_parameters(config):
    return dict(objective='binary', metric='auc', learning_rate=0.05,
                num_leaves=31, max_depth=-1, min_child_samples=100,
                reg_alpha=0.0, reg_lambda=1.0, subsample=1.0, subsample_freq=0,
                colsample_bytree=1.0, max_bin=255, n_estimators=config.max_rounds,
                random_state=config.seed, n_jobs=config.threads, device_type='cpu',
                deterministic=True, force_col_wise=True, verbosity=-1)


def fit_baseline(xfit, yfit, xvalid, yvalid, config):
    model = lgb.LGBMClassifier(**model_parameters(config))
    model.fit(xfit, yfit, eval_set=[(xvalid, yvalid)], eval_names=['validation'],
              eval_metric='auc', callbacks=[
                  lgb.early_stopping(config.early_stopping, first_metric_only=True, verbose=True),
                  lgb.log_evaluation(config.log_period),
              ])
    return model
