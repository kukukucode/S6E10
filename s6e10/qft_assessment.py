"""One fresh QFT fit and fixed10% historical-H comparison; no final fitting.

Reuses Stage73's audited architecture/fit-only transforms unchanged. This is a
single-model exploratory assessment, not evaluation of a five-member deployment.
"""
import gc
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from . import qft_pilot as core
from .artifacts import write_json, write_npz
from .audit import fingerprint
from .data import load_data

EXPERIMENT = 'gpu_qft_single_fit_historical_assessment_v1'
MODULES = (*core.MODULES, 'qft_assessment.py')
DEPENDENCIES = core.DEPENDENCIES
RECIPE = dict(core.RECIPE, fit_rows='entire_pool', query_rows='entire_historical_h',
              budget_seconds=7200)
WEIGHT = .1
REPLAY_ATOL = 1e-5
BASELINE_NPZ_SHA = '1e22fc826d82efa59cdf8a94e02cc3b019eadd01c7ac214a53eea5821f7acd9c'
BASELINE_H_SHA = 'e90845165f40514c3ca4c95c59ceacccc117afc57a43a80d8c124ee48c0c1100'
NOTE = ('One fresh random-init QFT model on the entire447766-row fit pool; '
        'RTD3 then supervised2 epochs, same Stage73 architecture and optimizer '
        'recipe apart from training size and7200s budget. Fit-only preprocessing '
        'and RTD donors; historicalH111942 and sealed139927 excluded from all '
        'fitting. No pilot checkpoint, original data, auxiliary model or TE. '
        'No epoch/weight/seed search or early stopping. Fixed Stage59prob90% '
        '+single-QFTprob10% is the primary comparison; raw QFT AUC descriptive. '
        'Score historicalH only after checkpoint strict load and fullH '
        'same-device replay at1e-5/rtol0 pass. Reused H is exploratory, not '
        'independent validation. This does not evaluate five-model averaging '
        'or a final submission procedure. No test prediction, final fits, '
        'CSV, Public access, automatic adoption or final-slot changes. '
        'CUDA0 FP16 only; OOM/nonfinite/budget/partial/replay failure stops '
        'without fallback or implicit resume. User executes training.')


def source_fingerprint():
    h = hashlib.sha256()
    for name in MODULES:
        h.update(name.encode())
        h.update(Path(__file__).with_name(name).read_text(encoding='utf-8').replace('\r\n', '\n').encode())
    return h.hexdigest()


def layout(y):
    rows = np.arange(len(y))
    dev, sealed = train_test_split(rows, test_size=.2, random_state=3407, stratify=np.asarray(y))
    dev = np.sort(dev)
    pool, h = train_test_split(dev, test_size=.2, random_state=104734, stratify=np.asarray(y)[dev])
    split = dict(fit=np.sort(pool), historical_h=np.sort(h), sealed=np.sort(sealed))
    if any(np.intersect1d(a, b).size for i, a in enumerate(split.values())
           for j, b in enumerate(split.values()) if i < j):
        raise ValueError('Held rows entered fit pool')
    return split


def probability(a, rows):
    a = np.asarray(a)
    if a.shape != (rows,) or not np.isfinite(a).all() or ((a < 0) | (a > 1)).any():
        raise ValueError('Invalid complete probability vector')
    return a


def find_baseline(root='/kaggle/input'):
    matches = [p for p in Path(root).rglob('predictions.npz')
               if p.parent.name == 's6e10_integrated_source_probability_cat_crosses_v1'
               and fingerprint(p) == BASELINE_NPZ_SHA]
    if len(matches) != 1:
        raise FileNotFoundError('Attach Stage69 saved Output/script359790676 with the audited Stage59 controls; expected one exact match')
    return matches[0]


def baseline(path, h):
    if fingerprint(path) != BASELINE_NPZ_SHA:
        raise ValueError('Stage59 control artifact hash differs')
    with np.load(path, allow_pickle=False) as a:
        if not np.array_equal(a['selection_indices'], h):
            raise ValueError('Historical H order differs')
        pred = probability(a['calibration_control'].copy(), len(h))
    if core.ah(pred) != BASELINE_H_SHA:
        raise ValueError('Stage59 control prediction hash differs')
    return pred


def validate_plan(plan):
    if (plan['experiment'] != EXPERIMENT or plan['source_sha256'] != source_fingerprint()
            or plan['recipe'] != RECIPE or plan['dependencies'] != DEPENDENCIES
            or plan['qft_weight'] != WEIGHT or plan['replay_atol'] != REPLAY_ATOL
            or plan['baseline_npz_sha256'] != BASELINE_NPZ_SHA
            or plan['baseline_h_sha256'] != BASELINE_H_SHA):
        raise ValueError('Frozen74 plan/source/recipe differs')


def train_pipeline(encoded, fit_y, state, output, *, test_only_cpu=False):
    # An explicit Stage74 loop avoids changing Stage73's frozen recipe/globals.
    torch, device, versions = core.preflight(test_only_cpu)
    if not np.isin(fit_y, [0, 1]).all():
        raise ValueError('Binary fit labels required')
    model = core.make_model(state, tiny=test_only_cpu).to(device)
    write_json(output/'backbone_config.json', model.backbone.config.to_dict())
    tensors = {k: torch.from_numpy(v) for k, v in encoded.items()}
    labels = torch.tensor(np.asarray(fit_y).copy(), dtype=torch.float32)
    generator = torch.Generator().manual_seed(RECIPE['seed'])
    begin, history, updates = time.perf_counter(), [], 0
    if not test_only_cpu:
        torch.cuda.reset_peak_memory_stats()
    for phase, epochs in [('rtd', RECIPE['rtd_epochs']), ('supervised', RECIPE['supervised_epochs'])]:
        backbone = list(model.backbone.parameters())
        backbone_ids = {id(v) for v in backbone}
        adapter = [v for v in model.parameters() if id(v) not in backbone_ids]
        optimizer = torch.optim.AdamW([
            dict(params=backbone, lr=RECIPE['backbone_lr']),
            dict(params=adapter, lr=RECIPE['adapter_lr'])], weight_decay=RECIPE['weight_decay'])
        scaler = torch.amp.GradScaler('cuda', enabled=not test_only_cpu,
            init_scale=RECIPE['initial_loss_scale'], growth_interval=1000000)
        effective = RECIPE['micro_batch']*RECIPE['accumulation']
        steps, step = epochs*math.ceil(len(labels)/effective), 0
        warmup = max(1, math.ceil(steps*RECIPE['warmup_fraction']))
        model.train()
        for epoch in range(epochs):
            total_loss, seen = 0., 0
            for window in torch.randperm(len(labels), generator=generator).split(effective):
                factor = min((step+1)/warmup, max(0., (steps-step)/max(1, steps-warmup)))
                for group, lr in zip(optimizer.param_groups, [RECIPE['backbone_lr'], RECIPE['adapter_lr']]):
                    group['lr'] = lr*factor
                optimizer.zero_grad(set_to_none=True)
                for indices in window.split(RECIPE['micro_batch']):
                    if time.perf_counter()-begin > RECIPE['budget_seconds']:
                        raise RuntimeError('Training resource budget exhausted; partial output cannot resume')
                    batch = {k: v[indices].to(device) for k, v in tensors.items()}
                    if phase == 'rtd':
                        donors = torch.randint(len(labels), batch['codes'].shape, generator=generator)
                        cols = torch.arange(21)[None].expand_as(donors)
                        donor = {k: v[donors, cols].to(device) for k, v in tensors.items()}
                        mask = (torch.rand(batch['codes'].shape, generator=generator)
                                < RECIPE['replacement_probability']).to(device)
                        batch, target = core.corrupt(batch, donor, mask)
                    else:
                        target = labels[indices].to(device)
                    with torch.autocast(device_type='cuda', dtype=torch.float16, enabled=not test_only_cpu):
                        logits = model(**batch, phase=phase)
                    loss = torch.nn.functional.binary_cross_entropy_with_logits(logits.float(), target.float())
                    if not torch.isfinite(loss):
                        raise ValueError('Nonfinite loss')
                    scaler.scale(loss*len(indices)/len(window)).backward()
                    total_loss += float(loss.detach())*len(indices)
                    seen += len(indices)
                scaler.unscale_(optimizer)
                norm = torch.nn.utils.clip_grad_norm_(model.parameters(), RECIPE['clip_norm'])
                if not torch.isfinite(norm):
                    raise ValueError('Nonfinite gradients; no precision fallback')
                scaler.step(optimizer)
                scaler.update()
                step += 1
                updates += 1
            if not test_only_cpu:
                torch.cuda.synchronize()
            item = dict(phase=phase, epoch=epoch+1, fit_loss=total_loss/seen,
                        seconds=time.perf_counter()-begin, updates=updates)
            history.append(item)
            write_json(output/'progress.json', dict(status='training', history=history))
            print(f'QFT74 {phase} {epoch+1}/{epochs}: loss={item["fit_loss"]:.6f}, {item["seconds"]:.1f}s', flush=True)
        del optimizer, scaler
        gc.collect()
    if not test_only_cpu:
        torch.cuda.synchronize()
    return model, dict(history=history, fit_seconds=time.perf_counter()-begin,
        updates=updates, parameter_count=sum(v.numel() for v in model.parameters()),
        versions=versions, device=device,
        peak_allocated_bytes=None if test_only_cpu else torch.cuda.max_memory_allocated(),
        peak_reserved_bytes=None if test_only_cpu else torch.cuda.max_memory_reserved())


def run(data, baseline_path, output, plan, *, test_only_cpu=False, fixture_baseline=None):
    output, data = Path(output).resolve(), Path(data).resolve()
    if output == data or data in output.parents or output in data.parents:
        raise ValueError('Data/output overlap')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Existing/partial output; no implicit training or resume')
    validate_plan(plan)
    train, _, _, y, hashes = load_data(data)
    if hashes != plan['input_sha256']:
        raise ValueError('Input hashes differ')
    if ((test_only_cpu and len(train) > 1000)
            or (fixture_baseline is not None and not test_only_cpu)):
        raise ValueError('CPU/fixture boundary exceeded')
    split = layout(y)
    if {k: core.ah(v) for k, v in split.items()} != plan['split_sha256']:
        raise ValueError('Frozen74 split hashes differ')
    fit, h = split['fit'], split['historical_h']
    bh = baseline(baseline_path, h) if fixture_baseline is None else probability(fixture_baseline, len(h))
    # Validate the control before any model construction; no H metric is read.
    torch, device, versions = core.preflight(test_only_cpu)
    state = core.fit_preprocessor(train.iloc[fit])
    output.mkdir(parents=True, exist_ok=True)
    manifest = dict(experiment=EXPERIMENT+('_cpu_fixture' if test_only_cpu else ''),
        plan=plan, source_sha256=source_fingerprint(), versions=versions, device=device,
        device_name='cpu_fixture' if test_only_cpu else torch.cuda.get_device_name(0), note=NOTE,
        input_sha256=hashes, split_sha256={k: core.ah(v) for k, v in split.items()},
        fit_ids_sha256=core.ah(train.id.iloc[fit]), fit_y_sha256=core.ah(y.iloc[fit]),
        h_ids_sha256=core.ah(train.id.iloc[h]), baseline_h_sha256=core.ah(bh),
        h_y_sha256=core.ah(y.iloc[h]),
        fixture_control=fixture_baseline is not None)
    write_json(output/'manifest.json', manifest)
    write_json(output/'preprocessing.json', state)
    write_npz(output/'split.npz', **split, fit_ids=train.id.iloc[fit], h_ids=train.id.iloc[h])
    started = time.perf_counter()
    try:
        model, metrics = train_pipeline(core.transform(train.iloc[fit], state), y.iloc[fit],
                                       state, output, test_only_cpu=test_only_cpu)
        expected = [('rtd', i+1) for i in range(RECIPE['rtd_epochs'])]
        expected += [('supervised', i+1) for i in range(RECIPE['supervised_epochs'])]
        if [(v['phase'], v['epoch']) for v in metrics['history']] != expected:
            raise ValueError('Incomplete training history')
        query = core.transform(train.iloc[h], state)
        pred, seconds = core.predict(model, query, test_only_cpu)
        checkpoint = output/'assessment_model.pt'
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, checkpoint)
        del model
        gc.collect()
        if not test_only_cpu:
            torch.cuda.empty_cache()
        restored = core.make_model(state, tiny=test_only_cpu)
        restored.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True), strict=True)
        restored.to(device)
        replay, replay_seconds = core.predict(restored, query, test_only_cpu)
        pred, replay = probability(pred, len(h)), probability(replay, len(h))
        if not np.allclose(pred, replay, atol=REPLAY_ATOL, rtol=0):
            raise ValueError('Same-device replay differs; no scores')
        blend = probability((1-WEIGHT)*bh+WEIGHT*pred.astype(np.float64), len(h))
        write_npz(output/'predictions.npz', qft_prediction=pred, replay=replay,
                  baseline_h=bh, fixed10pct=blend, h_indices=h, h_ids=train.id.iloc[h])
        # H labels enter only this reporting step, after every fixed fit/replay.
        scores = {name: float(roc_auc_score(y.iloc[h], value))
                  for name, value in [('baseline59', bh), ('qft_single', pred), ('fixed10pct', blend)]}
        scores['delta'] = scores['fixed10pct']-scores['baseline59']
        metrics.update(inference_seconds=seconds, replay_seconds=replay_seconds,
                       replay_max_absolute_error=float(np.abs(pred-replay).max()))
        write_json(output/'progress.json', dict(status='complete', history=metrics['history']))
        summary = dict(status='complete', fit_count=1, fit_rows=len(fit), historical_h_rows=len(h),
            source_sha256=source_fingerprint(), historical_h_auc=scores, qft_weight=WEIGHT,
            metrics=metrics, independent_validation=False, five_model_deployment_evaluated=False,
            submission_written=False, sealed_evaluated=False, final_pair_changed=False,
            automatic_adoption=False, public_access_count=0, note=NOTE,
            pipeline_seconds=time.perf_counter()-started,
            artifact_sha256={f.name: fingerprint(f) for f in output.iterdir()})
        write_json(output/'assessment_summary.json', summary)
        return summary
    except Exception as exc:
        write_json(output/'failure.json', dict(status='failed', error_type=type(exc).__name__,
            message=str(exc), source_sha256=source_fingerprint(), no_implicit_resume=True))
        raise
