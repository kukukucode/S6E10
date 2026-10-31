"""Byte-preserving Kaggle-local packaging of already audited submission CSVs."""
import hashlib
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd


def fingerprint(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def source_fingerprint():
    return hashlib.sha256(Path(__file__).read_text(encoding='utf8').replace('\r\n','\n').encode()).hexdigest()


def publish(sample_path,input_root,output,plan):
    if plan['source_sha256']!=source_fingerprint() or not 1<=len(plan['targets'])<=10:
        raise ValueError('Frozen packaging plan differs')
    sample_path,input_root,output=Path(sample_path),Path(input_root).resolve(),Path(output).resolve()
    if input_root==output or input_root in output.parents or output in input_root.parents:
        raise ValueError('Packaging input/output overlap')
    if fingerprint(sample_path)!=plan['sample_sha256']:raise ValueError('Sample hash differs')
    sample=pd.read_csv(sample_path)
    if list(sample)!=['id','satisfaction'] or not sample.id.is_unique or sample.id.isna().any():raise ValueError('Invalid sample IDs')
    checked=[];names=set()
    for target in plan['targets']:
        name=target['output_file']
        if not re.fullmatch(r'[A-Za-z0-9_.-]+\.csv',name) or name in names:raise ValueError('Unsafe/duplicate output name')
        names.add(name)
        for key in ('source_file','anchor_file'):
            if Path(target[key]).name!=target[key] or target[key] in ('.','..'):raise ValueError('Unsafe source filename')
        sources=[p for p in input_root.rglob(target['source_file']) if p.parent.name==target['experiment']]
        if len(sources)!=1:raise ValueError('Expected one immutable saved-output source')
        source=sources[0]
        if fingerprint(source.parent/target['anchor_file'])!=target['anchor_sha256']:raise ValueError('Audited source anchor differs')
        if fingerprint(source)!=target['sha256']:raise ValueError('Audited CSV hash differs')
        frame=pd.read_csv(source)
        if list(frame)!=['id','satisfaction'] or not frame.id.equals(sample.id) or len(frame)!=target['rows']:
            raise ValueError('CSV schema/IDs/order differ')
        prediction=frame.satisfaction.to_numpy(np.float64)
        if not np.isfinite(prediction).all() or ((prediction<0)|(prediction>1)).any():raise ValueError('Invalid CSV probabilities')
        if (output/name).exists():raise ValueError('Existing packaged CSV; no overwrite/resume')
        checked.append((source,target))
    output.mkdir(parents=True,exist_ok=True)
    if (output/'package_complete.json').exists():raise ValueError('Existing complete package')
    # Verify every input before the first copy; copy bytes without reserializing.
    for source,target in checked:
        destination=output/target['output_file'];shutil.copyfile(source,destination)
        if fingerprint(destination)!=target['sha256']:raise ValueError('Copied bytes differ')
    result=dict(status='audited_csv_package_complete',copied_files=len(checked),targets=plan['targets'],
                model_fits=0,predictions_modified=False,submission_performed=False,sealed_evaluated=False,
                final_pair_changed=False,note='Kaggle-local copy only; all source audit anchors, CSV hashes, IDs and probabilities checked. No model artifacts downloaded.')
    (output/'package_complete.json').write_text(json.dumps(result,indent=2)+'\n',encoding='utf8')
    return result
