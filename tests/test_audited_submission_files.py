import json
import tempfile
import unittest
from pathlib import Path

import pandas as pd

from s6e10 import audited_submission_files as m


def fixture(root):
    inputs=root/'inputs';source=inputs/'producer';source.mkdir(parents=True)
    sample=inputs/'sample_submission.csv';pd.DataFrame({'id':[10,20,30],'satisfaction':[.5]*3}).to_csv(sample,index=False)
    (source/'summary.json').write_text('{"status":"audited"}',encoding='utf8')
    targets=[]
    for i in range(2):
        p=source/f'submission{i}.csv';pd.DataFrame({'id':[10,20,30],'satisfaction':[.2,.3,.4]}).to_csv(p,index=False)
        targets.append(dict(experiment='producer',source_file=p.name,anchor_file='summary.json',
            anchor_sha256=m.fingerprint(source/'summary.json'),sha256=m.fingerprint(p),rows=3,output_file=f'stage_test{i}.csv'))
    return sample,inputs,dict(source_sha256=m.source_fingerprint(),sample_sha256=m.fingerprint(sample),targets=targets)


class PackagingTests(unittest.TestCase):
    def test_byte_preserving_copy_and_complete_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);sample,inputs,plan=fixture(root);out=root/'out'
            result=m.publish(sample,inputs,out,plan)
            self.assertEqual(result['copied_files'],2);self.assertEqual(result['model_fits'],0)
            for t in plan['targets']:self.assertEqual((out/t['output_file']).read_bytes(),(inputs/'producer'/t['source_file']).read_bytes())
            with self.assertRaisesRegex(ValueError,'Existing packaged'):m.publish(sample,inputs,out,plan)

    def test_corrupt_second_file_stops_before_any_copy(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);sample,inputs,plan=fixture(root)
            (inputs/'producer/submission1.csv').write_bytes(b'wrong')
            with self.assertRaisesRegex(ValueError,'CSV hash differs'):m.publish(sample,inputs,root/'out',plan)
            self.assertFalse((root/'out/stage_test0.csv').exists())

    def test_wrong_order_even_with_matching_hash_and_wrong_audit_anchor(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp);sample,inputs,plan=fixture(root);p=inputs/'producer/submission0.csv'
            frame=pd.read_csv(p).iloc[::-1];frame.to_csv(p,index=False);plan['targets'][0]['sha256']=m.fingerprint(p)
            with self.assertRaisesRegex(ValueError,'IDs/order differ'):m.publish(sample,inputs,root/'out',plan)
            (inputs/'producer/summary.json').write_text('changed',encoding='utf8')
            with self.assertRaisesRegex(ValueError,'anchor differs'):m.publish(sample,inputs,root/'out',plan)
