import tempfile
import unittest
from pathlib import Path

import numpy as np

from s6e10.submission_rank_blend import checked_scores, equal_rank_mean, sha


class SubmissionRankBlendTests(unittest.TestCase):
    def test_ties_and_different_scales(self):
        actual = equal_rank_mean([[.1, .1, .9], [.9, .4, .1]])
        np.testing.assert_allclose(actual, [7/12, 5/12, .5], atol=1e-15, rtol=0)
        np.testing.assert_array_equal(equal_rank_mean([[1., 2., 3.]]), equal_rank_mean([[10., 20., 30.]]))

    def test_hash_and_ordered_ids_are_required(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'input.csv'
            p.write_text('id,satisfaction\n2,0.2\n1,0.8\n')
            with self.assertRaisesRegex(ValueError, 'ordered IDs'):
                checked_scores(p, sha(p), np.array([1, 2]))
            with self.assertRaisesRegex(ValueError, 'hash'):
                checked_scores(p, 'wrong', np.array([2, 1]))
            np.testing.assert_array_equal(checked_scores(p, sha(p), np.array([2, 1])), [.2, .8])

    def test_missing_and_duplicate_rows_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d)/'input.csv'
            for raw in ('id,satisfaction\n1,NaN\n2,0.4\n', 'id,satisfaction\n1,0.2\n1,0.4\n'):
                p.write_text(raw)
                with self.assertRaises(ValueError):
                    checked_scores(p, sha(p), np.array([1, 2]))
