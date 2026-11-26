import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

script = Path(__file__).resolve().parents[1] / "scripts/nova.py"
spec = importlib.util.spec_from_file_location("nova", script)
nova = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nova)

class ProtocolTests(unittest.TestCase):
    def test_constant_scores(self):
        np.testing.assert_array_equal(nova.z32(np.array([9,9],np.float32)),[0,0])

    def test_zero_weight_retains_author_order(self):
        ranks=np.array([2,1])
        np.testing.assert_array_equal(nova.fused_ranks(np.zeros(2),np.ones(2),ranks,weight=0),ranks)

    def test_fusion_and_ties(self):
        z=np.array([0.1,-0.1],np.float32)
        np.testing.assert_array_equal(nova.fused_ranks(z,[0,1],[1,2]),[2,1])
        np.testing.assert_array_equal(nova.fused_ranks(np.zeros(2),[1,1],[2,1]),[1,2])
        self.assertEqual(nova.calculate(np.array([1,0]),np.array([1,2])),[1,1,1,1])

    def test_alignment_restores_candidate_order(self):
        offsets=np.array([0,2,4])
        labels=np.array([1,0,0,1])
        ids=[(9,"u1",["A","B"]),(11,"u2",["C","D"])]
        def record(i,user,c,labels):
            return dict(impression_id=i,user_id=user,candidates=c,labels=labels,
                        ppl=[1.,2.], discriminative=[0.,0.],ranks=[2,1])
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/"scores.jsonl"
            a=record(11,"u2",["D","C"],[1,0])
            b=record(9,"u1",["B","A"],[0,1])
            path.write_text("\n".join(map(json.dumps,[a,b])),encoding="utf8")
            base,ranks=nova.aligned_neural_scores(path,ids,offsets,labels)
            np.testing.assert_array_equal(base,[1,-1,1,-1])
            np.testing.assert_array_equal(ranks,[1,2,1,2])
            a["labels"]=[0,1]
            path.write_text("\n".join(map(json.dumps,[a,b])),encoding="utf8")
            with self.assertRaisesRegex(ValueError,"Label mismatch"):
                nova.aligned_neural_scores(path,ids,offsets,labels)

    def test_day_forward_prior_and_cold_start(self):
        pack=dict(article=np.array([0,1,1,0]),y=np.array([1,0,1,0]),
                  coarse=np.array([0.,.1,.2,0.]),fine=np.zeros(4),
                  offset=np.array([0,2,4]),day=np.array([9,10]),ids=np.array([0,1]))
        f=nova.Features(pack,3)
        np.testing.assert_array_equal(f.y,[1,0])
        np.testing.assert_allclose(f.x[:,0],[10/21,11/21])
        np.testing.assert_array_equal(f.x[:,3],[1,1])

if __name__=="__main__":
    unittest.main()
