"""Guard the formal comparison against silent protocol and data-split changes."""
import copy
import json
from pathlib import Path
import unittest
from ppo_report.formal import validate_config,evaluation_groups

ROOT=Path(__file__).resolve().parents[1]/'provenance'


class FormalTests(unittest.TestCase):
    """Verify independent run definitions and meaningful invalid configurations."""
    def test_all_frozen_runs(self):
        """All six conditions use five paired seeds and fixed post-update checkpoints."""
        queue=json.loads((ROOT/'configs/formal/queue.json').read_text())
        self.assertEqual(len(queue['runs']),30)
        for item in queue['runs']:validate_config(json.loads((ROOT/item['config']).read_text()),ROOT)

    def test_reject_protocol_changes(self):
        """A mislabeled repeat, changed reward or held-out training pool must fail."""
        base=json.loads((ROOT/'configs/formal/c_open_seed2201.json').read_text())
        for field,value in [('seed',1201),('time_cost',.001),('training_ids',list(range(50))),('evaluation_ids',list(range(30))),('resume_from','old/weights'),('total_timesteps',393216),('baseline',True),('reach_beta',0.)]:
            config=copy.deepcopy(base);config[field]=value
            with self.subTest(field=field),self.assertRaises(AssertionError):validate_config(config,ROOT)
        config=copy.deepcopy(base);config['ppo']['learning_rate']=1e-4
        with self.assertRaises(AssertionError):validate_config(config,ROOT)

    def test_strata(self):
        """Overall50 success cannot conceal a failure on all20 held-out starts."""
        rows=[dict(initial_state_id=i,success=i<30,return_value=float(i<30)) for i in range(50)]
        groups=evaluation_groups(rows)
        self.assertEqual(groups['train']['success_rate'],1.)
        self.assertEqual(groups['heldout']['success_rate'],0.)
        self.assertEqual(groups['all']['success_rate'],.6)
        self.assertEqual(groups['all']['episodes'],50)


if __name__=='__main__':unittest.main()
