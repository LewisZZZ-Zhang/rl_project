"""Reject accidental changes while admitting the two registered extreme clips."""
import copy
import json
from pathlib import Path
import unittest
from ppo_report.formal import validate_config,file_sha256

ROOT=Path(__file__).resolve().parents[1]/'provenance'


class ExtremeTests(unittest.TestCase):
    """Compare every new run to its original paired A configuration."""
    def test_exact_controlled_extension(self):
        """Only clip and identifying/protocol metadata may differ from original A."""
        queue=json.loads((ROOT/'configs/formal_extreme/queue.json').read_text())
        self.assertEqual(len(queue['runs']),20)
        self.assertEqual(queue['protocol_sha256'],file_sha256(ROOT/'configs/formal_extreme/protocol.json'))
        for item in queue['runs']:
            cfg=json.loads((ROOT/item['config']).read_text());validate_config(cfg,ROOT)
            self.assertEqual(file_sha256(ROOT/item['config']),item['config_sha256'])
            self.assertEqual(cfg['ppo']['clip_range'],{'Z':.01,'D':1.0}[cfg['group']])
            base=json.loads((ROOT/f"configs/formal/a_{cfg['task']}_seed{cfg['seed']}.json").read_text())
            normalized=copy.deepcopy(cfg)
            normalized.pop('protocol_path')
            for key in ['id','group','protocol_sha256']:normalized[key]=base[key]
            normalized['ppo']['clip_range']=base['ppo']['clip_range']
            self.assertEqual(normalized,base)

    def test_reject_wrong_protocol_and_tuning(self):
        """Prevent unregistered files, wrong clips, changed budgets, and extra optimization."""
        cfg=json.loads((ROOT/'configs/formal_extreme/z_open_seed2201.json').read_text())
        for key,value in [('protocol_path','../../tmp/protocol.json'),('protocol_path','configs/formal/protocol.json'),('total_timesteps',1572864),('group','A'),('evaluation_ids',list(range(30)))]:
            bad=copy.deepcopy(cfg);bad[key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):validate_config(bad,ROOT)
        for key,value in [('clip_range',.02),('n_epochs',5),('target_kl',.03)]:
            bad=copy.deepcopy(cfg);bad['ppo'][key]=value
            with self.subTest(key=key),self.assertRaises(AssertionError):validate_config(bad,ROOT)


if __name__=='__main__':unittest.main()
