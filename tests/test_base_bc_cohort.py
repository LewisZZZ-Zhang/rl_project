"""Protect queued training from pidfd portability failures and accidental restarts."""

import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
import run_base_bc_cohort as cohort


class CohortWaitingTests(unittest.TestCase):
    def test_no_pidfd_waits_thirty_minutes(self):
        with patch.object(cohort.os, 'pidfd_open', None, create=True), patch.object(cohort.time, 'sleep') as sleep:
            cohort.wait_exit([1234])
        sleep.assert_called_once_with(1800)

    def test_adopted_live_run_is_never_declared_finished(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(cohort, 'alive', return_value=True):
            run=cohort.AdoptedRun(1234,Path(folder))
            self.assertIsNone(run.poll())

    def test_missing_process_needs_completed_result(self):
        with tempfile.TemporaryDirectory() as folder, patch.object(cohort, 'alive', return_value=False):
            run=cohort.AdoptedRun(1234,Path(folder))
            self.assertEqual(run.poll(),1)
            (Path(folder)/'result.json').write_text(json.dumps({'complete':True}))
            self.assertEqual(run.poll(),0)


if __name__=='__main__':
    unittest.main()
