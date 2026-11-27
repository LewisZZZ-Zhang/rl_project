"""Reject shorter or repeated-subset evaluations before research publication."""

import unittest

from rl_project.evaluation_protocol import require_official50


def summary(ids):
    return dict(complete=True,planned_episodes=len(ids),completed_episodes=len(ids),successes=0,
                success_rate=0.,episodes=[dict(initial_state_id=i,repeat=0,success=False) for i in ids])


class Official50Tests(unittest.TestCase):
    def test_all_fifty_states_once(self):
        require_official50(summary(range(50)))

    def test_ten_is_not_a_research_evaluation(self):
        with self.assertRaises(ValueError):
            require_official50(summary(range(30,40)))

    def test_fifty_repeats_of_a_subset_do_not_count(self):
        with self.assertRaises(ValueError):
            require_official50(summary(list(range(40,50))*5))

    def test_incomplete_fifty_rejected(self):
        data=summary(range(50));data['complete']=False
        with self.assertRaises(ValueError):
            require_official50(data)


if __name__=='__main__':
    unittest.main()
