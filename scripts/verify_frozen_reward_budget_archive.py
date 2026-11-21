"""Revalidate the actual M20 engineering archive without rerunning training or rendering."""
import json
from rl_project.frozen_bc_inputs import read
from rl_project.frozen_reward_budget_gate import FORMAL,validate_engineering_evidence


def main():
    """Run all positive archive, model, prefix, media and parent-lineage checks."""
    result=validate_engineering_evidence(read(FORMAL))
    print(json.dumps(dict(result,archive_reused=True,ppo_transitions_added=0,gradient_updates_added=0)))


if __name__=='__main__':main()
