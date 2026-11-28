"""Check the entire 30-ID evaluation path at four steps, never a research score."""
import json
import pickle
import torch
from stable_baselines3 import PPO
from ppo_report.run import evaluate, write
from ppo_report.vision import FrozenResNet


def main():
    """Load only disposable resource-probe weights and verify frozen evaluation."""
    torch.set_num_threads(1)
    config=json.load(open('configs/preliminary/resource512.json'))
    config['horizon']=4
    model=PPO.load('outputs/resource512_v1/step8192/model.zip',device='cuda')
    with open('outputs/resource512_v1/step8192/normalization.pkl','rb') as stream:
        norm=pickle.load(stream)
    result=evaluate(model,norm,FrozenResNet(),config,'outputs/resource512_v1/engineering_eval_horizon4')
    assert [x['initial_state_id'] for x in result['episodes']]==list(range(30))
    assert result['frozen_policy_verified'] and result['frozen_normalization_verified']
    write('.runtime/evaluation_check.json',{'passed':True,'episodes':30,'horizon':4,
        'scope':'engineering only; not comparable to 400-step research evaluation',
        'frozen_policy_verified':True,'frozen_normalization_verified':True,
        'video_count':30,'ids':list(range(30))})
    print('Evaluation pipeline passed (engineering horizon4, not research performance)')


if __name__=='__main__':main()
