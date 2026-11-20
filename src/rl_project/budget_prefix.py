"""Capture an auxiliary-PPO post-update prefix without evaluating or consuming RNG."""
import copy
import json
import random
import shutil
from pathlib import Path
import numpy as np
import torch
from rl_project.ppo_aux_bc import AuxiliaryBCPPO
from rl_project.bc_lr_train import digest, require
from rl_project.bc_initialize import tensor_hash


def exact(a,b):
    if isinstance(a,torch.Tensor):return isinstance(b,torch.Tensor) and torch.equal(a.detach().cpu(),b.detach().cpu())
    if isinstance(a,np.ndarray):return isinstance(b,np.ndarray) and np.array_equal(a,b)
    if isinstance(a,dict):return isinstance(b,dict) and a.keys()==b.keys() and all(exact(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):return type(a)==type(b) and len(a)==len(b) and all(exact(x,y) for x,y in zip(a,b))
    return a==b


def rng_state():
    return dict(python=random.getstate(),numpy=np.random.get_state(),torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all())


class BudgetPrefixPPO(AuxiliaryBCPPO):
    def configure_boundary(self,step,norm,output):
        require(self.num_timesteps==0 and step>0 and step%(self.n_envs*self.n_steps)==0,'Invalid prefix boundary')
        self._boundary_step=step;self._boundary_norm=norm;self._boundary_output=Path(output)
        self._boundary_done=False

    def _excluded_save_params(self):
        return super()._excluded_save_params()+['_boundary_norm','_boundary_output']

    def train(self):
        super().train()
        if hasattr(self,'_boundary_step') and self.num_timesteps==self._boundary_step:
            require(not self._boundary_done,'Duplicate boundary capture')
            self._boundary_done=True
            before=rng_state();sampler=copy.deepcopy(self._bc_stream.rng.bit_generator.state)
            norm=self._boundary_norm;output=self._boundary_output
            count=float(norm.obs_rms['state'].count)
            destination=output/'post_update_prefix';destination.mkdir(exist_ok=False)
            self.save(destination/'latest_model');norm.save(destination/'latest_vecnormalize.pkl')
            for name in ['manifest.json','validation.csv','auxiliary_batches.jsonl',*[p.name for p in sorted(output.glob('train_*.monitor.csv'))]]:
                shutil.copy2(output/name,destination/name)
            require(exact(before,rng_state()) and exact(sampler,self._bc_stream.rng.bit_generator.state)
                    and float(norm.obs_rms['state'].count)==count,'Boundary capture changed RNG or normalization')
            info=dict(steps=self.num_timesteps,position='after PPO.train; before next rollout',
                sb3_epoch_counter=self._n_updates,policy_tensor_sha256=tensor_hash(self.policy.state_dict()),
                auxiliary_accounting=self.bc_accounting,normalization_count=count,
                rng_unchanged=True,demonstration_rng_unchanged=True,extra_simulator_steps=0,
                model_sha256=digest(destination/'latest_model.zip'),normalization_sha256=digest(destination/'latest_vecnormalize.pkl'),
                files_sha256={p.name:digest(p) for p in sorted(destination.iterdir()) if p.is_file()})
            (destination/'capture.json').write_text(json.dumps(info,indent=2)+'\n')
