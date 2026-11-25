"""PPO actor regularization toward the frozen official-demo BC policy, without demonstration replay."""
import hashlib
import inspect
import json
from pathlib import Path
import random
import numpy as np
import torch as th
from stable_baselines3 import PPO
from rl_project.frozen_bc_inputs import sha
from rl_project.ppo_aux_bc import AuxiliaryBCPPO,UPSTREAM_TRAIN_SHA256,require

def gaussian_reference_kl(policy,reference,observations):
    """KL of current to fixed reference before environment action clipping, summed over action dimensions."""
    current=policy.get_distribution(observations).distribution
    with th.no_grad():fixed=reference.get_distribution(observations).distribution
    require(isinstance(current,th.distributions.Normal) and isinstance(fixed,th.distributions.Normal),'Gaussian policies required')
    return th.distributions.kl_divergence(current,fixed).sum(-1).mean()

class FrozenReferenceKL:
    def __init__(self,checkpoint,device,log_path):
        self.checkpoint=Path(checkpoint).resolve();self.digest=sha(self.checkpoint)
        python_rng=random.getstate();numpy_rng=np.random.get_state()
        devices=[th.cuda.current_device()] if th.device(device).type=='cuda' else []
        # PPO.load seeds global RNGs and initializes modules. Preserve all training streams.
        try:
            with th.random.fork_rng(devices=devices):
                self.reference=PPO.load(self.checkpoint,device=device).policy
        finally:random.setstate(python_rng);np.random.set_state(numpy_rng)
        self.reference.set_training_mode(False);self.reference.requires_grad_(False)
        self.initial={k:v.detach().cpu().clone() for k,v in self.reference.state_dict().items()}
        self.steps=0;self.exposures=0;self.pending=None;self.log=Path(log_path).open('x')

    def loss(self,policy,observations):
        require(self.pending is None,'Unrecorded reference KL minibatch')
        require(set(observations)=={'state','agentview','wrist'},'Unexpected observation keys')
        require(observations['state'].shape[1:]==(8,),'8-D normalized robot observation required')
        require(all(observations[k].shape[1:]==(3072,) for k in ['agentview','wrist']),'Frozen RL pooled features required')
        require(not self.reference.training,'Reference must remain in eval mode')
        loss=gaussian_reference_kl(policy,self.reference,observations)
        require(bool(th.isfinite(loss)) and float(loss.detach())>=-1e-6,'Invalid reference KL')
        self.pending=len(observations['state'])
        return loss

    def record_step(self,loss,coefficient,timesteps):
        require(self.pending is not None,'Reference KL loss missing')
        self.steps+=1;self.exposures+=self.pending
        self.log.write(json.dumps(dict(optimizer_step=self.steps,ppo_timesteps=int(timesteps),batch_size=self.pending,
            reference_kl_before_update=float(loss.detach()),weighted_reference_kl=float(coefficient*loss.detach()),coefficient=float(coefficient)))+'\n')
        self.log.flush();self.pending=None

    def accounting(self):
        return dict(reference_minibatches=self.steps,rollout_observation_exposures=self.exposures,extra_demonstration_samples=0,
            separate_optimizer_steps=0,reference_checkpoint_sha256=self.digest,reference='Frozen official45-demo BC; current-to-reference Gaussian KL')

    def close(self):
        self.log.close()
        unchanged=sha(self.checkpoint)==self.digest and all(th.equal(value.detach().cpu(),self.initial[key]) for key,value in self.reference.state_dict().items())
        require(unchanged and all(p.grad is None and not p.requires_grad for p in self.reference.parameters()),'Reference policy changed')
        return dict(**self.accounting(),reference_unchanged=True,reference_gradients_absent=True)

class ReferenceKLPPO(AuxiliaryBCPPO):
    """Reuse the audited auxiliary-loss insertion after PPO local-KL stopping, before gradient clipping."""
    def configure_reference(self,coefficient,checkpoint=None,log_path=None):
        require(coefficient in (0.,.1),'This preregistered diagnostic permits zero gate or fixed0.1')
        require(self.num_timesteps==self._n_updates==0 and not self.policy.optimizer.state,'Untouched official BC initializer required')
        require(hashlib.sha256(inspect.getsource(PPO.train).encode()).hexdigest()==UPSTREAM_TRAIN_SHA256,'Installed upstream PPO.train changed')
        self.bc_coefficient=float(coefficient)
        self.bc_accounting=dict(reference_minibatches=0,rollout_observation_exposures=0,extra_demonstration_samples=0,separate_optimizer_steps=0)
        if coefficient>0:
            require(checkpoint is not None and log_path is not None,'Reference checkpoint/log required')
            self._bc_stream=FrozenReferenceKL(checkpoint,self.device,log_path)
            require(set(self.policy.state_dict())==set(self._bc_stream.reference.state_dict()),'Initializer structures differ')
            require(all(th.equal(value,self._bc_stream.reference.state_dict()[key]) for key,value in self.policy.state_dict().items()),'Reference is not the exact initializer')
            self.bc_accounting=self._bc_stream.accounting()
        else:
            require(checkpoint is None and log_path is None,'Zero gate must not load reference or demonstrations')

    def close_reference(self):
        if self.bc_coefficient==0:return dict(**self.bc_accounting,reference_loaded=False)
        return self._bc_stream.close()
