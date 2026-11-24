"""Single-factor ablation: value loss cannot change shared actor representations."""
from stable_baselines3.common.policies import MultiInputActorCriticPolicy
from stable_baselines3.common.torch_layers import MlpExtractor


class CriticDetachedMlpExtractor(MlpExtractor):
    def forward_critic(self,features):
        return self.value_net(features.detach())


class CriticDetachedPolicy(MultiInputActorCriticPolicy):
    def _build_mlp_extractor(self):
        self.mlp_extractor=CriticDetachedMlpExtractor(self.features_dim,net_arch=self.net_arch,
            activation_fn=self.activation_fn,device=self.device)
