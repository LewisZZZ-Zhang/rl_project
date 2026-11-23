"""Matched fresh Pi0 recipe; all four arms share pose loss and base weights."""
import dataclasses
from pathlib import Path
from openpi.training.config import DataConfigFactory,DataConfig,ModelTransformFactory,get_config
from openpi.models.pi0_distance import Pi0DistanceConfig
from openpi import transforms
from openpi.shared import normalize
from forcevla_distance.transforms import DistanceInputs,DistanceOutputs

@dataclasses.dataclass(frozen=True)
class DistanceDataConfig(DataConfigFactory):
    repo_id:str='forcevla_distance_v1'
    root:str='data/distance_v1'
    stats_dir:str='assets/distance_v1'
    variant:str='text'
    def create(self,assets_dirs,model_config):
        path=Path(self.stats_dir)/'distance'/'norm_stats.json'
        return DataConfig(repo_id=self.repo_id,asset_id='distance',norm_stats=normalize.load(path.parent) if path.exists() else None,
            distance_root=self.root,distance_stats_path=str(path),distance_variant=self.variant,
            data_transforms=transforms.Group(inputs=[DistanceInputs(self.variant,model_config.action_dim)],outputs=[DistanceOutputs()]),
            model_transforms=ModelTransformFactory()(model_config))

@dataclasses.dataclass(frozen=True)
class DistanceWeightLoader:
    params_path:str='gs://openpi-assets/checkpoints/pi0_base/params'
    def load(self,params):
        import numpy as np
        from openpi.models import model
        from openpi.shared import download
        from openpi.training.weight_loaders import _merge_params
        loaded=model.restore_params(download.maybe_download(self.params_path),restore_type=np.ndarray)
        return _merge_params(loaded,params,missing_regex=r'.*lora.*|distance_.*/.*')

def distance_config(variant):
    model=Pi0DistanceConfig(variant=variant,action_horizon=32,paligemma_variant='gemma_2b_lora',action_expert_variant='gemma_300m_lora')
    base=get_config('pour_v2_favla_lora')
    return dataclasses.replace(base,name=f'distance_{variant}_lora',project_name='forcevla-distance',model=model,
        data=DistanceDataConfig(variant=variant),weight_loader=DistanceWeightLoader(),gradient_accumulation_steps=1,
        keep_period=None,policy_metadata={'task':'distance_v1','variant':variant,'physical_action_dim':7,'eef_history_frames':10 if variant in ('history','goalhistory') else 0,'action_frame':'world_delta_xyz_world_rotvec_gripper'},freeze_filter=model.get_freeze_filter(),num_train_steps=30000,batch_size=8,seed=42)
