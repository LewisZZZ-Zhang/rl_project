from dataclasses import dataclass
import numpy as np

@dataclass(frozen=True)
class DistanceInputs:
    variant:str='text'
    action_dim:int=32
    def __call__(self,data):
        if np.asarray(data['state']).shape!=(10,) or np.asarray(data['initial_eef_state']).shape!=(10,):raise ValueError('strict ten-feature continuous EEF schema required')
        result={'state':np.pad(data['state'],(0,self.action_dim-10)),
            'initial_eef_state':np.asarray(data['initial_eef_state'],np.float32),
            'image':{'base_0_rgb':data['image'],'left_wrist_0_rgb':data['wrist_image'],'right_wrist_0_rgb':np.zeros_like(data['image'])},
            'image_mask':{'base_0_rgb':np.True_,'left_wrist_0_rgb':np.True_,'right_wrist_0_rgb':np.False_},'prompt':data['prompt']}
        if self.variant!='text':result['goal_distance_m']=np.asarray(data['goal_distance_m'],np.float32)
        if self.variant in ('history','goalhistory'):
            if np.asarray(data['eef_history']).shape!=(10,10):raise ValueError('expected ten measured EEF frames')
            result['eef_history']=data['eef_history'];result['eef_history_mask']=data['eef_history_mask']
        if 'actions' in data:
            action=np.asarray(data['actions'])
            if action.ndim!=2 or action.shape[1]!=7:raise ValueError('only seven pose/gripper labels permitted')
            result['actions']=np.pad(action,((0,0),(0,self.action_dim-7)))
            mask=np.zeros((len(action),self.action_dim),bool);mask[:,:7]=np.asarray(data['action_valid_mask'])[:,None]
            result['action_loss_mask']=mask
        return result

@dataclass(frozen=True)
class DistanceOutputs:
    def __call__(self,data):return {'actions':np.asarray(data['actions'])[...,:7]}
