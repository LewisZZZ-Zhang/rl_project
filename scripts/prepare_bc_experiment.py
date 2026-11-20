"""Freeze BC-initialized PPO configs after dataset and source checks."""
import json
from rl_project.bc_train import derive_config
from rl_project.paths import ROOT

if __name__=='__main__':
    directory=ROOT/'configs/native-5090/bc-initialization'
    directory.mkdir(parents=True,exist_ok=True)
    for name,smoke in [('formal',False),('smoke',True)]:
        path=directory/f'{name}.json'
        if path.exists():raise FileExistsError(path)
        path.write_text(json.dumps(derive_config(smoke),indent=2)+'\n')
        print(path)
