"""Freeze the single-rate comparison after the completed BC retention study."""
import json
from pathlib import Path
from rl_project.paths import ROOT
from rl_project.bc_lr_train import derive_config,validate_config,digest


def main():
    folder=ROOT/'configs/native-5090/bc-learning-rate'
    if folder.exists():raise FileExistsError(folder)
    configs={name:derive_config(smoke) for name,smoke in [('smoke',True),('formal',False)]}
    for config in configs.values():validate_config(config)
    folder.mkdir(parents=True,exist_ok=False)
    for name,config in configs.items():
        path=folder/f'{name}.json';path.write_text(json.dumps(config,indent=2)+'\n')
        print(json.dumps(dict(config=str(path),sha256=digest(path),seeds=config['seeds'],steps=config['steps'],
                             learning_rate=config['learning_rate'],new_supervised_updates=0)))


if __name__=='__main__':main()
