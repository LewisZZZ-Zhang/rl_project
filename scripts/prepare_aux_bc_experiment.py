"""Freeze method16 after the exact zero-coefficient gate; formal launch needs more gates."""
import json
from rl_project.paths import ROOT
from rl_project.aux_bc_train import derive_config,validate_config,digest


def main():
    folder=ROOT/'configs/native-5090/auxiliary-bc'
    if folder.exists():raise FileExistsError(folder)
    configs={name:derive_config(smoke) for name,smoke in [('smoke',True),('formal',False)]}
    for config in configs.values():validate_config(config)
    folder.mkdir(parents=True,exist_ok=False)
    for name,config in configs.items():
        path=folder/f'{name}.json';path.write_text(json.dumps(config,indent=2)+'\n')
        print(json.dumps(dict(config=str(path),sha256=digest(path),seeds=config['seeds'],steps=config['steps'],
            auxiliary_coefficient=.1,new_initialization_updates=0,matched_bc_continuation_required=True)))


if __name__=='__main__':main()
