"""Check that budget implementation preserves frozen learning code and rejects extra changes."""
import ast
import copy
import json
from pathlib import Path
from rl_project.paths import ROOT
from rl_project.budget_train import derive_config,validate_config
from rl_project.budget_gate import require_formal_gate
from rl_project.bc_lr_train import require,digest


def main():
    source=(ROOT/'src/rl_project/aux_bc_train.py').read_text()
    current=(ROOT/'src/rl_project/budget_train.py').read_text()
    original=source[source.index('def compare_initialization_csv('):]
    actual=current[current.index('def compare_initialization_csv('):]
    actual=actual.replace('BudgetPrefixPPO.load(', 'AuxiliaryBCPPO.load(')
    actual=actual.replace("        model.configure_boundary(config['budget_extension']['prefix_steps'],train,args.output)\n",'')
    actual=actual.replace("        require(model._boundary_done,'Missing post-update prefix capture')\n",'')
    actual=actual.replace("    if not config['engineering_smoke']:\n        from rl_project.budget_gate import require_formal_gate\n        require_formal_gate(config)\n",'')
    require(ast.dump(ast.parse(actual))==ast.dump(ast.parse(original)),'The training loop changed beyond class, capture and launch gate')
    a=(ROOT/'scripts/continue_aux_bc_control.py').read_text()
    b=(ROOT/'scripts/continue_budget_bc_control.py').read_text().replace('from rl_project.budget_train import validate_config','from rl_project.aux_bc_train import validate_config')
    require(a==b,'Matched pure BC algorithm changed')
    cases=0
    for smoke in (True,False):
        config=derive_config(smoke);validate_config(config)
        for key,value in [('learning_rate',1e-5),('steps',config['steps']+1024),('eval_every',config['eval_every']*2),('reward','original_sparse'),('retained_steps',[])]:
            changed=copy.deepcopy(config);changed[key]=value
            try:validate_config(changed)
            except ValueError:cases+=1
            else:raise AssertionError('Accepted unplanned change: '+key)
        changed=copy.deepcopy(config);changed['auxiliary_bc']['coefficient']=.2
        try:validate_config(changed)
        except ValueError:cases+=1
        else:raise AssertionError('Accepted different BC coefficient')
    if not (ROOT/'doc/results/aux_bc_budget/libero_preflight').exists():
        try:require_formal_gate(derive_config(False))
        except ValueError:cases+=1
        else:raise AssertionError('Formal training bypassed engineering gate')
    out=ROOT/'doc/results/aux_bc_budget/preparation';out.mkdir(parents=True,exist_ok=True)
    proof=dict(passed=True,training_loop_ast_identical_except_boundary_and_gate=True,
        pure_bc_algorithm_byte_identical_except_config_validation=True,rejected_mutations=cases,
        source_sha256=digest(Path(__file__)),ppo_steps=0,gradient_updates=0)
    (out/'protocol_checks.json').write_text(json.dumps(proof,indent=2)+'\n');print(json.dumps(proof))


if __name__=='__main__':main()
