"""Run one authenticated diagnostic task for a bounded allocation; no scheduler calls."""
import argparse,json,os
from pathlib import Path



def validate_inputs(recipe):
    """Input-only contract: stochastic seeds/phases belong to each panel task."""
    from .run import validate_recipe
    if recipe.get('schema')!='bsfm.panel-inputs.v1':
        validate_recipe(recipe)
        return recipe
    required={'schema','backend','model','factor_ids','files','dataset_recipe','gpu_runtime'}
    if set(recipe)!=required|({'flat_range_prior'} if recipe.get('model')=='flat' else set()):
        raise ValueError('Exact panel input fields required')
    # Reuse canonical validators; these placeholders are never run or persisted.
    validate_recipe(dict(recipe,schema='bsfm.sampler-run.v1',chain_id='input-validation',seed=0,
                         phases=[dict(run_id='input-validation',warmup_steps=20,sweeps=1,save_every=1)]))
    return recipe


def run(panel,task_id,*,seconds,reserve_seconds):
    from .run import check_repository,validate_recipe
    from . import run_inputs
    from .checkpoint_contract import digest
    from .run_storage import read_json
    from .experiment_sessions import TaskStore,run_session
    from .panel_backend import PanelBackend
    from .flat_control import FlatTarget
    store=TaskStore(panel,task_id);identity=store.spec['identity']
    check_repository(store.panel/'experiment.json',identity['source_commit'])
    record=identity['input_recipe'];run_inputs.authenticate_files(dict(recipe=record))
    recipe=read_json(record['path']);validate_inputs(recipe)
    if any(k in recipe for k in ('initial_endpoint','initial_checkpoint','transition_policy')):
        raise ValueError('Panel startup uses authenticated GPINIT, not an inherited sampler state')
    if recipe.get('pcg_maximum_iterations',320)!=320:raise ValueError('Explicit PCG override not implemented by diagnostic backend')
    if identity['inputs_sha256']!=digest(recipe):raise ValueError('Input recipe identity')
    if identity['environment_sha256']!=digest(recipe['gpu_runtime']):raise ValueError('Runtime recipe identity')
    if recipe['backend']!='gpu':raise ValueError('This allocation launcher requires GPU; CPU tests use explicit fixtures')
    run_inputs.authenticate_files(recipe['files'])
    environment=run_inputs.authenticate_environment(gpu_runtime=recipe['gpu_runtime'])
    target,loading,eta,_=run_inputs.load_inputs(recipe['files'],recipe['factor_ids'],dataset_recipe=recipe['dataset_recipe'])
    if recipe['model']=='flat':
        target=FlatTarget(target.inputs,target.geometry,target.rule,factor_ids=target.factor_ids,
                          range_prior=recipe['flat_range_prior'])
    def authenticate(spec,task):
        if spec!=store.spec or task!=store.task:raise ValueError('Changed session specification')
        target._validate_identities()
    backend=PanelBackend(target,loading,eta,store.task['recipe'],authenticate=authenticate)
    result=run_session(store,backend,seconds=seconds,reserve_seconds=reserve_seconds)
    result['environment_authentication']=environment
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('panel');parser.add_argument('task')
    parser.add_argument('--seconds',type=int,default=3300)
    parser.add_argument('--reserve-seconds',type=int,default=180)
    args=parser.parse_args()
    if not 0<args.reserve_seconds<args.seconds<=3500:raise ValueError('Bounded allocation and flush reserve required')
    # Deployment shell provides the authenticated CUDA/libdevice path.
    os.environ.update(JAX_PLATFORMS='cuda,cpu',JAX_ENABLE_X64='true',BSFM_EXPERIMENTAL_CUDA='1',
        OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',XLA_PYTHON_CLIENT_PREALLOCATE='false')
    print(json.dumps(run(args.panel,args.task,seconds=args.seconds,reserve_seconds=args.reserve_seconds),indent=2))

if __name__=='__main__':main()
