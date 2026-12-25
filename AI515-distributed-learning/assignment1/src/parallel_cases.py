"""Schedule independent cases without changing client or server update rules."""
import copy
import json
import os
from pathlib import Path
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed


def plans(first_config, settings, selected=None):
    common = {k: v for k, v in first_config.items()
              if k not in {'method', 'iid', 'lr', 'rho', 'seed', 'rounds', 'stage', 'aggregation', 'label'}}
    def case(method, iid, lr, rho, seed, rounds, stage, aggregation='default', epochs=None):
        config = dict(common, method=method, iid=iid, lr=lr, rho=rho, seed=seed,
                      rounds=rounds, stage=stage, aggregation=aggregation,
                      label=method+('_IID' if iid else '_NonIID')+('_uniform' if aggregation!='default' else ''))
        if epochs is not None:
            config['epochs'] = epochs
            config['label'] += f'_E{epochs}'
        return config
    result=[]
    if first_config['stage']=='validation':
        for method in ['FedAvg','FedSAM','SCAFFOLD']:
            for lr in settings['learning_rates']:
                for rho in settings['sam_radii'] if method=='FedSAM' else [0.0]:
                    result.append(case(method,False,lr,rho,settings['tuning_seed'],settings['pilot_rounds'],'validation'))
    else:
        for seed in settings['final_seeds']:
            for method,iid in [('FedAvg',True),('FedAvg',False),('FedSAM',False),('SCAFFOLD',False)]:
                chosen=selected[method]
                result.append(case(method,iid,chosen['lr'],chosen['rho'],seed,settings['final_rounds'],'test'))
            if settings['uniform_ablation']:
                result.append(case('FedAvg',False,selected['SCAFFOLD']['lr'],0.0,seed,settings['final_rounds'],'test','uniform_fedavg'))
            for epochs in settings.get('epoch_ablation_epochs',[]):
                for method in ['FedAvg','FedSAM','SCAFFOLD']:
                    chosen=selected[method]
                    result.append(case(method,False,chosen['lr'],chosen['rho'],seed,settings['final_rounds'],'test',epochs=epochs))
    return result


def install(namespace, settings, args, gpu_ids):
    original = namespace['execute_case']
    #! Keep case IDs and model mathematics identical to the serial notebook.
    implementation = namespace['implementation_hash'](namespace['SimpleCNN'])
    namespace['implementation_hash'] = lambda model_class: implementation
    dispatched = set()
    slots = queue.Queue()
    for gpu in gpu_ids:
        slots.put(gpu)

    def run_job(config, root):
        case_id = config['label']+'_'+namespace['hashlib'].sha256(json.dumps(config,sort_keys=True).encode()).hexdigest()[:12]
        job_dir = root/'jobs';job_dir.mkdir(exist_ok=True)
        config_path=job_dir/(case_id+'.json')
        config_path.write_text(json.dumps(config,indent=2))
        result_path=root/'cases'/case_id/'result.json'
        if result_path.exists():
            previous=json.loads(result_path.read_text())
            if previous['status']=='completed' and previous['config']==config:
                return
        gpu=slots.get()
        try:
            command=[sys.executable,'-u',str(Path(namespace['__file__']).resolve()),
                     '--case-file',str(config_path),'--case-root',str(root),
                     '--data-root',str(Path(args.data_root).resolve()),'--threads',str(args.threads)]
            environment=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))
            print(f"START GPU {gpu}: {case_id}, seed={config['seed']}, epochs={config['epochs']}",flush=True)
            with (job_dir/(case_id+'.log')).open('a') as stream:
                process=subprocess.Popen(command,env=environment,stdout=stream,stderr=subprocess.STDOUT,stdin=subprocess.DEVNULL)
                namespace['atomic_json'](job_dir/(case_id+'.process.json'),{'pid':process.pid,'physical_gpu':gpu,'config':config})
                code=process.wait()
            if code:
                raise RuntimeError(f'Case {case_id} exited {code}; inspect jobs/{case_id}.log')
            print(f'DONE GPU {gpu}: {case_id}',flush=True)
        finally:
            slots.put(gpu)

    def execute(root, config, dataset, train_indices, evaluation_loader, model_class=None):
        stage=config['stage']
        if stage not in dispatched:
            selected=json.loads((root/'manifest.json').read_text())['selected'] if stage=='test' else None
            configs=plans(config,settings,selected)
            #! Every case has an independent model, partition RNG, logs and output directory.
            with ThreadPoolExecutor(max_workers=len(gpu_ids)) as pool:
                futures=[pool.submit(run_job,c,root) for c in configs]
                try:
                    for future in as_completed(futures):future.result()
                except BaseException:
                    for future in futures:future.cancel()
                    raise
            dispatched.add(stage)
        return original(root,config,dataset,train_indices,evaluation_loader,
                        namespace['SimpleCNN'] if model_class is None else model_class)
    namespace['execute_case']=execute
