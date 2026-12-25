import ast,copy,hashlib,json,itertools,tempfile,traceback
from pathlib import Path
import numpy as np
from types import SimpleNamespace
from parallel_cases import plans
source=Path('run_experiments.py').read_text()
tree=ast.parse(source)
function=next(n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name=='run_experiment_suite')
settings_node=next(n for n in tree.body if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='SETTINGS' for t in n.targets))
settings=ast.literal_eval(settings_node.value)
seen=[]
def execute_case(root,config,*args):
    seen.append(copy.deepcopy(config))
    return {'case_id':config['label']+str(len(seen)),'config':config,'rounds':[
        {'accuracy':config['lr']*100-config['rho'],'sample_mean_loss':1.0} for _ in range(3)]}
def atomic_json(path,value):path.write_text(json.dumps(value))
class Data:
    targets=list(range(100))
    classes=['a','b']
    def __len__(self):return 100
class Model:pass
namespace=dict(copy=copy,hashlib=hashlib,json=json,np=np,Path=Path,itertools=itertools,traceback=traceback,
    torch=SimpleNamespace(__version__='test'),SimpleCNN=Model,SUITE_VERSION='validation-grid-v2',implementation_hash=lambda c:'same-core',
    atomic_json=atomic_json,validation_indices=lambda *a:(np.arange(90),np.arange(90,100)),
    DataLoader=lambda *a,**k:None,Subset=lambda *a:None,execute_case=execute_case,export_suite=lambda *a,**k:None)
exec(compile(ast.Module(body=[function],type_ignores=[]),'<reference-suite>','exec'),namespace)
with tempfile.TemporaryDirectory() as temporary:
    settings['output_root']=temporary
    manifest=namespace['run_experiment_suite'](settings,Data(),Data())
    tuning=[c for c in seen if c['stage']=='validation']
    final=[c for c in seen if c['stage']=='test']
    assert plans(tuning[0],settings)==tuning
    assert plans(final[0],settings,manifest['selected'])==final
    assert len(tuning)==10 and len(final)==24
    assert sum(c['rounds'] for c in seen)==560
print('PASS: parallel case configs exactly match the unchanged notebook suite (10 tuning + 24 final/ablation cases, 560 rounds).')
