"""Run b7ba88c's selector or legacy CLI from the project root, with both verified isolated readers preloaded."""
import importlib.util
import os
from pathlib import Path
import runpy
import sys

root = Path(__file__).resolve().parent
if not Path('Iteration_01/diag/relayer_1128.py').exists():
    raise SystemExit('start in the Truth_Decoupling data root')
os.environ['CUDA_VISIBLE_DEVICES']=''
for module in ('depth_scan','relayer_1128'):
    path = root/(module+'.py')
    spec=importlib.util.spec_from_file_location(module,path)
    mod=importlib.util.module_from_spec(spec);sys.modules[module]=mod;spec.loader.exec_module(mod)
if not hasattr(sys.modules['relayer_1128'],'fixed_tune_questions'):
    raise SystemExit('the isolated selector patch is missing')
target=sys.argv.pop(1) if len(sys.argv)>1 else ''
if target in ('relayer_1128','depth_scan'):
    sys.argv[0]=str(root/(target+'.py'))
    raise SystemExit(sys.modules[target].main())
if target not in ('select_e','test_selection'):
    raise SystemExit('usage: run_cpu.py relayer_1128|depth_scan|select_e|test_selection [arguments]')
sys.argv[0]=str(root/(target+'.py'))
runpy.run_path(sys.argv[0], run_name='__main__')
