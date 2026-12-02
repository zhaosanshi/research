import ast
import argparse
from pathlib import Path
import sys
from types import SimpleNamespace
code = Path(__file__).resolve().parents[3] / "code"
sys.path.insert(0, str(code / "scripts/review_checks"))
import e44_samelayer as wrap

ns = dict(argparse=argparse,Path=Path,EXP_ROOT='.',E=SimpleNamespace(FAMILIES=('E','C')))
f=code / "scripts/e44_eval_extra.py"
main=next(n for n in ast.parse(f.read_text()).body if isinstance(n,ast.FunctionDef) and n.name=='main')
nodes=[]
for n in main.body:
    nodes.append(n)
    if isinstance(n,ast.Assign) and any(isinstance(x,ast.Name) and x.id=='args' for x in n.targets):
        break
sys.argv=['engine','generate','--source-run','s','--run-dir','r','--arms','x:E9.w.p2.5+C9.w.m1','--base','x']
wrap.check_arms(sys.argv[2:],'generate')
exec(compile(ast.Module(body=nodes,type_ignores=[]),str(f),'exec'),ns)
assert ns['args'].bases == ['x']
print('wrapper precheck accepted; actual engine parser interpreted --base x as --bases x')
