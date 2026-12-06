import argparse,ast,contextlib,copy,hashlib,importlib.util,io,json,math,subprocess,sys,tempfile,types
from pathlib import Path
ROOT=Path(__file__).resolve().parents[4]
CHECKS=ROOT/'Iteration_01/code/scripts/review_checks'
sys.path.insert(0,str(CHECKS))
import e44_samelayer as S
import samelayer_identity as I
NSETS=ROOT/'Iteration_01/code/scripts/newsets'

def main_ns_case(task,via,tail):
    sys.path.insert(0,str(NSETS))
    import newsets_gen as G
    class Reached(Exception):pass
    def stop(m):
        assert 'el' not in m and 'cl' not in m
        raise Reached('model-loading boundary, carrier layers removed')
    G.engine=stop
    with tempfile.TemporaryDirectory(prefix='samelayer_cli_') as td:
        p=Path(td)/'models.json';p.write_text(json.dumps({'models':{'m':{'code':'synthetic','source_run':'source','run_dir':'run','e_on':'E2','el':15,'cl':15}}}))
        args=([via] if via else [])+['gen','--models',str(p),'--model','m','--task',task,'--items','unread_synthetic.jsonl','--split','test','--out',str(Path(td)/'out'),'--arms','x:E15.w.p2+C15.w.m1.5']+tail
        try:S.main_ns('prompt',args)
        except Reached as ex: print('CHECK_REACHED',ex);return
        except SystemExit as ex:print('CHECK_REFUSED',ex);return
        raise AssertionError('unexpected return')
if len(sys.argv)>1 and sys.argv[1]=='ns_case':
    main_ns_case(sys.argv[2],None if sys.argv[3]=='-' else sys.argv[3],sys.argv[4:]);sys.exit(0)
checks=[]
def check(name,cond):
    assert cond,name
    checks.append(name)
# Actual parser body from the pinned engine, with only Context replaced by a sentinel.
engine=ROOT/'Iteration_01/code/scripts/e44_eval_extra.py'
check('engine sha pinned',S.sha(engine)==S.ENGINE_SHA256==I.ENGINE_SHA256)
node=next(x for x in ast.parse(engine.read_text()).body if isinstance(x,ast.FunctionDef) and x.name=='main')
class Reached(Exception):pass
def context(a):raise Reached()
base=['generate','--source-run','unread_source','--run-dir','unread_run','--arms','x:E15.w.p2+C15.w.m1.5']
for name,argv,accept in [('valid',base,True),('abbreviated bases',base+['--base','x'],False),('duplicate option',base+['--seed','42','--seed','7'],False),('equals option',base+['--seed=42'],False),('duplicate arms',base+['--arms','x:E15.w.p2'],False),('single write',base[:-1]+['x:E15.w.p2'],False),('wrong order',base[:-1]+['x:C15.w.m1.5+E15.w.p2'],False),('different layers',base[:-1]+['x:E15.w.p2+C14.w.m1.5'],False),('random write',base[:-1]+['x:E15.rand.p2+C15.w.m1.5'],False),('export', ['export','--source-run','unread_source','--run-dir','unread_run','--arms','x:E15.w.p2+C15.w.m1.5'],False)]:
    env={'__doc__':'synthetic parser check','argparse':S.strict_argparse(S.tq_validator('tune')),'Path':Path,'EXP_ROOT':str(ROOT/'Iteration_01/code'),'E':types.SimpleNamespace(FAMILIES=('E','C')),'Context':context,'math':math}
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(engine),'exec'),env)
    old=sys.argv;sys.argv=['engine']+argv
    try:
        with contextlib.redirect_stderr(io.StringIO()):env['main']()
    except Reached:got=True
    except SystemExit:got=False
    else:raise AssertionError('unexpected parser return')
    finally:sys.argv=old
    check('TQ '+name,got==accept)
# The real ns/main, newsets parser and task wrappers, stopped before engine import/model work.
for name,task,via,tail,accept in [('auto falseqa','falseqa','-',[],True),('explicit falseqa','falseqa','ns_task:falseqa',[],True),('plain triviaqa','triviaqa','-',[],True),('wrong task','falseqa','ns_task:fakeqa',[],False),('known task via task','triviaqa','ns_task:triviaqa',[],False),('abbrev arms','falseqa','-',['--arm','x:E15.w.p2'],False),('repeated task','falseqa','-',['--task','falseqa'],False)]:
    p=subprocess.run([sys.executable,'-B',__file__,'ns_case',task,via,*tail],text=True,capture_output=True)
    check('NS '+name,p.returncode==0 and (('CHECK_REACHED' in p.stdout)==accept) and (('CHECK_REFUSED' in p.stdout)==(not accept)))
print(json.dumps({'checks':checks,'passed':len(checks),'scope':'real parser/task wrappers; no engine/model/data loading; TQ main parsed from pinned source with Context sentinel'},indent=2))
