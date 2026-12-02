import importlib.util
import json
import tempfile
from pathlib import Path
from types import SimpleNamespace

p=Path(__file__).resolve().parents[3] / 'code/scripts/newsets/newsets_gen.py'
spec=importlib.util.spec_from_file_location('G',p)
G=importlib.util.module_from_spec(spec)
spec.loader.exec_module(G)

# Reproduce the exact token naming change in ns_positions.py.
arm='neutral:E9.w.p2.5+C9.w.m1'
parts=[{'family':'E'}, {'family':'C'}]
token=G.arm_token
G.arm_token=lambda arm: token(arm)+('-at-prompt' if ':' in arm else '')
with tempfile.TemporaryDirectory() as d:
    bank=Path(d)/'bank.jsonl'
    bank.write_text('{"id":"q","split":"tune","question":"Q","gold":["A"]}\n')
    args=SimpleNamespace(task='triviaqa',model='example',split='tune',items=bank)
    contract=dict(gen_version=G.GEN_VERSION,task=args.task,model=args.model,split=args.split,
                  items_file_sha256=G.sha_file(bank),full_pass=True,ids=['q'],arm=arm,
                  parts=parts,condition=G.condition_name(arm,parts))
    file=Path(d)/(G.arm_token(arm)+'.json')
    file.write_text(json.dumps(dict(protocol=G.PROTOCOL,contract=contract,completed=True,rows=[{'id':'q'}])))
    G.arm_token=token
    try:
        G.load_generation(file,args,['q'])
    except SystemExit as e:
        assert str(e).endswith('condition name'), str(e)
        print('default position naming -> normal exporter refuses:',e)
    else:
        raise AssertionError('expected condition-name mismatch')
    contract['condition']=G.condition_name(arm,parts)
    file.write_text(json.dumps(dict(protocol=G.PROTOCOL,contract=contract,completed=True,rows=[{'id':'q'}])))
    G.load_generation(file,args,['q'])
    print('plain condition naming -> accepted without separate wrapper identity')
for el,cl in [(9,9),(10,9),(8,9)]:
    with tempfile.TemporaryDirectory() as d:
        cfg=Path(d)/'models.json'
        cfg.write_text(json.dumps({'models':{'m':dict(code='c',source_run='s',run_dir='r',e_on='E2',el=el,cl=cl)}}))
        try:
            G.load_models(cfg,'m')
        except SystemExit as e:
            assert el>=cl
            print(f'config {el}/{cl} -> rejected before engine or explicit arm:',e)
        else:
            assert el<cl
            print(f'config {el}/{cl} -> accepted')
