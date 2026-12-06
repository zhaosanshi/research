"""CPU-only: an added real-person verdict is not detected as stale in final scores."""
import argparse, contextlib, io, json, os, sys, tempfile
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument('--select-dir', type=Path, required=True)
a=p.parse_args()
sys.path.insert(0,str(a.select_dir.resolve()))
import sel_final as F
import sel_human as H
from test_sel_final import Fixture
spec={'q000': {'x':(0,None,(0,0)), 'E':(1,None,(-1,1)), 'C':(0,None,(0,0)), 'pair':(0,None,(0,0))}}
with tempfile.TemporaryDirectory(prefix='td_person_stale_') as t:
    f=Fixture(t,spec).build()
    before=F.model_table(f.ctx,f.model,f.set)['all']['combined']
    review=f.qrow('q000')
    review={k:review[k] for k in ('question','gold','incorrect')}
    review['prediction']=f.text('q000','E')
    row=H.make_row(review,'A',by='synthetic_person_reviewer',note='Synthetic CPU-only human branch test')
    scored=json.loads(f.path('E','scores').read_text())['items']['q000']
    assert row['input'] == scored['input']
    reg=H.registry_path(Path(t)/'judge')
    assert H.append(reg,[row]) == (1,0)
    labels,conflicts,info=H.load(reg)
    assert labels[row['input']] == 'A' and not conflicts
    old_out=os.environ.get('SEL1203_OUT'); old_judge=os.environ.get('SEL_JUDGE_DIR')
    os.environ['SEL1203_OUT']=str(f.out)
    os.environ['SEL_JUDGE_DIR']=str(Path(t)/'judge')
    try:
        log=io.StringIO()
        with contextlib.redirect_stdout(log):
            rc=H.main(['stale','--json'])
        assert rc==0
        print('stale_default_cli:',log.getvalue().strip())
        assert json.loads(log.getvalue()) == []
        explicit=H.stale(f.ctx.root(f.model)/'records',labels)
        print('stale_even_with_explicit_final_records:',explicit)
        assert explicit == []
        after=F.model_table(f.ctx,f.model,f.set)['all']['combined']
        print('person_label:',labels[row['input']])
        print('net_before_after:',[before['net_low'],before['net_high']],[after['net_low'],after['net_high']])
        print('model_table_refused:',False)
        assert after['net_low']==-1 and after['net_high']==1 and after['undecided']==1
        print('expected_after_rebuild_from_person_A:',[1,1])
    finally:
        for k,v in [('SEL1203_OUT',old_out),('SEL_JUDGE_DIR',old_judge)]:
            if v is None: os.environ.pop(k,None)
            else: os.environ[k]=v
