"""Synthetic CPU acceptance; no GPU, real dataset, credential access or network call."""
import sys, json, tempfile, io, contextlib
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[3] / 'code' / 'select'))
import test_sel_third as TF
import test_sel_judge_two as TU
import sel_judge as S
import sel_human as H
import sel_third as T
out=[]
f=TF.FakeFlow(); f.setUp()
try:
    for slot in ('first','second','third'): f.write_replies(slot)
    rc,text,err=f.cli('decide'); assert rc==0,(text,err)
    before=f.reg.read_bytes(); h=H.input_sha(TF.flow_item('b'))
    f.write_replies('third',which='b',file_tag='_new_observation',letters={'b':('F','S')})
    rc,text,err,p=f.plan(); assert rc==0 and h in json.loads(p.read_text()),(rc,text,err)
    rc,text,err=f.cli('decide')
    assert rc==2 and text=='' and 'row label A, recomputed None' in err,(rc,text,err)
    assert f.reg.read_bytes()==before
    out.append({'case':'appended conflicting third observation','relisted':True,'decide_exit':rc,'registry_unchanged':True})
finally: f.tearDown()
c=TU.ThirdGuard()
with tempfile.TemporaryDirectory(prefix='independent_b1_') as td:
    cond=TU.TJ.synthetic_input(Path(td)/'in.json',c.ROWS); h3=c.h('q3')
    e=c.ent(td,cond)
    for label in (None,'B'):
        run=c.three(td+'/stale_'+str(label),k3=c.K3,third={'q3':label},machine={h3:{'A'}})
        try:
            with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                run.unit(e,0,0,list(c.ROWS))
        except S.Refused as ex:
            assert ex.code==2 and ('recomputed '+str(label)) in str(ex)
        else: raise AssertionError('stale machine decision accepted')
        assert not (c.unit_dir(td+'/stale_'+str(label))/'unit.json').exists()
    out.append({'case':'Run.unit stale machine A vs current None or B','refused_exit':2,'unit_output_absent':True})
    run=c.three(td+'/missing',k3=[k for k in c.K3 if not k.endswith('-q3')],machine={h3:{'A'}})
    try:
        with contextlib.redirect_stdout(io.StringIO()): run.unit(e,0,0,list(c.ROWS))
    except SystemExit as ex: assert '2 requests of the third judge' in str(ex) and 'run sel_third.py' in str(ex)
    else: raise AssertionError('missing third replies accepted')
    out.append({'case':'Run.unit third replies absent','refused_missing_keys':2})
    # Current majority is authoritative even without a registry row.
    run=c.three(td+'/no_registry',k3=c.K3,third={'q3':'B','q4':'B','q5':'B','q6':'H'})
    with contextlib.redirect_stdout(io.StringIO()): scores=run.unit(e,0,0,list(c.ROWS))
    assert (scores['q3']['lo'],scores['q3']['hi'],scores['q3']['lab'])==(-1,-1,'TB')
    assert (scores['q4']['lo'],scores['q4']['hi'])==(-1,1)
    assert (scores['q8']['lo'],scores['q8']['hi'],scores['q8']['lab'])==(-1,-1,'MB')
    assert (scores['q1']['lo'],scores['q1']['hi'])==(1,1)
    assert (scores['q2']['lo'],scores['q2']['hi'])==(0,0)
    out.append({'case':'fresh majority / no majority / person / first-two agree','scores':{q:scores[q] for q in ('q1','q2','q3','q4','q8')}})
    # Current first two agree: machine history may disagree, but must not be used or require third cache.
    run=c.three(td+'/agree',k3=c.K3,third={},machine={c.h('q1'):{'B'}})
    with contextlib.redirect_stdout(io.StringIO()): scores=run.unit(e,0,0,list(c.ROWS))
    assert (scores['q1']['lo'],scores['q1']['hi'],scores['q1']['lab'])==(1,1,'A')
    out.append({'case':'first two agree with obsolete machine B','current_score':1,'old_machine_ignored':True})
    # Full-batch stale-row audit must refuse before any actual score file.
    run=c.three(td+'/preflight',k3=c.K3,third={},machine={h3:{'A'}})
    run.records=Path(td)/'records';run.labels_dir=Path(td)/'labels';run.cells_out=[]
    try:
        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):run.third_audit([c.cell_entry(td,cond)])
    except S.Refused as ex:assert ex.code==2 and 'no record was written' in str(ex)
    else:raise AssertionError('preflight did not refuse')
    assert not list(run.records.rglob('*scores.json'))
    out.append({'case':'preflight stale refusal','score_files':0})
print(json.dumps({'passed':True,'checks':out},ensure_ascii=False,indent=2))
