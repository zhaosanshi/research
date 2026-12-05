"""Synthetic CPU boundary check: a failed batch can retain an earlier valid cell; no API or model calls."""
import sys,json,tempfile,io,contextlib
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3] / 'code' / 'select'))
import test_sel_judge_two as TU
import sel_judge as S
c=TU.ThirdGuard()
with tempfile.TemporaryDirectory(prefix='b1_partial_') as td:
    t=Path(td)
    aa={'q1':c.ROWS['q1'],'q2':c.ROWS['q2']}
    ca=TU.TJ.synthetic_input(t/'a.json',aa)
    cb=TU.TJ.synthetic_input(t/'b.json',c.ROWS)
    def entry(model,path,cond,rows):
        ids=list(rows)
        return {'model':model,'cell':'E_L1_s1.00','kind':'tune','order':ids,'order_ids_sha256':S.ids_sha(ids),
                'identity':{'direction_evidence':'sha'},'sources':[{'judge_input':str(path),'condition':cond,'ids':ids,'sha256':S.sha(path)}]}
    entries=[entry('a_model',t/'a.json',ca,aa),entry('b_model',t/'b.json',cb,c.ROWS)]
    run=c.three(str(t/'run'),k3=[k for k in c.K3 if not k.endswith('-q3')],machine={c.h('q3'):{'A'}})
    run.records=t/'records';run.labels_dir=t/'labels';run.cells_out=[];run.contract_str='synthetic current contract'
    with contextlib.redirect_stdout(io.StringIO()):run.third_audit(entries)
    assert not list(run.records.rglob('*scores.json'))
    with contextlib.redirect_stdout(io.StringIO()):run.cell(entries[0])
    try:
        with contextlib.redirect_stdout(io.StringIO()):run.cell(entries[1])
    except SystemExit as ex:
        assert '2 requests of the third judge' in str(ex)
        why=str(ex)
    else:raise AssertionError('missing third not refused')
    records=[str(p.relative_to(run.records)) for p in run.records.rglob('*scores.json')]
    assert len(records)==1 and records[0].startswith('a_model/')
    print(json.dumps({'preflight':'passed despite known 2 missing third requests in second cell','later':'refused as expected','valid_records_already_written':records,'error':why},indent=2))
