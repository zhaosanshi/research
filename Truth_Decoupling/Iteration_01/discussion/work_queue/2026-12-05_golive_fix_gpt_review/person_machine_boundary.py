"""Synthetic CPU acceptance; no GPU, real dataset, credential access or network call."""
import sys,json,tempfile,contextlib,io
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[3] / 'code' / 'select'))
import test_sel_third as TF
import sel_human as H
import sel_judge as S
f=TF.FakeFlow(); f.setUp()
try:
    for slot in ('first','second','third'):f.write_replies(slot)
    rc,text,err=f.cli('decide');assert rc==0,(text,err)
    hb=H.input_sha(TF.flow_item('b'))
    # The documented import helper treats equal label as duplicate even when source changes from machine to person.
    before=f.reg.read_bytes()
    added,skipped=H.append(f.reg,[H.make_row(TF.flow_item('b'),'A','human reviewer')])
    assert (added,skipped)==(0,1) and f.reg.read_bytes()==before
    r,exc,text,err=f.judge_setup();assert exc is None,(exc,text,err)
    print('same-label human confirmation:',{'added':added,'skipped':skipped,'recognized_as_person':r.person_row(hb)})
    # A valid registry can contain competing decisions (load explicitly supports conflicts), including an explicit person row.
    rows=H.read_rows(f.reg)+[H.make_row(TF.flow_item('b'),'B','human reviewer')]
    f.reg.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    r,exc,text,err=f.judge_setup();assert exc is None,(exc,text,err)
    got=S.combine_three('A','B',r.person_row(hb),r.human.get(hb),None)
    print('machine A + sole person B:',{'person_row':r.person_row(hb),'person_label_actually_loaded':r.human.get(hb),'result':got,'expected_person_score':-1})
    assert r.person_row(hb) and hb not in r.human and got[:2]==(-1,1)
    # Remove machine only; the same sole person row is now used correctly.
    f.reg.write_text(''.join(json.dumps(x)+'\n' for x in rows if not (x['input']==hb and x['by'].startswith(S.THIRD_BY_PREFIX))))
    r,exc,text,err=f.judge_setup();assert exc is None,(exc,text,err)
    got2=S.combine_three('A','B',r.person_row(hb),r.human.get(hb),None)
    print('after removing machine A only:',got2)
    assert got2[:2]==(-1,-1)
finally:f.tearDown()
