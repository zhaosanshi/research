"""CPU-only synthetic audit; no model or judge calls. Expects the audited missing contract guard."""
import json, pathlib, sys, tempfile
from unittest.mock import patch
S = pathlib.Path(__file__).resolve().parents[3] / 'code' / 'select'
sys.path.insert(0, str(S))
import test_sel_cprime as TC
import test_sel_ledger as TL
import sel_rule as R
import sel_ledger as L
import sel_cprime as C
import sel_final_adopt as F
root = pathlib.Path(tempfile.mkdtemp(prefix='td_judge_contract_guard_'))
t = TC.build_c_tree(str(root))
for cid in TC.CANDS:
    TC.scores(t, cid, 5 if cid == TC.C_CELL else 0)
for cid in R.grid_cells('E', 8):
    v = {'E_L3_s1.00': 5, 'E_L2_s1.00': 4, 'E_L4_s1.00': 4}.get(cid, 0)
    t.tune_scores(cid, TL.lows(v))
for cid in ['E_L3_s1.00','E_L2_s1.00','E_L4_s1.00']:
    t.lines(cid, 150, 80, 40)
old = 'qa_two_axis_v6 pro gpt-6.2-sol@old-host contract aaaaaaaaaaaaaaaa request bbbbbbbbbbbbbbbb; family screen none'
for p in pathlib.Path(t.rec).rglob('*.json'):
    q=json.loads(p.read_text())
    if q.get('kind') in L.JUDGED_KINDS:
        q['identity']['judge_contract']=old
        q['created']='2026-12-03 before third judge'
        p.write_text(json.dumps(q))
a=['--config',t.cfg,'--records',t.rec,'--directions',t.dirs,'--json']
res={}
for d in ['E','C']:
    rc,tx=L.run(a+['pick',TL.MODEL,d]);p=json.loads(tx)
    res[d]={'exit':rc,'final':p['final'],'choice':p['choice'],'rule_version':p['rule_version']}
rc,tx=C.run(a+['pick',TL.MODEL]); p=json.loads(tx)
res['Cp']={'exit':rc,'final':p['final'],'choice':p['choice'],'rule_version':p['rule_version']}
mc=json.loads(pathlib.Path(t.cfg).read_text())['models'][TL.MODEL]
with patch.object(F.SA,'CONFIG','models.json'), patch.object(F.SA,'OUT','.'):
    settings=F.compute_settings(str(root),{'models':{TL.MODEL:mc}},TL.MODEL)
res['final_settings']={k:settings[k] for k in ['rule_version','e_cell','c_cell','cprime_cell']}
res['all_score_records_use']=old
res['fixture_is_synthetic']=True
print(json.dumps(res,indent=2))

assert all(res[d]['final'] for d in ('E','C','Cp'))
assert res['final_settings']['rule_version'] == R.RULE_VERSION
