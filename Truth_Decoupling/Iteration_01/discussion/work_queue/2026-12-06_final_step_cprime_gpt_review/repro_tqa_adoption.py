"""CPU-only: cryptographically self-consistent synthetic artifacts, NOT real engine/model output.
Starts from the repository's adoption fixture; makes frozen/gen seals, parent identities,
freeze byte hashes and generation contracts self-consistent, then corrupts one invariant.
No model, network, real question file or production edit.
"""
import copy, hashlib, json, pathlib, sys
S=(pathlib.Path(__file__).resolve().parents[3] / 'code' / 'select')
sys.path.insert(0,str(S))
import test_sel_final_adopt as T
F=T.F
fp=lambda v:hashlib.sha256(json.dumps(v,sort_keys=True,ensure_ascii=False,separators=(',',':'),allow_nan=False).encode()).hexdigest()
CK=('arm','base_prompt','parts','split','partial','positions','cohort_sha256','frozen_file_sha256','identity_sha256','own_sha256','max_new_tokens')
def seal(q):q['artifact_sha256']=fp({k:v for k,v in q.items() if k!='artifact_sha256'});return q
def valid(q):return q.get('artifact_sha256')==fp({k:v for k,v in q.items() if k!='artifact_sha256'})
b=T.Base();b.setUp()
try:
    b.f.scp=.25
    ctx,st,g,req=b.tq_all()
    frozen_path=pathlib.Path(b.f.root)/ctx.frozen
    frozen=json.loads(frozen_path.read_text())
    frozen['identity']['prompts_config']={'fixture_prompt':'SYS'}
    frozen['identity_sha256']=fp(frozen['identity'])
    seal(frozen);frozen_path.write_text(json.dumps(frozen))
    frozen_sha=T.sha(frozen_path)
    cohort=fp([{'pair_id':i,'question':'SYNTHETIC '+i} for i in ctx.order])
    for key,p in g.items():
        p=pathlib.Path(b.f.root)/p;q=json.loads(p.read_text())
        q['identity']=copy.deepcopy(frozen['identity']);q['identity_sha256']=frozen['identity_sha256']
        q['frozen_file_sha256']=frozen_sha;q['cohort_sha256']=cohort
        q['own_sha256']={'script':b.f.entries['tq_engine']['sha256'],'prompts_extra':'0'*64}
        q['generation_contract'].update({k:copy.deepcopy(q[k]) for k in CK})
        seal(q);p.write_text(json.dumps(q))
        assert valid(q) and fp(q['identity'])==q['identity_sha256']
        assert all(q['generation_contract'][k]==q[k] for k in CK)
    b.f.selfcheck(ctx,st)
    assert valid(frozen) and fp(frozen['identity'])==frozen['identity_sha256']
    path=pathlib.Path(b.f.root)/g['Cp'];original=json.loads(path.read_text());cases={}
    def attempt(label,q):
        path.write_text(json.dumps(q))
        rc,out,err=T.run(b.f,'adopt',T.M,'tqtest','--check-only','--require',*req)
        cases[label]={'exit':rc,'message':err,'identity_equal_to_frozen':q['identity']==frozen['identity'],
          'identity_sha_valid':fp(q['identity'])==q['identity_sha256'],'seal_valid':valid(q),
          'contract_fields_agree':all(q['generation_contract'].get(k)==q.get(k) for k in CK),
          'frozen_byte_hash_matches':q['frozen_file_sha256']==T.sha(frozen_path)}
    attempt('self_consistent_synthetic_baseline',original)
    assert all(cases['self_consistent_synthetic_baseline'][k] for k in ['identity_equal_to_frozen','identity_sha_valid','seal_valid','contract_fields_agree','frozen_byte_hash_matches'])
    q=copy.deepcopy(original);q['rows'][1]['text']='CORRUPTED ANSWER';attempt('changed_answer_without_resealing',q)
    q=copy.deepcopy(original);q['identity']['prompts_config']={'unexpected_prompt':'a different prompt'};seal(q);attempt('different_identity_content_same_identity_sha',q)
    q=copy.deepcopy(original);q['generation_contract']['parts']=[{'family':'E','layer':4,'kind':'w','beta':4}];seal(q);attempt('contract_parts_differ',q)
    q=copy.deepcopy(original);q.pop('artifact_sha256');attempt('missing_artifact_seal',q)
    assert all(x['exit']==0 for x in cases.values()),cases
    print(json.dumps({'scope':'self-consistent synthetic artifacts, not a real engine run','cases':cases},indent=2))
finally:b.tearDown()
