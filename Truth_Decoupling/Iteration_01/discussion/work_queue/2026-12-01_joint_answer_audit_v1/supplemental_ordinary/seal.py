"""Make a new evidence revision; never mutate the original five source snapshots or votes."""
from pathlib import Path
import hashlib,json,sys,subprocess,gzip,shutil,collections,os
W=Path(__file__).resolve().parent; P=W.parent;ROOT=Path.cwd(); j=P/'joint_answer_audit_v1'; arch=P.parent/'joint_answer_audit_blind_0233'; SEL=P.parent/'e_selection'; sub=W/'replay_inputs';sub.mkdir(exist_ok=True)
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest(); enc=lambda d:json.dumps(d,sort_keys=True,ensure_ascii=False,separators=(',',':')).encode()
def dump(p,o):
 b=enc(o)
 if p.exists():assert p.read_bytes()==b
 else:p.write_bytes(b)
def load(p):return json.loads(p.read_bytes())
def run(*args):subprocess.run([sys.executable,'-B',*map(str,args)],check=True)
regs=load(j/'original_manifests.json');w=Path(regs['ordinary']);assert sha(w)==regs['ordinary_sha']
orig=load(w);newrefs=[];expected={}
for f in sorted(W.glob('x--*/outcome.json')):
 x=load(f);cw=Path(x['work']);assert sha(cw/'judge2/single_pro_manifest.json')==x['single_manifest_sha256']
 data={'work':x['work'],'generation_dir':x['generation_dir']};orig[x['model']]['judgments'].append(data);newrefs.append(x)
 sys.path[:0]=['Iteration_01/code/scripts/review_checks','Iteration_01/code'];import judge_two_axis_run as J
 _,cs,vs=J.load_verified_single(str(cw),'pro',generation_path=str(cw/'judge_input.json'),require_complete=False)
 expected[x['arm']]={v['pair_id']:{'A':1,'B':-1,'C':0,'H':0}.get(vs[k].get('label')) if vs[k]['status']=='scored' else None for k,v in cs.items()}
assert len(expected)==3
om=W/'ordinary_manifest.json';dump(om,orig);regs['ordinary']=str(om);regs['ordinary_sha']=sha(om);mm=W/'formal_manifests.json';dump(mm,regs)
for k in ('q9','q27','g12','g27'):
 source=j/(k+'.old.json.gz');dest=sub/source.name
 if dest.exists():assert sha(dest)==sha(source)
 else:shutil.copyfile(source,dest)
lf=sub/'llama.old.json.gz'
if not lf.is_file():
 run(j/'prepare_replay_v2.py','--archive',arch,'--selector',SEL,'--manifests',mm,'--model','llama','--output',lf,
     '--authenticated-reader',P/'td_dec01_verify_authenticated_final.py','--authenticated-reader-sha','9e4af9accb1560b877643aeafee5a9aabf98d248d3648d0d399178560721993a')
old=json.loads(gzip.decompress((j/'llama.old.json.gz').read_bytes()));new=json.loads(gzip.decompress(lf.read_bytes())); counts=collections.Counter()
assert len(old['arms'])==len(new['arms'])
for a,b in zip(old['arms'],new['arms']):
 assert {k:v for k,v in a.items() if k!='rows'}=={k:v for k,v in b.items() if k!='rows'}
 for (q1,iss1,v1,t1),(q2,iss2,v2,t2) in zip(a['rows'],b['rows']):
  assert (q1,iss1,t1)==(q2,iss2,t2)
  if a['task']=='TriviaQA' and q1 in expected.get(a['arm'],{}):
   assert iss1 and v1 is None and t1 is None and v2==expected[a['arm']][q1];counts[a['arm']]+=1
  else:assert v1==v2
assert all(counts[a]==len(expected[a]) for a in expected)
out=W/'union_v2'
run(j/'union_replay.py','--packets',arch/'canonical_export_v2','--requests',j/'evidence/requests','--maps',arch/'canonical_export_v2/restricted','--receipts',j/'batch_receipts','--snapshots',sub,'--translation',j/'formal_input_translation.json','--rubric',j/'rubric.txt','--output',out)
prev=json.loads(gzip.decompress((j/'union_v1/joint_union_votes.json.gz').read_bytes()));upd=json.loads(gzip.decompress((out/'joint_union_votes.json.gz').read_bytes()))
assert prev['votes']==upd['votes'] and prev['families']==upd['families'] and prev['rubric_sha256']==upd['rubric_sha256']
receipt={'previous_source_sha256':sha(j/'union_v1/joint_union_source_rows.json.gz'),'previous_votes_sha256':sha(j/'union_v1/joint_union_votes.json.gz'),
         'new_sources':{k:sha(out/k) for k in ('joint_union_source_rows.json.gz','joint_union_votes.json.gz','joint_union_arms.csv','joint_union_pairs.csv.gz')},
         'ordinary_manifest':str(om),'ordinary_manifest_sha256':sha(om),'formal_manifests':str(mm),'formal_manifests_sha256':sha(mm),
         'old_unscored_replaced_by_new_official_evidence':dict(counts),'supplemental_work':newrefs,
         'unchanged_costed_joint_votes':len(upd['votes']),'scope':'only prior unknown issued nonjoint ordinary Llama cells'}
dump(out/'supplemental_receipt.json',receipt);print('SUPPLEMENTAL_RECEIPT',sha(out/'supplemental_receipt.json'),receipt['new_sources'],flush=True)
