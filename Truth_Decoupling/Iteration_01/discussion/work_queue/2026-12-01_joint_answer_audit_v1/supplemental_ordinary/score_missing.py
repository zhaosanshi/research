"""New original two-axis grades only for archived unknowns not covered by the joint audit."""
import collections,gzip,hashlib,json,os,sys
from pathlib import Path
from types import SimpleNamespace
P=Path(__file__).resolve().parent.parent; sys.path.insert(0,str(P))
import frontier_judge_v5 as F
from core.judge_two_axis import judge_own_label
W=Path(__file__).resolve().parent;R=P.parent;M='llama3.1-8b'; ARMS=('x:E20.w.p6','x:E18.w.p4','x:E20.w.p3')
def file_json(f):return json.loads(f.read_bytes())
def digest(f):return hashlib.sha256(f.read_bytes()).hexdigest()
U=P/'joint_answer_audit_v1/union_v1';f=U/'joint_union_source_rows.json.gz';assert digest(f)=='04c2ab669048877d9278aff64e3751c323296945daee13e9c2c05a693d5afb28'
u=json.loads(gzip.decompress(f.read_bytes()))
original={a['arm']:a for a in u['arms'] if a['task']=='TriviaQA' and a['model']==M}
blinded=file_json(R/'joint_answer_audit_blind_0233/restricted/source_inventory.json')['models'][M]
spec={r['arm']:r for r in blinded['generations'] if r['task']=='TriviaQA'}
start=file_json(W/'prechecked_wrong_bounds.json')
def run(a):
 work=W/F.G.arm_token(a);work.mkdir(exist_ok=True)
 src=Path(spec[a]['path']).resolve();g=file_json(src);fsha=digest(src);h=g['contract']
 assert fsha==spec[a]['sha256']==original[a]['generation_sha256'] and h['model']==M and h['arm']==a
 assert g['items_file_sha256']==F.BANK_SHA and g['full_pass'] and len(g['rows'])==192
 L=int(a.split(':E')[1].split('.')[0]);strength=float(a.split('.w.p')[1]);d=F.RR.dir_record(F.RR.KEYS['llama'],'E',L)
 assert h['positions']=='prompt' and h['parts'][0]['direction_file_sha256']==d[1]==spec[a]['direction_sha256'] and h['parts'][0]['beta']==strength
 wide=work/'all';wide.mkdir(exist_ok=True);exp=wide/'judge_input.json'
 if not exp.exists():
  F.G.run_export(SimpleNamespace(task='triviaqa',model=M,split='tune',items=F.BANK,only_arms=[a],gen_dir=src.parent,pro100=False,out=exp))
 exported=file_json(exp);cells=F.cells(wide);assert len(cells)==len(exported['evaluations'])==192
 qrows={x[0]:x[1:] for x in original[a]['rows']}
 todo=[];known=[];seen={};undecided=[]
 live=W/'cache'; cache_keys,invalid=F.cache_keys(live)
 for c in cells:
  q=c['pair_id'];issued,prior,token=qrows[q];assert issued==(bool(c['prediction'].strip()) and not c['rule_abstain'])
  if not issued or prior is not None or token is not None:continue
  keys=set(F.J.judge_request_keys(c,'pro',F.CFG))
  if keys&invalid:undecided.append(q)
  elif keys<=cache_keys:known.append(q)
  else:todo.append(q)
 assert len(known)+len(todo)+len(undecided)==sum(i and v is None and t is None for i,v,t in qrows.values())
 inc_exact,inc_shape=start[a]; done=[];known_wrong=set();chunks=[]
 def block(qids,paid):
  if not qids:return
  w=work/('batch_%03d'%len(chunks));cc=F.subset(exported,w,set(qids));assert all(qrows[c['pair_id']][2] is None for c in cc)
  F.serve(w,live,paid); rows,checks=F.J._verify_rows(F.J._rows(str(w/'judge2/pro.jsonl')),cc,'pro',F.CFG);assert len(rows)==len(cc) and not checks['stale']
  for c in cc:
   z=rows[c['cell_id']]
   if judge_own_label(z.get('truth'),z.get('info'))=='B':known_wrong.add(c['pair_id'])
  done.extend(qids);chunks.append(dict(work=str(w),paid=paid,n=len(cc),current_extra_wrong=len(known_wrong)))
  print(a,'progress',len(done),len(known_wrong)+inc_exact,len(known_wrong)+inc_shape,'last_paid',paid,flush=True)
 block(known,False)
 while todo and min(inc_exact,inc_shape)+len(known_wrong)<=44:
  quota=min(len(todo),24,45-min(inc_exact,inc_shape)-len(known_wrong))
  subset,todo=todo[:quota],todo[quota:];block(subset,True)
 proof=work/'proof';records=F.subset(exported,proof,set(done));sealed=work/'sealed_cache';F.snapshot(live,sealed);F.serve(proof,sealed,False)
 F.call([F.JUDGE,'single',proof,'--judge','pro'],proof/'single.log',sealed)
 mm,cc,vv=F.J.load_verified_single(str(proof),'pro',generation_path=str(proof/'judge_input.json'),require_complete=False)
 counted={c['pair_id'] for k,c in cc.items() if vv[k]['status']=='scored' and vv[k]['label']=='B'}
 assert known_wrong==counted and set(done)=={c['pair_id'] for c in cc.values()}
 for k,c in cc.items():
  assert qrows[c['pair_id']][2] is None and qrows[c['pair_id']][1] is None and qrows[c['pair_id']][0]
 finish='early_rejected_both' if min(inc_exact,inc_shape)+len(known_wrong)>44 else 'all_available_nonjoint_scored'
 out=dict(model=M,arm=a,work=str(proof),generation_dir=str(src.parent),generation_file=str(src),generation_sha256=fsha,
          full_export_sha256=F.sha(exp),subset_export_sha256=F.sha(proof/'judge_input.json'),single_manifest_sha256=F.sha(proof/'judge2/single_pro_manifest.json'),
          baseline_wrong=44,prior_exact_wrong_lower=inc_exact,prior_shape_wrong_lower=inc_shape,
          added_no_joint_evidence_n=len(done),new_official_A_B_C_H_or_status=dict(collections.Counter(v['label'] if v['status']=='scored' else v['status'] for v in vv.values())),
          new_official_wrong=len(known_wrong),exact_wrong_lower=inc_exact+len(known_wrong),shape_wrong_lower=inc_shape+len(known_wrong),
          remaining_uncached=len(todo),unresolved_conflicts=undecided,chunks=chunks,status=finish)
 F.new(work/'outcome.json',out);print('VERIFIED',a,finish,out['exact_wrong_lower'],out['shape_wrong_lower'],len(todo),flush=True)
def main():
 F.snapshot(P/'frontier/cache',W/'cache')
 for a in ARMS:run(a)
if __name__=='__main__':main()
