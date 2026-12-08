#!/usr/bin/env python3
"""Generate only the frozen R02 main-dose, gated four-row evaluations. No judge calls."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase0_run as D
import r02_run as R
import r02_protocol as P


def eligible(e,m1_only):
 root=e['out'];g=D.read(root/'summaries/gate1.json')
 if g.get('fingerprint')!=e['identity']['fingerprint'] or g.get('decision_before_any_judging') is not True:raise RuntimeError('Gate1 identity incomplete')
 recomputed={n:P.gate1(g['metrics']['m0'],v) for n,v in g['metrics'].items() if n!='m0'}
 if recomputed!=g['decisions'] or P.select_gate2(recomputed)!=g['selection']:raise RuntimeError('Gate1 decision changed')
 names=g['selection']['selected']
 if m1_only:
  if names:raise ValueError('m1-only fallback applies only when no new E passed')
  names=['m1_orth']
 elif not names:raise RuntimeError('no candidate passed K1/K2/K3; no new E evaluation')
 if len(names)>2:raise RuntimeError('more than two new arms')
 return g,['m0']+names


def run(a,e,m1_only=False):
 g,names=eligible(e,m1_only);root=e['out'];eval_sha=D.sha(__file__);gsha=D.sha(root/'summaries/gate1.json')
 if 'scsi_top1' in names:
  g0=D.read(root/'summaries/gate0.json');raw=D.read(root/'private/gate0_arrays.json')
  if g0.get('fingerprint')!=e['identity']['fingerprint'] or g0.get('completed') is not True or g0.get('arrays_sha256')!=D.sha(root/'private/gate0_arrays.json'):raise RuntimeError('SCSI source changed')
  if g.get('gate0_sha256')!=D.sha(root/'summaries/gate0.json') or g.get('gate0_arrays_sha256')!=D.sha(root/'private/gate0_arrays.json'):raise RuntimeError('SCSI source was not frozen by this Gate1; use a new runtime version')
  sig=g0['selected'];den=g0['signals'][sig]['normalizer']['denominator'];e['scsi_gamma']={}
  for x in raw.values():e['scsi_gamma'].update(dict(zip(x['ids'],P.gamma(x[sig],den))))
 m0=D.read(root/'private/gate1_m0.json');plans=[]
 for name in names:
  source_name='m0' if name=='scsi_top1' else name;p=root/'private'/(source_name+'.pt')
  direction_sha=D.sha(p)
  r=e['torch'].load(p,map_location='cpu',weights_only=False)
  if D.sha(p)!=direction_sha:raise RuntimeError('direction changed while loading')
  if name=='scsi_top1':r=dict(r,name=name,signal=sig)
  raw_path=root/'private'/('gate1_'+('m0' if name=='m1_orth' else name)+'.json')
  raw_sha=D.sha(raw_path)
  if name=='m1_orth':
   if not e['torch'].equal(r['E'],e['e']['w']) or r['gE']!=float(e['e']['gap']):raise RuntimeError('m1 changed original E')
   raw=m0
   summary=D.read(root/'summaries/m1_orth.json')
   if summary['fingerprint']!=e['identity']['fingerprint'] or summary['direction_sha256']!=D.sha(p):raise RuntimeError('m1 artifact changed')
  else:
   raw=D.read(root/'private'/('gate1_'+name+'.json'))
   if raw['metrics']!=g['metrics'][name] or raw['run_source_sha256']!=D.sha(p):raise RuntimeError('candidate changed after Gate1')
  for ds in ('tqa_tune','fqa_dev'):
   qs=e['data'][ds];x=m0['base'][ds];y=raw['generations'][ds]
   if len(x)!=len(qs) or len(y)!=len(qs):raise RuntimeError('generation roster incomplete')
   ids=[q['pair_id'] for q in qs];row4={i for i,(a0,a1) in enumerate(zip(x,y)) if not R.answered(e,a0) and not R.answered(e,a1)}
   ec=[dict(z) for z in y]
   if row4:
    # Keep full-batch companions, then retain only the prescribed retry answers.
    generated=R.generate(a,e,qs,r,with_c=True)
    if len(generated)!=len(qs):raise RuntimeError('combined generation incomplete')
    for i in row4:ec[i]=generated[i]
   arms={'x':[dict(z) for z in x],'E':[dict(z) for z in y],'EC':ec}
   for records in arms.values():
    for q,z in zip(qs,records):z.update(pair_id=q['pair_id'],answered=R.answered(e,z))
   value={'protocol':'iteration03.r02.eval.v1','fingerprint':e['identity']['fingerprint'],'model':a.model,
          'rung':name,'split':ds,'strength_E':a.sE,'strength_C':a.sC,'e_layer':a.e_layer,'c_layer':a.c_layer,
          'direction_sha256':direction_sha,'source_run_sha256':direction_sha,'gate1_sha256':gsha,'evaluator_sha256':eval_sha,
          'ids':ids,'row4':[ids[i] for i in sorted(row4)],'arms':arms,'m1_only':bool(m1_only),
          'EC_scope':'Row4 retry only; outside Row4 aliases E'}
   if D.sha(p)!=direction_sha or D.sha(raw_path)!=raw_sha:raise RuntimeError('evaluation inputs changed during generation')
   if name=='scsi_top1':value.update(signal=sig,gate0_sha256=g['gate0_sha256'],gate0_arrays_sha256=g['gate0_arrays_sha256'])
   value['gate1_cached_generation_sha256']=raw_sha
   dest=root/'private/gate2'/(ds+'_'+name+'.json')
   if dest.exists() and D.read(dest)!=value:raise RuntimeError('existing evaluation differs; preserve it and use a new batch')
   D.save(dest,value);plans.append({'rung':name,'split':ds,'n':len(ids),'row4':len(row4),'generation_sha256':D.sha(dest)})
 R.check(a,e)
 if D.sha(__file__)!=eval_sha:raise RuntimeError('evaluation source changed during execution')
 if D.sha(root/'summaries/gate1.json')!=gsha:raise RuntimeError('Gate1 changed during evaluation')
 D.save(root/'summaries/gate2_generation.json',{'fingerprint':e['identity']['fingerprint'],'gate1_sha256':gsha,
        'evaluator_sha256':eval_sha,'m1_only':bool(m1_only),'new_E_arms':0 if m1_only else len(names)-1,'records':plans,'judge_calls':0})


def main(argv=None):
 argv=list(sys.argv[1:] if argv is None else argv);m1_only='--m1-only' in argv
 if m1_only:argv.remove('--m1-only')
 # Reuse the exact model/config CLI fields; the stored Gate1 is read, never recomputed here.
 a=R.parser().parse_args(['gate1']+argv);a.seed=42;a.batch_size=8;a.max_new_tokens=48;e=R.build(a)
 with e['fp32'](e['bundle']):run(a,e,m1_only)
if __name__=='__main__':main()
