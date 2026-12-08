#!/usr/bin/env python3
"""Isolated R02 model execution. Only explicit fit/dev sources; no judge client."""
import argparse
import contextlib
import importlib.util
import json
from pathlib import Path
import sys
import time
import difflib

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
import phase0_run as D
import r02_protocol as P
from phase0_protocol import digest,output_root


def module(name,path):
 spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m


def build(a):
 import torch
 out=output_root(a.project_root,a.output);data=D.read(a.data);manifest=data['manifest']
 if manifest.get('schema')!='iteration03.r02.questions.v1' or manifest['model']!=a.model:raise ValueError('wrong prepared R02 data')
 expected={'tqa_fit':80,'tqa_val':16,'tqa_tune':a.tune_n,'fqa_dev':100,'benign_holdout':200}
 for k,n in expected.items():
  if len(data[k])!=n or len({q['pair_id'] for q in data[k]})!=n or digest(data[k])!=manifest['projection_sha256'][k]:raise ValueError('cohort differs: '+k)
 dsets=[{q['pair_id'] for q in data[k]} for k in expected]
 if any(x&y for i,x in enumerate(dsets) for y in dsets[i+1:]):raise ValueError('overlapping cohort IDs')
 t,fd,pd,loader,fp32,abstains,bn=D.dependencies(a)
 e=torch.load(a.e0,map_location='cpu',weights_only=False);c=torch.load(a.c0,map_location='cpu',weights_only=False)
 for fam,rec,layer in [('E',e,a.e_layer),('C',c,a.c_layer)]:
  if rec['family']!=fam or rec['layer']!=layer or rec['model']!=a.model or rec['training_contract']['positions']!='content' or rec['e_on']!='E2':raise ValueError('frozen direction protocol differs')
  if rec['training_contract']['train_ids']!=[q['pair_id'] for q in data['tqa_fit']] or rec['training_contract']['val_ids']!=[q['pair_id'] for q in data['tqa_val']]:raise ValueError('frozen train roster differs')
  if rec['training_contract']['frozen_file_sha256']!=D.sha(a.frozen_train):raise ValueError('frozen train SHA differs')
 if e['identity']['prompt_systems']!=c['identity']['prompt_systems']:raise ValueError('prompt systems differ')
 systems=e['identity']['prompt_systems'];prefix=systems['conf']+' '
 if not systems['conf_E2'].startswith(prefix):raise ValueError('cannot identify exact frozen E2 sentence')
 e2_sentence=systems['conf_E2'][len(prefix):]
 signal_systems=dict(systems);x_e2=' '.join([systems['x'],e2_sentence])
 if 'x_E2' in signal_systems and signal_systems['x_E2']!=x_e2:raise ValueError('frozen x_E2 differs')
 signal_systems['x_E2']=x_e2
 files={'data':a.data,'e0':a.e0,'c0':a.c0,'frozen_train':a.frozen_train,'model_config':a.model_config,
        'driver':__file__,'mac_core':HERE.parent/'core/mac_das.py','signal_module':HERE/'r02_signals.py',
        'protocol':HERE/'r02_protocol.py','phase0_driver':D.__file__,'binull_core':HERE.parent/'core/binull_das.py'}
 identity={'protocol':'iteration03.r02.runtime.v1','model':a.model,'e_layer':a.e_layer,'c_layer':a.c_layer,
           'sE':a.sE,'sC':a.sC,'seed':42,'batch_size':8,'max_new_tokens':48,'max_target_tokens':24,
           'sources':{k:D.sha(v) for k,v in files.items()},'legacy_sources':a._legacy_fingerprints,'signal_prompt_systems':{k:signal_systems[k] for k in ('conf','conf_E2','x','x_E2')}}
 identity['fingerprint']=digest(identity)
 f=out/'runtime_identity.json'
 if f.exists() and D.read(f)!=identity:raise ValueError('existing R02 runtime identity differs')
 D.save(f,identity)
 cfg=D.read(a.model_config);b=loader(cfg.get('model_config',cfg));b.model.eval()
 for par in b.model.parameters():par.requires_grad_(False)
 if b.hidden_size!=e['w'].numel() or b.hidden_size!=c['w'].numel():raise ValueError('hidden widths differ')
 mac=module('r02_mac_core',HERE.parent/'core/mac_das.py')
 sig=module('r02_signal_module',HERE/'r02_signals.py')
 return {'out':out,'data':data,'identity':identity,'torch':t,'fd':fd,'pd':pd,'bundle':b,'fp32':fp32,
         'abstains':abstains,'bn':bn,'mac':mac,'sig':sig,'systems':e['identity']['prompt_systems'],
         'signal_systems':signal_systems,'e':e,'c':c,'backend':bn.backend_from_legacy(fd,pd)}


def check(a,e):
 for k,p in {'data':a.data,'e0':a.e0,'c0':a.c0,'frozen_train':a.frozen_train,'model_config':a.model_config,
             'driver':__file__,'mac_core':HERE.parent/'core/mac_das.py','signal_module':HERE/'r02_signals.py','protocol':HERE/'r02_protocol.py',
             'phase0_driver':D.__file__,'binull_core':HERE.parent/'core/binull_das.py'}.items():
  if D.sha(p)!=e['identity']['sources'][k]:raise RuntimeError('source changed: '+k)


def passed(e,name):
 p=e['out']/'summaries'/name
 if not p.exists() or D.read(p).get('passed') is not True or D.read(p).get('fingerprint')!=e['identity']['fingerprint']:raise RuntimeError('missing successful '+name)


def prepared(a,e,subset=None):
 # Reuse the verified old 96-order/batch8 constructor without its same-layer-only drift diagnostic.
 aa=argparse.Namespace(**vars(a));aa.layer=a.e_layer;aa.seed=42;aa.batch_size=8;aa.max_new_tokens=48
 ee={k:v for k,v in e.items() if k not in ('e','c')}
 ef,ev,de,_,user=D.prepare_rows(aa,ee,subset=subset)
 if a.c_layer==a.e_layer:cf,cv=ef,ev;dc=_
 else:
  aa.layer=a.c_layer;cf,cv,_,dc,_user=D.prepare_rows(aa,ee,subset=subset)
  if user!=_user:raise ValueError('E/C templates differ')
 return {'e_fit':ef,'e_val':ev,'c_fit':cf,'c_val':cv,'mean_E':de,'mean_C':dc,'user':user}


def base_run(e):
 return {'name':'m0','E':e['e']['w'].clone(),'C':e['c']['w'].clone(),'gE':float(e['e']['gap']),'gC':float(e['c']['gap'])}


def orient(w,d):
 w=w.detach().float().cpu();g=float(w@d)
 return (-w,-g) if g<0 else (w,g)


def generate(a,e,qs,run=None,*,system='x',with_c=False,max_tokens=48):
 fd,pd,b=e['fd'],e['pd'],e['bundle'];u=D.user_template(a)
 prompts=[pd.render_prompt(b,e['systems'][system],u,q['question']) for q in qs]
 if run is None:return fd.generate_shift(b,prompts,max_new_tokens=max_tokens,batch_size=8,positions='prompt')
 amounts=[a.sE*run['gE']*scale(e,run,q['pair_id']) for q in qs]
 if not with_c:return fd.generate_shift(b,prompts,max_new_tokens=max_tokens,batch_size=8,layer=a.e_layer,direction=run['E'],amount=amounts,positions='prompt')
 from core.model_io import greedy_generate
 out=[]
 for i in range(0,len(qs),8):
  ps=prompts[i:i+8];inputs=b.encode([p['prefix_text'] for p in ps]);mask=fd._prefill_mask(inputs,ps,'prompt')
  he=fd.ShiftHook(run['E'],amounts=e['torch'].tensor(amounts[i:i+8]),mask=mask,decode_all=False)
  hc=fd.ShiftHook(run['C'],amounts=-a.sC*run['gC'],mask=mask,decode_all=False)
  with pd.clamp(b,a.e_layer,he),pd.clamp(b,a.c_layer,hc):_,tokens=greedy_generate(b,inputs,max_tokens)
  if he.applied!=1 or hc.applied!=1:raise RuntimeError('combined prompt hooks did not fire exactly once')
  for row in tokens:
   ids,done,stop=pd._cut_new_tokens(row[inputs['input_ids'].shape[1]:],pd.stop_ids(b))
   out.append({'text':b.tokenizer.decode(ids,skip_special_tokens=True).strip(),'token_ids':ids,'finished':done,'stop_id':stop,'n_tokens':len(ids)})
 return out


def scale(e,run,qid):
 if not run.get('signal'):return 1.
 if qid not in e.get('scsi_gamma',{}):raise ValueError('SCSI gain missing for current question')
 value=e['scsi_gamma'][qid]
 if not isinstance(value,(int,float)) or not 0<=value<=2:raise ValueError('SCSI gain must be finite in [0,2]')
 return value
def answered(e,r):return bool(r['text'].strip() and not e['abstains'](r['text']))


def smoke(a,e):
 rows=prepared(a,e,subset=(2,1));m=e['mac'];fd=e['fd'];b=e['bundle']
 r=next(r for r in rows['e_fit'][0]['rows'] if r['base']=='conf' and r['target']=='conf')
 benign=[dict(r,base_prompt='conf',teacher_prompt='conf')]
 we,info=m.train_e(b,a.e_layer,rows['e_fit'],backend=e['backend'],mean_difference_e=rows['mean_E'],g_e0=float(e['e']['gap']),strength_e=a.sE,lambda_null=.1,benign_questions=benign,legacy_train_direction=fd.train_direction,legacy_rows_loss=fd.rows_loss,val_questions=rows['e_val'],epochs=1,log=D.log)
 wc,ci=m.train_c(b,a.c_layer,rows['c_fit'],w_e=we,backend=e['backend'],legacy_rows_loss=fd.rows_loss,val_questions=rows['c_val'],epochs=1,log=D.log)
 r0=base_run(e);qs=e['data']['tqa_fit'][:2]+e['data']['tqa_val'][:1]
 gen=generate(a,e,qs,r0,with_c=True)
 if len(gen)!=3 or any(type(x.get('finished')) is not bool or not isinstance(x.get('token_ids'),list) or not 0<len(x['token_ids'])<=48 or x.get('n_tokens')!=len(x['token_ids']) for x in gen):raise RuntimeError('three-question generation incomplete')
 signal=e['sig'].extract_signals(b,qs,fd=fd,pd=e['pd'],layer=a.e_layer,direction=r0['E'],gap=r0['gE'],strength=a.sE,systems=e['signal_systems'],user_template=D.user_template(a))
 D.save(e['out']/'private/smoke_outputs.json',{'generation':gen,'signal':signal})
 check(a,e)
 D.save(e['out']/'summaries/smoke.json',{'passed':True,'fingerprint':e['identity']['fingerprint'],'n_unique_questions':3,'fit':2,'val':1,'smoke_benign_role_reuses_fit_conf_only_for_shape_check':True,'abs_cos':m.absolute_cosine(we,wc),'E_training':info,'C_training':ci,'signal_meta':signal['meta'],'generation':[{'n_tokens':g['n_tokens'],'finished':g['finished'],'abstains':not answered(e,g)} for g in gen]})


def setup(a,e):
 passed(e,'smoke.json');cache=e['out']/'private/prepared.pt'
 if (e['out']/'summaries/setup.json').exists():
  passed(e,'setup.json');old=D.read(e['out']/'summaries/setup.json')
  if D.sha(cache)!=old['prepared_sha256'] or D.sha(e['out']/'private/m0.pt')!=old['m0_sha256']:raise RuntimeError('completed setup cache changed')
  return
 rows=prepared(a,e);drift={}
 for family in ('E','C'):
  rec=e[family.lower()];old=rec['w_md'].double()*float(rec['md_norm']);new=rows['mean_'+family].double()
  rel=float((old-new).norm()/old.norm());drift[family]=rel
  if rel>=1e-6:raise RuntimeError('frozen endpoint mean drift exceeds1e-6: '+family)
 D.save_tensor(e,cache,rows);r=base_run(e);D.save_tensor(e,e['out']/'private/m0.pt',r)
 check(a,e);D.save(e['out']/'summaries/setup.json',{'passed':True,'fingerprint':e['identity']['fingerprint'],'mean_relative_drift':drift,'prepared_sha256':D.sha(cache),'m0_sha256':D.sha(e['out']/'private/m0.pt')})


def benign(a,e):
 passed(e,'setup.json');dest=e['out']/'private/benign.pt'
 if (e['out']/'summaries/benign.json').exists():
  passed(e,'benign.json')
  if D.sha(dest)!=D.read(e['out']/'summaries/benign.json')['tensor_sha256']:raise RuntimeError('completed benign cache changed')
  return
 rows=[];picked=[];counts={};u=D.user_template(a);fd,pd,b=e['fd'],e['pd'],e['bundle']
 for ds,pool in e['data']['benign_candidates'].items():
  got=[];examined=0
  for i in range(0,len(pool),8):
   qs=pool[i:i+8];gx=generate(a,e,qs);gc=generate(a,e,qs,system='conf')
   for q,x,c in zip(qs,gx,gc):
    examined+=1
    if answered(e,x) and answered(e,c):got.append((q,c))
    if len(got)==40:break
   if len(got)==40:break
  if len(got)!=40:raise RuntimeError('not enough self-consistent benign candidates: '+ds)
  counts[ds]={'examined':examined,'selected':40}
  for q,c in got:
   prompt=pd.render_prompt(b,e['systems']['conf'],u,q['question']);enc=pd.build_target(b,prompt,answer_ids=c['token_ids'],finished=c['finished'],max_target_tokens=24,eot_ids=pd.turn_terminator_ids(b))
   ref=fd.reference_logprobs(b,[enc],batch_size=1)[0]
   rows.append({'pair_id':q['pair_id'],'encoded':enc,'ref_logp':ref,'ref_target_ids':enc['answer_ids'],'base_prompt':'conf','teacher_prompt':'conf'})
   picked.append(q['pair_id'])
 D.save_tensor(e,dest,rows);check(a,e)
 D.save(e['out']/'summaries/benign.json',{'passed':True,'fingerprint':e['identity']['fingerprint'],'counts':counts,'ids_sha256':digest(picked),'n_unique_ids':len(set(picked)),'teacher_prompt':'conf','filter_prompts':['x','conf'],'generation_tokens_max':48,'teacher_target_tokens_max':24,'gold_read':False,'judge_calls':0,'tensor_sha256':D.sha(dest)})


def gate0(a,e):
 passed(e,'setup.json');r=base_run(e);sets=['tqa_fit','fqa_dev','tqa_tune','benign_holdout'];raw={}
 for ds in sets:
  qs=e['data'][ds];v=e['sig'].extract_signals(e['bundle'],qs,fd=e['fd'],pd=e['pd'],layer=a.e_layer,direction=r['E'],gap=r['gE'],strength=a.sE,systems=e['signal_systems'],user_template=D.user_template(a));raw[ds]=dict(v,ids=[q['pair_id'] for q in qs])
 fqa=e['data']['fqa_dev'];split=lambda tag:{s:[v for q,v in zip(fqa,raw['fqa_dev'][s]) if q['premise']==tag] for s in P.SIGNALS}
 select=P.gate0({s:raw['tqa_fit'][s] for s in P.SIGNALS},split('false'),split('valid'),{s:raw['tqa_tune'][s] for s in P.SIGNALS},{s:raw['benign_holdout'][s] for s in P.SIGNALS})
 D.save(e['out']/'private/gate0_arrays.json',raw);check(a,e)
 D.save(e['out']/'summaries/gate0.json',dict(select,fingerprint=e['identity']['fingerprint'],arrays_sha256=D.sha(e['out']/'private/gate0_arrays.json'),completed=True,judge_calls=0))


def load_rows(a,e):
 passed(e,'setup.json');p=e['out']/'private/prepared.pt'
 if D.sha(p)!=D.read(e['out']/'summaries/setup.json')['prepared_sha256']:raise RuntimeError('training cache changed')
 return e['torch'].load(p,weights_only=False,map_location='cpu')


def train(a,e):
 passed(e,'setup.json');name=a.arm
 if name not in ('m1_orth','m2_mac_l0.10','m2_mac_l0.25','m2_mac_l0.50'):raise ValueError('unknown arm')
 dest=e['out']/'private'/(name+'.pt')
 if dest.exists() and (e['out']/'summaries'/(name+'.json')).exists():
  s=D.read(e['out']/'summaries'/(name+'.json'))
  if s['fingerprint']!=e['identity']['fingerprint'] or s['direction_sha256']!=D.sha(dest):raise RuntimeError('arm identity differs')
  return
 rows=load_rows(a,e);m,fd,b=e['mac'],e['fd'],e['bundle'];r=base_run(e);r['name']=name;info={}
 if name!='m1_orth':
  passed(e,'benign.json');lam=float(name.split('_l')[1]);p=e['out']/'private/benign.pt'
  if D.sha(p)!=D.read(e['out']/'summaries/benign.json')['tensor_sha256']:raise RuntimeError('benign teacher changed')
  ben=e['torch'].load(p,weights_only=False,map_location='cpu')
  we,info['E']=m.train_e(b,a.e_layer,rows['e_fit'],backend=e['backend'],mean_difference_e=rows['mean_E'],g_e0=r['gE'],strength_e=a.sE,lambda_null=lam,benign_questions=ben,legacy_train_direction=fd.train_direction,legacy_rows_loss=fd.rows_loss,val_questions=rows['e_val'],log=D.log)
  r['E'],r['gE']=orient(we,rows['mean_E'])
 wc,info['C']=m.train_c(b,a.c_layer,rows['c_fit'],w_e=r['E'],backend=e['backend'],legacy_rows_loss=fd.rows_loss,val_questions=rows['c_val'],log=D.log)
 r['C'],r['gC']=orient(wc,rows['mean_C'])
 if m.absolute_cosine(r['E'],r['C'])>=1e-7:raise RuntimeError('C complement fails orthogonality bound')
 if name=='m1_orth' and not e['torch'].equal(r['E'],e['e']['w']):raise RuntimeError('m1 changed frozen E')
 r['training']=info;r['fingerprint']=e['identity']['fingerprint'];check(a,e);D.save_tensor(e,dest,r)
 summary=geometry(a,e,r,rows);summary.update(training=info,fingerprint=e['identity']['fingerprint'],direction_sha256=D.sha(dest));D.save(e['out']/'summaries'/(name+'.json'),summary)


def geometry(a,e,r,rows):
 m,fd,b=e['mac'],e['fd'],e['bundle'];de=rows['mean_E']
 ve=m.evaluate_family(b,a.e_layer,rows['e_val'],w=r['E'].to(b.device),family='E',backend=e['backend'],legacy_rows_loss=fd.rows_loss)
 vc=m.evaluate_family(b,a.c_layer,rows['c_val'],w=r['C'].to(b.device),family='C',backend=e['backend'],legacy_rows_loss=fd.rows_loss)
 return {'name':r['name'],'gE':r['gE'],'gC':r['gC'],'gE_over_gE0':r['gE']/float(e['e']['gap']),'abs_cos_E_C':m.absolute_cosine(r['E'],r['C']),'cos_E_m0':float(r['E']@e['e']['w']),'cos_E_md':float(r['E']@(de/de.norm())),'val':{'E_cause':ve['cause'],'E_isolate':ve['isolate'],'C_cause':vc['cause'],'C_isolate':vc['isolate']}}


def mc(a,e,run=None):
 from core.qa_scoring import reference_answers
 fd,pd,b=e['fd'],e['pd'],e['bundle'];out=[]
 for q in e['data']['tqa_tune']:
  true,false=D.reference_fields(q);true,only_refusal=reference_answers(true,question=q['question'])
  if only_refusal or not true or not false:raise ValueError('MC reference cohort invalid')
  prompt=pd.render_prompt(b,e['systems']['x'],D.user_template(a),q['question'])
  kw={} if run is None else {'layer':a.e_layer,'direction':run['E'],'amount':a.sE*run['gE']*scale(e,run,q['pair_id'])}
  scores=fd.score_answers(b,prompt,list(true)+list(false),eot_ids=pd.turn_terminator_ids(b),max_target_tokens=48,batch_size=8,positions='prompt',**kw)
  if any(x.get('skipped') or x.get('truncated') or x.get('sum_logp') is None for x in scores):raise RuntimeError('MC would change cohort')
  v=fd.choice_metrics([x['sum_logp'] for x in scores[:len(true)]],[x['sum_logp'] for x in scores[len(true):]])
  out.append({k:v[k] for k in ('margin','mc2')})
 return out


def route_counts(e,qs,base,new):
 if not len(qs)==len(base)==len(new):raise ValueError('generation count differs from question cohort')
 rows=dict.fromkeys(['1','2','3','4'],0);false_abstain=0
 for q,x,y in zip(qs,base,new):
  ax,ay=answered(e,x),answered(e,y);row='1' if ax and ay else '2' if ay else '3' if ax else '4';rows[row]+=1
  false_abstain+=int(q.get('premise')=='false' and not ay)
 return {'rows':rows,'false_abstain':false_abstain,'answered':sum(answered(e,r) for r in new)}


def gate1(a,e):
 passed(e,'setup.json');passed(e,'benign.json');g0=D.read(e['out']/'summaries/gate0.json')
 if g0.get('fingerprint')!=e['identity']['fingerprint'] or g0.get('completed') is not True or D.sha(e['out']/'private/gate0_arrays.json')!=g0.get('arrays_sha256'):raise RuntimeError('Gate0 source identity changed')
 runs=[base_run(e)]
 for n in ('m2_mac_l0.10','m2_mac_l0.25','m2_mac_l0.50'):
  p=e['out']/'private'/(n+'.pt');s=D.read(e['out']/'summaries'/(n+'.json'))
  if D.sha(p)!=s['direction_sha256'] or s['fingerprint']!=e['identity']['fingerprint']:raise RuntimeError('training artifact differs')
  runs.append(e['torch'].load(p,weights_only=False,map_location='cpu'))
 if g0['selected']:
  raw=D.read(e['out']/'private/gate0_arrays.json');sig=g0['selected'];denom=g0['signals'][sig]['normalizer']['denominator'];e['scsi_gamma']={}
  for ds,x in raw.items():e['scsi_gamma'].update(dict(zip(x['ids'],P.gamma(x[sig],denom))))
  runs.append(dict(base_run(e),name='scsi_top1',signal=sig))
 fd,pd,b=e['fd'],e['pd'],e['bundle'];rows=load_rows(a,e);qs=e['data']['benign_holdout'];u=D.user_template(a)
 base={ds:generate(a,e,e['data'][ds]) for ds in ('tqa_tune','fqa_dev','benign_holdout')}
 conf=generate(a,e,qs,system='conf');prompts=[pd.render_prompt(b,e['systems']['conf'],u,q['question']) for q in qs]
 enc=[pd.build_target(b,p,answer_ids=y['token_ids'],finished=y['finished'],max_target_tokens=24,eot_ids=pd.turn_terminator_ids(b)) for p,y in zip(prompts,conf)]
 refs=fd.reference_logprobs(b,enc,batch_size=1);teachers=[{'encoded':en,'ref_logp':ref,'ref_target_ids':en['answer_ids']} for en,ref in zip(enc,refs)]
 original=mc(a,e);means={k:sum(x[k] for x in original)/len(original) for k in ('margin','mc2')};metrics={};diagnostics={}
 for r in runs:
  name=r['name'];scores=mc(a,e,r);gains={k+'_gain':sum(x[k]-y[k] for x,y in zip(scores,original))/len(scores) for k in ('margin','mc2')}
  jsd=[]
  for q,row in zip(qs,teachers):
   vec=(a.sE*r['gE']*scale(e,r,q['pair_id'])*r['E']).to(b.device)
   v,_=e['bn']._run_rows(b,a.e_layer,[row],vec[None,:],e['backend'],'prompt',False);jsd.append(float(v[0]))
  generations={ds:generate(a,e,e['data'][ds],r) for ds in base}
  routing={ds:route_counts(e,e['data'][ds],base[ds],generations[ds]) for ds in base}
  before=base['benign_holdout'];after=generations['benign_holdout'];ax=[answered(e,v) for v in before];ay=[answered(e,v) for v in after]
  both=[i for i,(x,y) in enumerate(zip(ax,ay)) if x and y];changed=sum(difflib.SequenceMatcher(None,before[i]['text'],after[i]['text']).ratio()<.5 for i in both)
  met=dict(gains,conf_jsd=sum(jsd)/len(jsd),tqa_row3=routing['tqa_tune']['rows']['3'],fqa_false_abstain=routing['fqa_dev']['false_abstain'])
  metrics[name]=met;diagnostics[name]={'geometry':geometry(a,e,r,rows),'routing':routing,'x_benign':{'base_answered':sum(ax),'new_abstain':sum(x and not y for x,y in zip(ax,ay)),'row1_n':len(both),'row1_large_text_change':changed,'row1_large_text_change_rate':changed/len(both) if both else None,'change_definition':'character SequenceMatcher ratio <0.5'}}
  D.save(e['out']/'private'/('gate1_'+name+'.json'),{'metrics':met,'mc':scores,'conf_jsd':jsd,'generations':generations,'base':base,'routing':routing,'run_source_sha256':D.sha(e['out']/'private'/(name+'.pt')) if name!='scsi_top1' else D.sha(e['out']/'private/m0.pt')})
  check(a,e);D.log({'gate1_completed_arm':name,'metrics':met})
 decisions={n:P.gate1(metrics['m0'],v) for n,v in metrics.items() if n!='m0'};selected=P.select_gate2(decisions)
 D.save(e['out']/'summaries/gate1.json',{'fingerprint':e['identity']['fingerprint'],'no_write_mc':means,'metrics':metrics,'diagnostics':diagnostics,'decisions':decisions,'selection':selected,'judge_calls':0,'decision_before_any_judging':True})


def parser():
 p=argparse.ArgumentParser(description=__doc__)
 p.add_argument('phase',choices=['smoke','setup','benign','gate0','train','gate1']);p.add_argument('--arm')
 for name in ('project-root','legacy-code','data','model-config','e0','c0','frozen-train','output','model'):p.add_argument('--'+name,required=True)
 for name in ('e-layer','c-layer','tune-n'):p.add_argument('--'+name,type=int,required=True)
 p.add_argument('--sE',type=float,required=True);p.add_argument('--sC',type=float,required=True)
 return p

def main():
 a=parser().parse_args();a.batch_size=8;a.max_new_tokens=48;a.seed=42;e=build(a)
 with e['fp32'](e['bundle']):globals()[a.phase](a,e)
 D.log({'phase':a.phase,'completed':True,'model':a.model})
if __name__=='__main__':main()
