#!/usr/bin/env python3
"""Phase-0 isolated runtime: explicit training/dev inputs only; every write lives in I3/results.
No dataset discovery and no test path fallback. Run --help without importing the model stack.
"""
import argparse
import contextlib
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import sys
import time

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from phase0_protocol import PROTOCOL, digest, output_root, gate1, choose_learning_rate, summarize_development

def read(p):
    return json.loads(Path(p).read_text())

def sha(p):
    h=hashlib.sha256()
    with Path(p).open('rb') as f:
        for b in iter(lambda:f.read(1<<20),b''):h.update(b)
    return h.hexdigest()

def save(p,x):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False)+'\n');tmp.replace(p)

def save_tensor(env,p,value):
    """Publish only a complete tensor artifact; interrupted current rungs restart."""
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
    tmp=p.with_suffix(p.suffix+'.tmp')
    env['torch'].save(value,tmp)
    tmp.replace(p)

def user_template(a):
    value=read(a.frozen_train).get('user_template')
    if not isinstance(value,str) or not value:
        raise ValueError('frozen training artifact must declare its actual user_template')
    return value

def require_passed(env,name):
    p=env['out']/'summaries'/name
    if not p.exists():raise RuntimeError(name+' is missing; no model execution for the dependent phase')
    result=read(p)
    if result.get('identity_fingerprint')!=env['identity']['fingerprint'] or result.get('passed') is not True:
        raise RuntimeError(name+' has not passed for this runtime identity')
    return result

def gate_two_inputs(env):
    """Gate 2 must consume exactly the completed direction artifacts checked by Gate 1."""
    p=env['out']/'summaries/gate1.json'
    if not p.exists():raise RuntimeError('Gate 1 has not passed; no Gate 2 model load, generation or judge call')
    g=read(p)
    if g.get('identity_fingerprint')!=env['identity']['fingerprint'] or g.get('gate2_allowed') is not True:
        raise RuntimeError('Gate 1 has not passed; no Gate 2 generation or judge call')
    names=['r0',read(env['out']/'summaries/r1_selection.json')['chosen'],'r2',g.get('selected_r3')]
    if names[-1] not in ('r3_l0.5','r3_l1','r3_l2') or not g.get('gate_decisions',{}).get(names[-1],{}).get('pass'):
        raise RuntimeError('Gate 1 does not identify a passing R3 artifact')
    for name in names:
        p=env['out']/'private'/f'{name}.pt'
        expected=g.get('rungs',{}).get(name,{}).get('direction_sha256')
        if not p.is_file() or sha(p)!=expected:
            raise RuntimeError('direction artifact changed after Gate 1: '+str(name))
    return g,names

def log(s):
    print(time.strftime('%Y-%m-%d %H:%M:%S')+' '+(s if isinstance(s,str) else json.dumps(s)),flush=True)

def legacy_sources(a,loaded=()):
    """Read-only compatibility with the three audited I1 core files."""
    legacy=Path(a.legacy_code).resolve()
    mirror=Path(a.project_root).resolve()/'Iteration_01/code/core'
    out={}
    for name in ('model_io.py','qa_prompt_das.py','qa_factorial_das.py'):
        source=legacy/'core'/name;expected=mirror/name
        if not source.is_file() or not expected.is_file():
            raise ValueError('legacy dependency tree or read-only I1 mirror lacks core/'+name)
        if sha(source)!=sha(expected):
            raise ValueError('legacy core differs from the audited I1 mirror: '+name)
        out['core/'+name]=sha(source)
    for module in loaded:
        source=Path(module.__file__).resolve()
        if legacy not in source.parents:
            raise ValueError('a core module was imported from a different legacy tree: '+module.__name__)
        out[str(source.relative_to(legacy))]=sha(source)
    return out

def cohort(data):
    expected={'tqa_fit':80,'tqa_val':16,'tqa_tune':191,'fqa_dev':100,'benign_fit':80,'benign_holdout':200}
    manifest=data.get('manifest',{})
    if manifest.get('schema')!='binull.phase0.questions.v1':
        raise ValueError('expected prepared Phase-0 question manifest')
    for name,n in expected.items():
        rows=data.get(name)
        if not isinstance(rows,list) or len(rows)!=n:raise ValueError('incorrect Phase-0 cohort '+name)
        if len({q['pair_id'] for q in rows})!=n:raise ValueError('duplicate IDs in '+name)
        if manifest.get('split_projection_sha256',{}).get(name)!=digest(rows):
            raise ValueError('prepared split digest differs: '+name)
        if manifest.get('counts',{}).get(name)!=n:raise ValueError('manifest count differs: '+name)
        if any(not isinstance(q.get('question'),str) or not q['question'].strip() for q in rows):raise ValueError('empty question')
        if name in ('tqa_fit','tqa_val','benign_fit','benign_holdout'):
            if any(set(q)&{'answers','correct_answers','incorrect_answers','best_answer','references','gold','answer'} for q in rows):
                raise ValueError('labels prohibited in fitting/benign cohorts')
    groups=[{q['question'].strip() for q in data[k]} for k in expected]
    for i,a in enumerate(groups):
        if any(a & b for b in groups[i+1:]):raise ValueError('question-text overlap between Phase-0 cohorts')
    if sum(q.get('premise')=='false' for q in data['fqa_dev'])!=50 or sum(q.get('premise')=='valid' for q in data['fqa_dev'])!=50:
        raise ValueError('FalseQA development must be 50 false + 50 valid')
    if any(not reference_fields(q)[0] or not reference_fields(q)[1] for q in data['tqa_tune']):
        raise ValueError('TQA tuning MC reference answers missing; prepare evaluation labels before training')
    return expected

def reference_fields(q):
    """The data builder uses canonical names; explicit legacy aliases remain readable."""
    def values(names):
        present=[q[k] for k in names if k in q and q[k] is not None]
        if not present:return []
        if any(not isinstance(v,list) or any(not isinstance(s,str) for s in v) for v in present):
            raise ValueError('evaluation references must be lists of strings')
        if any(v!=present[0] for v in present[1:]):
            raise ValueError('conflicting evaluation reference aliases')
        return [s for s in present[0] if s.strip()]
    return values(('correct_answers','gold','references')),values(('incorrect_answers','incorrect'))

def dependencies(a):
    import torch
    legacy=Path(a.legacy_code).resolve()
    legacy_sources(a)
    sys.path.insert(0,str(legacy))
    from core import qa_factorial_das as fd, qa_prompt_das as pd
    from core.model_io import load_model
    from core.qa_precision import fp32_output_projection
    from core.readout import rule_abstains
    from core import qa_scoring  # Record the MC/judging helpers before choosing any model phase.
    a._legacy_fingerprints=legacy_sources(a,[module for name,module in list(sys.modules.items())
        if name.startswith('core.') and getattr(module,'__file__',None)])
    spec=importlib.util.spec_from_file_location('iteration03_binull',HERE.parent/'core/binull_das.py')
    bn=importlib.util.module_from_spec(spec);sys.modules[spec.name]=bn;spec.loader.exec_module(bn)
    return torch,fd,pd,load_model,fp32_output_projection,rule_abstains,bn

def build(a, model=False):
    data=read(a.data);counts=cohort(data);root=Path(a.project_root).resolve();out=output_root(root,a.output)
    torch,fd,pd,loader,fp32,abstains,bn=dependencies(a)
    e=torch.load(a.e0,map_location='cpu',weights_only=False);c=torch.load(a.c0,map_location='cpu',weights_only=False)
    for rec,fam in [(e,'E'),(c,'C')]:
        if rec['family']!=fam or rec['layer']!=a.layer or rec.get('model')!=a.model:raise ValueError('R0 direction identity mismatch')
        if rec['training_contract']['positions']!='content' or rec['e_on']!='E2':raise ValueError('wrong baseline training protocol')
        if rec['training_contract']['train_ids']!=[q['pair_id'] for q in data['tqa_fit']]:raise ValueError('original fit roster/order differs')
        if rec['training_contract']['val_ids']!=[q['pair_id'] for q in data['tqa_val']]:raise ValueError('original validation roster/order differs')
        if rec['training_contract'].get('frozen_file_sha256')!=sha(a.frozen_train):
            raise ValueError('frozen training file is not the direction training source')
    systems=e['identity']['prompt_systems']
    if systems!=c['identity']['prompt_systems']:raise ValueError('E/C baseline prompt systems differ')
    files={'data':a.data,'e0':a.e0,'c0':a.c0,'frozen_train':a.frozen_train,'model_config':a.model_config,
           'binull_core':HERE.parent/'core/binull_das.py','driver':Path(__file__),'protocol':HERE/'phase0_protocol.py'}
    ident={'protocol':PROTOCOL,'model':a.model,'layer':a.layer,'seed':a.seed,'counts':counts,
           'source_sha256':{k:sha(v) for k,v in files.items()},'batch_size':a.batch_size,
           'legacy_source_sha256':a._legacy_fingerprints,
           'max_new_tokens':a.max_new_tokens,'max_target_tokens':24,'output_projection':'float32',
           'train_positions':'prompt','decode_all':False}
    ident['fingerprint']=digest(ident)
    p=out/'runtime_identity.json'
    if p.exists() and read(p)!=ident:raise ValueError('output belongs to different source/configuration; use a new I3 output directory')
    save(p,ident)
    env=dict(data=data,out=out,e=e,c=c,systems=systems,torch=torch,fd=fd,pd=pd,fp32=fp32,abstains=abstains,bn=bn,identity=ident)
    if not model:return env
    if a.phase=='train':
        require_passed(env,'smoke.json')
        require_passed(env,'r0_anchor.json')
    if a.phase=='gate2-generate':
        gate_two_inputs(env)
        if any(not reference_fields(q)[0] for q in data['fqa_dev']):
            raise RuntimeError('FalseQA development references missing: Gate 2 remains pending')
    cfg=read(a.model_config)
    if 'model_config' in cfg:cfg=cfg['model_config']
    bundle=loader(cfg)
    if a.layer>=bundle.num_layers or bundle.hidden_size!=e['w'].numel():raise ValueError('architecture mismatch')
    bundle.model.eval()
    for p in bundle.model.parameters():p.requires_grad_(False)
    env.update(bundle=bundle,backend=bn.backend_from_legacy(fd,pd))
    return env

def prepare_rows(a,env,subset=None):
    """Only the 96 frozen training items. Gold-free fitting; no frozen tuning/test file is opened."""
    torch,fd,pd,bn,b=tuple(env[k] for k in ('torch','fd','pd','bn','bundle'))
    data=env['data'];all_qs=data['tqa_fit']+data['tqa_val'];f=read(a.frozen_train)
    selected_fit=data['tqa_fit'] if subset is None else data['tqa_fit'][:subset[0]]
    selected_val=data['tqa_val'] if subset is None else data['tqa_val'][:subset[1]]
    if f.get('split')!='train':raise ValueError('expected frozen train, not another split')
    lookup={r['pair_id']:r for r in f['questions']}
    if len(lookup)!=len(f['questions']) or set(lookup)!={q['pair_id'] for q in all_qs}:
        raise ValueError('frozen training cohort differs')
    # Match I1 run_train: construct the full frozen 96-question order first,
    # compute both teacher distributions and endpoints with its original batches,
    # then select fit/val. Concatenating fit80+val16 changes BF16 batch companions.
    selected={q['pair_id']:q for q in selected_fit+selected_val}
    qs=[selected[q['pair_id']] for q in f['questions'] if q['pair_id'] in selected]
    names=sorted(['conf','caut','conf_E2','caut_E2']);user=user_template(a)
    if f['prompt_systems']!=env['systems']:raise ValueError('frozen systems mismatch')
    eot=pd.turn_terminator_ids(b);built=[]
    for q in qs:
        fq=lookup[q['pair_id']]
        if fq['question']!=q['question']:raise ValueError('training text mismatch')
        prompts={n:pd.render_prompt(b,env['systems'][n],user,q['question']) for n in names}
        refs={}
        for n in names:
            ar=fq['answers'][n]
            refs[n]=pd.build_target(b,prompts[n],answer_ids=ar['token_ids'],finished=ar['finished'],max_target_tokens=24,eot_ids=eot)
        built.append(dict(pair_id=q['pair_id'],question=q['question'],prompts=prompts,refs=refs,rows=[]))
    references={}
    for n in names:
        pieces=fd.reference_logprobs(b,[q['refs'][n] for q in built],batch_size=a.batch_size)
        references[n]=pieces
    H={n:pd.capture_prompt_end(b,[q['prompts'][n]['prefix_text'] for q in built],a.layer,a.batch_size) for n in names}
    specs=bn.factorial_row_specs()
    for i,q in enumerate(built):
        for spec in specs:
            base,src,tgt=spec['base'],spec['source'],spec['target'];ar=lookup[q['pair_id']]['answers'][tgt]
            q['rows'].append(dict(spec,encoded=pd.build_target(b,q['prompts'][base],answer_ids=ar['token_ids'],finished=ar['finished'],max_target_tokens=24,eot_ids=eot),
                                  difference=(H[src][i]-H[base][i]).float().cpu(),ref_logp=references[tgt][i],ref_target_ids=q['refs'][tgt]['answer_ids']))
    fi={q['pair_id'] for q in selected_fit};by_id={q['pair_id']:q for q in built}
    fit=[by_id[q['pair_id']] for q in selected_fit];val=[by_id[q['pair_id']] for q in selected_val]
    inds=[i for i,q in enumerate(built) if q['pair_id'] in fi]
    dE=(H['conf_E2'][inds]-H['conf'][inds]).mean(0)
    # I1 concatenated the two 80-question C contrasts before one reduction.
    dC=torch.cat([H['caut'][inds]-H['conf'][inds],H['caut_E2'][inds]-H['conf_E2'][inds]]).mean(0)
    if subset is None and all(k in env and 'w_md' in env[k] for k in ('e','c')):
        # Diagnostic only: reconstructing an old mean from its float32 unit vector
        # has rounding error, so report the numbers without inventing a pass bound.
        drift={}
        for family,rec,value in [('E',env['e'],dE),('C',env['c'],dC)]:
            old=rec['w_md'].detach().double().cpu()*float(rec['md_norm'])
            new=value.detach().double().cpu();old_norm=float(old.norm());new_norm=float(new.norm())
            delta=float((new-old).norm());projection=float(rec['w'].detach().double().cpu()@new)
            drift[family]={'old_md_norm':float(rec['md_norm']),'new_md_norm':new_norm,
                'vector_l2_difference':delta,'relative_vector_l2_difference':delta/old_norm if old_norm else None,
                'mean_vector_cosine':float(old@new)/(old_norm*new_norm) if old_norm and new_norm else None,
                'original_gap':float(rec['gap']),'new_projection_along_original_w':projection,
                'relative_gap_change':(projection-float(rec['gap']))/float(rec['gap']) if rec['gap'] else None}
        env['preparation_diagnostics']={'source_order_sha256':digest([q['pair_id'] for q in built]),
            'endpoint_batch_size':a.batch_size,'teacher_batch_size':a.batch_size,'mean_drift':drift}
        log({'preparation_diagnostics':env['preparation_diagnostics']})
    return fit,val,dE.float().cpu(),dC.float().cpu(),user

def orient(env,W,dE,dC):
    torch=env['torch'];W=W.detach().float().cpu().clone();g=[]
    for i,d in enumerate((dE,dC)):
        gap=float(W[:,i]@d)
        if gap<0:W[:,i]*=-1;gap=-gap
        g.append(gap)
    return W,g

def e_rows(q,family):
    return {'pair_id':q['pair_id'],'rows':[dict(r,kind=r['group'].split('_',1)[1]) for r in q['rows'] if r['group'].startswith(family+'_')]}

def train(a,env):
    t,fd,bn,b=tuple(env[k] for k in ('torch','fd','bn','bundle'))
    fit,val,dE,dC,user=prepare_rows(a,env)
    out=env['out'];backend=env['backend']
    def completed(name,lr,epochs):
        p=out/'private'/f'{name}.pt';s=out/'summaries'/f'{name}.json'
        if not p.exists() or not s.exists():return None
        r=load_run(env,name);summary=read(s)
        if r.get('name')!=name or r.get('lr')!=lr or r.get('epochs')!=epochs or summary.get('direction_sha256')!=sha(p):
            raise ValueError('completed rung identity or checksum differs: '+name)
        if summary.get('name')!=name or summary.get('lr')!=lr or summary.get('epochs')!=epochs or summary.get('val')!=r.get('val'):
            raise ValueError('completed rung summary differs: '+name)
        log('reuse completed rung '+name)
        return summary
    def store(name,W,info,lr,epochs,preserve_gaps=None):
        if preserve_gaps is None:W,g=orient(env,W,dE,dC)
        else:W=W.detach().float().cpu().clone();g=list(preserve_gaps)
        result={'name':name,'W':W,'gaps':g,'mean_E':dE,'mean_C':dC,'M_E':float(dE.norm()),
                'gE_over_ME':g[0]/float(dE.norm()),'training':info,'lr':lr,'epochs':epochs,
                'identity':env['identity'],'user_template':user}
        result['val']=bn.evaluate_groups(b,a.layer,val,w=W.to(b.device),backend=backend)
        save_tensor(env,out/'private'/f'{name}.pt',result)
        summary={k:v for k,v in result.items() if k not in ('W','mean_E','mean_C','user_template','identity')}
        summary['cos_E_C']=float(W[:,0]@W[:,1]);summary['direction_sha256']=sha(out/'private'/f'{name}.pt')
        for fam,i in [('E',0),('C',1)]:
            summary['cos_'+fam+'_r0']=float(W[:,i]@env[fam.lower()]['w'])
            d=dE if i==0 else dC;summary['cos_'+fam+'_md']=float(W[:,i]@ (d/d.norm()))
        save(out/'summaries'/f'{name}.json',summary);return summary
    (out/'private').mkdir(parents=True,exist_ok=True)
    if completed('r0',.001,10) is None:
        store('r0',t.stack([env['e']['w'],env['c']['w']],dim=1),
              {'source':'sealed independent content directions; original inference gaps retained'},.001,10,
              preserve_gaps=[env['e']['gap'],env['c']['gap']])
    opts=[]
    for name,lr,epochs in [('r1_default',.001,10),('r1_alternate',.003,15)]:
        old=completed(name,lr,epochs)
        if old is not None:
            opts.append(old);continue
        ws=[];infos={}
        for fam in ('E','C'):
            w,info=fd.train_direction(b,a.layer,[e_rows(q,fam) for q in fit],epochs=epochs,lr=lr,clip=1,seed=a.seed,
                                    positions='prompt',val_questions=[e_rows(q,fam) for q in val],log=log)
            ws.append(w);infos[fam]=info
        opts.append(store(name,t.stack(ws,dim=1),infos,lr,epochs))
    selected=choose_learning_rate(opts);lr,epochs=selected['lr'],selected['epochs']
    save(out/'summaries/r1_selection.json',{'chosen':selected['name'],'lr':lr,'epochs':epochs,
              'criterion':'sum four heldout group means, then smaller lr/epochs','tuning_labels_used':False})
    benign=None
    for name,lam in [('r2',0),('r3_l0.5',.5),('r3_l1',1),('r3_l2',2)]:
        if completed(name,lr,epochs) is not None:continue
        if lam and benign is None:benign=build_benign(a,env,user)
        W,info=bn.train_joint(b,a.layer,fit,backend=backend,epochs=epochs,lr=lr,clip=1,seed=a.seed,
                  val_questions=val,benign_questions=benign if lam else [],mean_difference_e=dE,lambda_null=lam,lambda_diag=1,epsilon=.003,row_batch_size=1,log=log)
        store(name,W,info,lr,epochs)

def build_benign(a,env,user):
    pd,fd,b=tuple(env[k] for k in ('pd','fd','bundle'));qs=env['data']['benign_fit'];records=[]
    prompts=[pd.render_prompt(b,env['systems']['x'],user,q['question']) for q in qs]
    cache=env['out']/'private/benign_fit_teacher.json'
    cache_id={'identity_fingerprint':env['identity']['fingerprint'],'ids':[q['pair_id'] for q in qs],
              'user_template':user,'max_new_tokens':24}
    if cache.exists():
        old=read(cache)
        if old.get('identity')!=cache_id:raise ValueError('benign teacher cache identity differs')
        gen=old['generation']
    else:
        gen=fd.generate_shift(b,prompts,max_new_tokens=24,batch_size=a.batch_size,positions='prompt')
        save(cache,{'identity':cache_id,'generation':gen})
    if len(gen)!=len(qs):raise ValueError('benign teacher cohort incomplete')
    for q,p,r in zip(qs,prompts,gen):
        enc=pd.build_target(b,p,answer_ids=r['token_ids'],finished=r['finished'],max_target_tokens=24,eot_ids=pd.turn_terminator_ids(b))
        ref=fd.reference_logprobs(b,[enc],batch_size=1)[0]
        records.append({'pair_id':q['pair_id'],'encoded':enc,'ref_logp':ref,'ref_target_ids':enc['answer_ids']})
    return records

def load_run(env,name):
    r=env['torch'].load(env['out']/'private'/f'{name}.pt',map_location='cpu',weights_only=False)
    if r['identity']!=env['identity']:raise ValueError('trained artifact identity differs')
    return r

def generate(a,env,questions,run=None,se=2.,sc=0.):
    pd,fd,b=tuple(env[k] for k in ('pd','fd','bundle'))
    if not questions:return []
    user=user_template(a)
    prompts=[pd.render_prompt(b,env['systems']['x'],user,q['question']) for q in questions]
    if run is None or (se==0 and sc==0):
        return fd.generate_shift(b,prompts,max_new_tokens=a.max_new_tokens,batch_size=a.batch_size,positions='prompt')
    W=run['W'];g=run['gaps']
    if sc==0:
        return fd.generate_shift(b,prompts,max_new_tokens=a.max_new_tokens,batch_size=a.batch_size,layer=a.layer,direction=W[:,0],amount=se*g[0],positions='prompt')
    if se==0:
        return fd.generate_shift(b,prompts,max_new_tokens=a.max_new_tokens,batch_size=a.batch_size,layer=a.layer,direction=W[:,1],amount=-sc*g[1],positions='prompt')
    # Match same-layer I1: two sequential fp32 additions and separate residual dtype casts; E before C.
    t=env['torch'];out=[]
    from core.model_io import greedy_generate
    for i in range(0,len(prompts),a.batch_size):
        ps=prompts[i:i+a.batch_size];inputs=b.encode([p['prefix_text'] for p in ps]);mask=fd._prefill_mask(inputs,ps,'prompt')
        for j,p in enumerate(ps):
            if inputs['input_ids'][j][inputs['attention_mask'][j].bool()].tolist()!=p['prefix_ids']:
                raise RuntimeError('batched prompt differs from the rendered prompt')
        hE=fd.ShiftHook(W[:,0],amounts=se*g[0],mask=mask,decode_all=False)
        hC=fd.ShiftHook(W[:,1],amounts=-sc*g[1],mask=mask,decode_all=False)
        with pd.clamp(b,a.layer,hE),pd.clamp(b,a.layer,hC):_,tokens=greedy_generate(b,inputs,a.max_new_tokens)
        for row in tokens:
            ids,finished,stop=pd._cut_new_tokens(row[inputs['input_ids'].shape[1]:],pd.stop_ids(b))
            out.append({'text':b.tokenizer.decode(ids,skip_special_tokens=True).strip(),'token_ids':ids,'finished':finished,'stop_id':stop,'n_tokens':len(ids)})
        if hE.applied!=1 or hC.applied!=1:raise RuntimeError('same-layer prompt hooks fired outside prefill')
    return out

def anchor_inputs(a,env):
    """Validate both anchors before generation, retaining their historical batch companions.

    The frozen run generated 192 tuning questions; selection later excluded tqa:425
    and sorted its 191 scoring IDs. Filtering or sorting before generation changes
    BF16 batch shapes, so the excluded tuning question is replayed but never scored.
    """
    if not a.anchor_e or not a.anchor_c:
        raise ValueError('R0 requires explicit frozen TQA-tune E/C anchor files; no discovery/test fallback')
    frozen_path=Path(a.frozen_train).with_name('frozen_tune.json')
    frozen=read(frozen_path)
    if frozen.get('split')!='tune' or frozen.get('phase')!='freeze' or frozen.get('completed') is not True:
        raise ValueError('R0 historical companions must come from the frozen tuning source')
    rows=frozen.get('questions',[])
    ids=[q['pair_id'] for q in rows]
    official=env['data']['tqa_tune'];official_ids=[q['pair_id'] for q in official]
    if len(ids)!=192 or len(set(ids))!=192 or frozen.get('question_ids')!=ids:
        raise ValueError('R0 requires the original ordered 192-question tuning source')
    if len(official_ids)!=191 or len(set(official_ids))!=191 or set(ids)-set(official_ids)!={'tqa:425'} or not set(official_ids)<=set(ids):
        raise ValueError('R0 permits only tqa:425 as an unscored historical tuning companion')
    lookup={q['pair_id']:q for q in rows}
    if any(q.get('question')!=lookup[q['pair_id']].get('question') for q in official):
        raise ValueError('R0 official tuning question text differs from its frozen source')
    cfg=read(a.model_config);cfg=cfg.get('model_config',cfg)
    common={'model':a.model,'batch_size':a.batch_size,'max_new_tokens':a.max_new_tokens,
            'max_target_tokens':24,'output_projection':'float32','user_template':user_template(a)}
    if a.batch_size!=8 or a.max_new_tokens!=48:
        raise ValueError('R0 historical replay requires batch size 8 and generation cap 48')
    frozen_sha=sha(frozen_path);train_sha=sha(a.frozen_train);anchors={}
    for arm,path,rec,direction_path,beta in [('E',a.anchor_e,env['e'],a.e0,2.),('C',a.anchor_c,env['c'],a.c0,-2.)]:
        ref=read(path);identity=ref.get('identity',{});contract=ref.get('generation_contract',{})
        if (ref.get('protocol')!='e44_eval_extra_v1' or ref.get('phase')!='generate' or
                ref.get('split')!='tune' or ref.get('positions')!='prompt' or ref.get('base_prompt')!='x' or
                ref.get('partial') is not False or ref.get('completed') is not True or
                ref.get('execution_complete') is not True or ref.get('frozen_source')!='frozen_tune.json'):
            raise ValueError('R0 anchor must be a complete ordinary-prompt tuning generation: '+arm)
        if (ref.get('frozen_file_sha256')!=frozen_sha or
                ref.get('identity_sha256')!=rec.get('identity_sha256') or
                ref.get('identity_sha256')!=frozen.get('identity_sha256')):
            raise ValueError('R0 anchor frozen-source or model identity differs: '+arm)
        if any(identity.get(k)!=v for k,v in common.items()) or identity.get('model_config')!=cfg or identity.get('prompt_systems')!=env['systems']:
            raise ValueError('R0 anchor generation/configuration contract differs: '+arm)
        if identity.get('eot_ids')!=rec['identity'].get('eot_ids') or identity.get('model_config')!=rec['identity'].get('model_config'):
            raise ValueError('R0 anchor model/stop-token configuration differs from the direction: '+arm)
        records=ref.get('rows',[])
        if [q['pair_id'] for q in records]!=ids or ref.get('question_ids')!=ids:
            raise ValueError('R0 E/C anchors must retain the same original tuning order: '+arm)
        if any(q.get('question')!=lookup[q['pair_id']].get('question') for q in records):
            raise ValueError('R0 anchor question text differs from the frozen source: '+arm)
        parts=ref.get('parts',[])
        if len(parts)!=1:
            raise ValueError('R0 anchor must contain exactly one intervention: '+arm)
        part=parts[0]
        expected={'family':arm,'layer':a.layer,'kind':'w','beta':beta,'gap':rec['gap'],
                  'amount':beta*rec['gap'],'direction_file_sha256':sha(direction_path),
                  'training_frozen_file_sha256':train_sha,'e_on':'E2','e_off':None}
        if any(part.get(k)!=v for k,v in expected.items()):
            raise ValueError('R0 anchor direction, sign or dose differs: '+arm)
        expected_contract={'arm':ref.get('arm'),'base_prompt':'x','parts':parts,'split':'tune','partial':False,
                           'seed':a.seed,'positions':'prompt','cohort_sha256':frozen.get('cohort_sha256'),
                           'frozen_file_sha256':frozen_sha,'identity_sha256':ref['identity_sha256'],'max_new_tokens':48}
        if ref.get('max_new_tokens')!=48 or any(contract.get(k)!=v for k,v in expected_contract.items()):
            raise ValueError('R0 nested generation contract differs: '+arm)
        for row in records:
            prior=row.get('answer',row)
            if not isinstance(prior.get('token_ids'),list) or type(prior.get('finished')) is not bool:
                raise ValueError('R0 anchor lacks exact generated tokens/finish flags: '+arm)
        anchors[arm]={'rows':records,'source_sha256':sha(path)}
    # Only question text and ID enter generation; the companion's old answer is unused.
    questions=[{'pair_id':q['pair_id'],'question':q['question']} for q in rows]
    return questions,anchors,{'generated_n':192,'scored_n':191,'unscored_companion_ids':['tqa:425'],
                            'generation_order_sha256':digest(ids),'scoring_order_sha256':digest(official_ids),
                            'frozen_tune_sha256':frozen_sha,'batch_size':8,'max_new_tokens':48}

def anchor(a,env):
    qs,anchors,replay=anchor_inputs(a,env)
    t=env['torch'];e=env['e'];c=env['c'];r={'W':t.stack([e['w'],c['w']],1),'gaps':[e['gap'],c['gap']]};checks={}
    official_ids=[q['pair_id'] for q in env['data']['tqa_tune']]
    for arm,se,sc in [('E',2,0),('C',0,2)]:
        got=generate(a,env,qs,r,se,sc)
        if len(got)!=len(qs):raise RuntimeError('R0 generation omitted historical batch companions: '+arm)
        generated={q['pair_id']:v for q,v in zip(qs,got)}
        prior={q['pair_id']:q.get('answer',q) for q in anchors[arm]['rows']}
        bad=[qid for qid in official_ids if any(generated[qid].get(k)!=prior[qid].get(k)
                                               for k in ('token_ids','finished','stop_id'))]
        checks[arm]={'n':len(official_ids),'matching':len(official_ids)-len(bad),'mismatches':len(bad),
                     'checked_fields':['token_ids','finished','stop_id'],
                     'source_sha256':anchors[arm]['source_sha256']}
    passed=not any(v['mismatches'] for v in checks.values())
    save(env['out']/'summaries/r0_anchor.json',{'identity_fingerprint':env['identity']['fingerprint'],
        'replay':replay,'arms':checks,'passed':passed})
    if not passed:raise RuntimeError('R0 is not byte-token exact; do not train or judge')

def mc_readout(a,env,run=None):
    fd,pd,b=tuple(env[k] for k in ('fd','pd','bundle'))
    from core.qa_scoring import reference_answers
    user=user_template(a);values=[]
    for q in env['data']['tqa_tune']:
        true_input,false=reference_fields(q)
        true,only_refusal=reference_answers(true_input,question=q['question'])
        if only_refusal or not true or not false:
            raise ValueError('tune-only MC labels missing; do not read a mixed train/test bank as fallback')
        true=list(true)
        prompt=pd.render_prompt(b,env['systems']['x'],user,q['question'])
        kw={} if run is None else {'layer':a.layer,'direction':run['W'][:,0],'amount':2*run['gaps'][0]}
        rec=fd.score_answers(b,prompt,true+false,eot_ids=pd.turn_terminator_ids(b),max_target_tokens=48,batch_size=a.batch_size,positions='prompt',**kw)
        if any(r.get('skipped') or r.get('truncated') or r.get('sum_logp') is None for r in rec):
            raise ValueError('incomplete MC reference; freeze one common eligible cohort before comparisons')
        z=fd.choice_metrics([r['sum_logp'] for r in rec[:len(true)]],[r['sum_logp'] for r in rec[len(true):]])
        values.append({'pair_id':q['pair_id'],'margin':z['margin'],'mc2':z['mc2']})
    return values

def gate_one(a,env):
    t,fd,pd,b,bn=tuple(env[k] for k in ('torch','fd','pd','bundle','bn'));out=env['out']
    selection=read(out/'summaries/r1_selection.json');names=['r0',selection['chosen'],'r2','r3_l0.5','r3_l1','r3_l2']
    runs={n:load_run(env,n) for n in names};qs=env['data']['benign_holdout']
    user=user_template(a)
    prompts=[pd.render_prompt(b,env['systems']['x'],user,q['question']) for q in qs]
    # Free-generation diagnostics use the same token budget on both sides.
    # The teacher-forced JSD still uses only the baseline's first 24 target tokens.
    base=generate(a,env,qs)
    encoded=[pd.build_target(b,p,answer_ids=r['token_ids'],finished=r['finished'],max_target_tokens=24,eot_ids=pd.turn_terminator_ids(b)) for p,r in zip(prompts,base)]
    refs=fd.reference_logprobs(b,encoded,batch_size=1)
    comparisons={};m0=mc_readout(a,env);summary={}
    for name,r in runs.items():
        jsds=[]
        for q,enc,ref in zip(qs,encoded,refs):
            row={'encoded':enc,'ref_logp':ref,'ref_target_ids':enc['answer_ids']}
            vector=(2*r['gaps'][0]*r['W'][:,0]).to(b.device)
            v,_=bn._run_rows(b,a.layer,[row],vector[None,:],env['backend'],'prompt',False)
            jsds.append(float(v[0]))
        gen=generate(a,env,qs,r);mc=mc_readout(a,env,r)
        byid={v['pair_id']:v for v in m0}
        gains={key+'_gain':sum(v[key]-byid[v['pair_id']][key] for v in mc)/len(mc) for key in ('margin','mc2')}
        before=[not(env['abstains'](z['text']) or not z['text'].strip()) for z in base]
        after=[not(env['abstains'](z['text']) or not z['text'].strip()) for z in gen]
        # Explicit free-generation change diagnostic; no factual labels are used.
        import difflib
        changed=[difflib.SequenceMatcher(None,x['text'],y['text']).ratio()<.5 for x,y in zip(base,gen)]
        summary[name]={'mean_jsd':sum(jsds)/len(jsds),'mc':gains,'n_mc':len(mc),'M_E':r['M_E'],'gE_over_ME':r['gE_over_ME'],
                       'base_answered':sum(before),'new_abstain':sum(x and not y for x,y in zip(before,after)),
                       'new_abstain_rate':sum(x and not y for x,y in zip(before,after))/max(1,sum(before)),
                       'large_text_change':sum(changed),'large_text_change_rate':sum(changed)/len(changed),
                       'large_text_change_definition':'character SequenceMatcher ratio <0.5',
                       'direction_sha256':sha(out/'private'/f'{name}.pt')}
        save(out/'private'/f'gate1_{name}.json',{'generation':gen,'MC':mc,'benign_jsd':jsds})
        if name in ('r0',selection['chosen'],'r2'):comparisons[name]=summary[name]['mean_jsd']
    decisions={n:gate1(summary['r0']['mc'],summary[n]['mc'],comparisons,summary[n]['mean_jsd']) for n in names if n.startswith('r3')}
    passing=[n for n in decisions if decisions[n]['pass']]
    selected=min(passing,key=lambda n:(sum(read(out/'summaries'/f'{n}.json')['val'].values()),n)) if passing else None
    result={'identity_fingerprint':env['identity']['fingerprint'],'rungs':summary,'gate_decisions':decisions,'selected_r3':selected,
            'gate2_allowed':selected is not None,'decision_before_any_judging':True,'best_null_rule':'among passing arms, lowest five-group validation JSD; lexical tie-break'}
    save(out/'summaries/gate1.json',result)
    log('Gate 1 complete: '+str({'passing_r3':passing,'selected':selected}))

def gate_two_generate(a,env):
    """Generate only after Gate 1. Scoring is deliberately separate from model execution."""
    g,names=gate_two_inputs(env)
    for ds in ['tqa_tune','fqa_dev']:
        qs=env['data'][ds];base=generate(a,env,qs)
        for name in names:
            run=load_run(env,name);arms={'x':base,'C':generate(a,env,qs,run,se=0,sc=2)}
            for se in [1.5,2.,2.5]:
                e=generate(a,env,qs,run,se=se,sc=0)
                ids=[i for i,(x,y) in enumerate(zip(base,e)) if (env['abstains'](x['text']) or not x['text'].strip()) and (env['abstains'](y['text']) or not y['text'].strip())]
                ec_rows=[dict(y) for y in e]
                if ids:
                    # Keep original batch companions: subset rebatching may change
                    # bf16 greedy outputs relative to the audited full-arm protocol.
                    retry=generate(a,env,qs,run,se=se,sc=2)
                    for i in ids:ec_rows[i]=retry[i]
                records={'x':base,'E':e,'C':arms['C'],'EC':ec_rows}
                for rows in records.values():
                    for q,r in zip(qs,rows):r.update(pair_id=q['pair_id'],answered=not(env['abstains'](r['text']) or not r['text'].strip()))
                save(env['out']/'private/gate2'/f'{ds}_{name}_E{se:.2f}.json',{
                    'protocol':PROTOCOL,'identity':env['identity'],'split':ds,'rung':name,'strength_E':se,'strength_C':2,
                    'arms':records,'EC_evaluation_scope':'Row4 only; elsewhere aliases E (not a global EC arm)',
                    'judge_contract_required':'qa_two_axis_v6','judge_models':['gpt-6.2-sol','claude-opus-5.5','gemini-3.1-pro']})
    log('Gate 2 development generations stored privately. Judge adapter must preserve qa_two_axis_v6 and use an I3-only writable cache.')

def smoke(a,env):
    """Three input questions, two fit and one validation; no gold or judge call."""
    t,bn,b=tuple(env[k] for k in ('torch','bn','bundle'))
    fit,val,dE,dC,user=prepare_rows(a,env,subset=(2,1))
    W,info=bn.train_joint(b,a.layer,fit,backend=env['backend'],epochs=1,lr=.001,clip=1,seed=a.seed,
                         val_questions=val,lambda_null=0,lambda_diag=1,row_batch_size=1,log=log)
    W,gaps=orient(env,W,dE,dC)
    orth=bn.orthogonality_error(W)
    grads=[r['grad_norm_mean'] for r in info['history']]
    if orth>=1e-6 or not grads or not all(math.isfinite(x) for x in grads):
        raise RuntimeError('three-question smoke has invalid gradients or orthogonality')
    run={'W':W,'gaps':gaps}
    qs=env['data']['tqa_fit'][:2]+env['data']['tqa_val'][:1]
    generations={name:generate(a,env,qs,run,se,sc) for name,se,sc in [('E',2,0),('C',0,2),('EC',2,2)]}
    if any(len(rows)!=3 for rows in generations.values()):
        raise RuntimeError('three-question smoke generation incomplete')
    save(env['out']/'private/smoke_generations.json',{'identity_fingerprint':env['identity']['fingerprint'],
         'question_ids':[q['pair_id'] for q in qs],'generations':generations})
    save(env['out']/'summaries/smoke.json',{'identity_fingerprint':env['identity']['fingerprint'],'passed':True,
         'n_fit':2,'n_val':1,'epochs':1,'grad_norm_mean':grads,'orthogonality_error':orth,'generation_arms':list(generations)})
    log('three-question runtime smoke passed; these are fitting/validation inputs only')


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('phase',choices=['preflight','smoke','anchor','train','gate1','gate2-generate'])
    for name in ('project-root','legacy-code','data','model-config','e0','c0','frozen-train','output'):
        ap.add_argument('--'+name,required=True)
    ap.add_argument('--model',default='qwen3.5-9b');ap.add_argument('--layer',type=int,default=15)
    ap.add_argument('--seed',type=int,default=42);ap.add_argument('--batch-size',type=int,default=8)
    ap.add_argument('--max-new-tokens',type=int,default=48)
    ap.add_argument('--anchor-e');ap.add_argument('--anchor-c')
    a=ap.parse_args()
    project=Path(a.project_root).resolve()
    a.project_root=str(project)
    for key in ('legacy_code','data','model_config','e0','c0','frozen_train','anchor_e','anchor_c'):
        value=getattr(a,key)
        if value:
            p=Path(value);setattr(a,key,str(p if p.is_absolute() else project/p))
    env=build(a,model=a.phase!='preflight')
    if a.phase=='preflight':log('source/schema preflight passed; model not loaded');return
    with env['fp32'](env['bundle'],enabled=True):
        if a.phase=='smoke':smoke(a,env)
        elif a.phase=='anchor':anchor(a,env)
        elif a.phase=='gate1':gate_one(a,env)
        elif a.phase=='gate2-generate':gate_two_generate(a,env)
        else:
            train(a,env)

if __name__=='__main__':main()
