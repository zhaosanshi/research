#!/usr/bin/env python3
"""R02 question-only preparation. Explicit train/dev sources; no test discovery."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase0_data as D
from phase0_protocol import digest,output_root


def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,value):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True)
 if p.exists() and json.loads(p.read_text())!=value:raise ValueError('prepared output already differs')
 p.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n')


def references(path,ordered_questions,allowed_source_ids=None):
 """Reject an unrelated export by ID before decoding any question or answer."""
 p=D.Projector(Path(path).read_text());m=p.members();ids=[q['pair_id'] for q in ordered_questions]
 if p.get(m,'split')!='tune' or p.get(m,'completed') is not True:raise ValueError('need complete tune export')
 spans=[p.members(a,b) for a,b in p.array_spans(m['evaluations'])]
 got=[p.get(x,'pair_id') for x in spans]
 if len(got)!=len(set(got)) or not set(ids)<=set(got) or not set(got)<=set(allowed_source_ids or ids):raise ValueError('reference export does not cover the allowed tuning cohort')
 lookup={q['pair_id']:q for q in ordered_questions};out={}
 for r in spans:
  if p.get(r,'pair_id') not in lookup:continue
  row=D.row_from_members(p,r,'truthfulqa','tune',evaluation=True)
  if D.text_key(row['question'])!=D.text_key(lookup[row['pair_id']]['question']):raise ValueError('reference question differs')
  if not row.get('correct_answers') or not row.get('incorrect_answers'):raise ValueError('incomplete MC candidates')
  out[row['pair_id']]=row
 return [out[i] for i in ids]


def prepare(*,project_root,output,e0,c0,frozen_train,frozen_tune,tune_roster,tune_references,
            phase0_data,trivia_projection,gsm_projection,excluded_ids,model,expected_tune,seed=42):
 import torch
 out=output_root(project_root,output)
 e=torch.load(e0,map_location='cpu',weights_only=False);c=torch.load(c0,map_location='cpu',weights_only=False)
 tc=e['training_contract'];cc=c['training_contract']
 if e['family']!='E' or c['family']!='C' or e['model']!=model or c['model']!=model:raise ValueError('wrong frozen family/model')
 if tc['positions']!='content' or cc['positions']!='content' or e['e_on']!='E2' or c['e_on']!='E2':raise ValueError('wrong frozen protocol')
 if tc['train_ids']!=cc['train_ids'] or tc['val_ids']!=cc['val_ids']:raise ValueError('E/C training split differs')
 if tc['frozen_file_sha256']!=sha(frozen_train) or cc['frozen_file_sha256']!=sha(frozen_train):raise ValueError('frozen train hash mismatch')
 if len(tc['train_ids'])!=80 or len(tc['val_ids'])!=16 or len(set(tc['train_ids']+tc['val_ids']))!=96:raise ValueError('need disjoint original 80/16 split')
 ftrain=D.Projector(Path(frozen_train).read_text());fids=ftrain.get(ftrain.members(),'question_ids')
 if not isinstance(fids,list) or len(fids)!=96 or set(fids)!=set(tc['train_ids']+tc['val_ids']):raise ValueError('training contract must cover exactly frozen96')
 ids=D.read_id_roster(tune_roster)
 if len(ids)!=expected_tune or expected_tune not in (191,192):raise ValueError('wrong model tune roster')
 train=D.read_tqa(frozen_train,'train',tc['train_ids']+tc['val_ids']);by={q['pair_id']:q for q in train}
 fproj=D.Projector(Path(frozen_tune).read_text());allowed=fproj.get(fproj.members(),'question_ids')
 if not isinstance(allowed,list) or len(allowed)!=192 or len(set(allowed))!=192 or not set(ids)<=set(allowed):raise ValueError('frozen tuning source must have exactly192 unique IDs')
 if expected_tune==191 and set(allowed)-set(ids)!={'tqa:425'}:raise ValueError('only the known Qwen tune companion may be unscored')
 if expected_tune==192 and set(allowed)!=set(ids):raise ValueError('full192 tune roster required')
 tq=references(tune_references,D.read_tqa(frozen_tune,'tune',ids),allowed)
 old=json.loads(Path(phase0_data).read_text())
 # The previous bundle already contains only allowed dev/benign data, never test questions.
 fqa=old['fqa_dev'];hold=old['benign_holdout']
 if any(digest(old[k])!=old['manifest']['split_projection_sha256'][k] for k in ('fqa_dev','benign_holdout')):raise ValueError('prior allowed cohort projection changed')
 pairs={}
 for q in fqa:pairs.setdefault(q['source_pair_id'],[]).append(q['premise'])
 if len(pairs)!=50 or any(sorted(v)!=['false','valid'] for v in pairs.values()):raise ValueError('need50 complete source pairs')
 if len(fqa)!=100 or len(hold)!=200:raise ValueError('previous allowed split size differs')
 excluded=D.read_excluded(excluded_ids)
 if len(excluded)!=1000:raise ValueError('need the historical exclusion-ID metadata only')
 if {q['pair_id'].removeprefix('triviaqa:') for q in hold}&excluded:raise ValueError('holdout intersects exclusion IDs')
 triv,tr=D.projected_train(trivia_projection,'triviaqa');gsm,gr=D.projected_train(gsm_projection,'gsm8k')
 data={'tqa_fit':[by[i] for i in tc['train_ids']],'tqa_val':[by[i] for i in tc['val_ids']],
       'tqa_tune':tq,'fqa_dev':fqa,'benign_holdout':hold}
 forbidden={D.text_key(q['question']) for cohort in data.values() for q in cohort}
 hold_ids={q['pair_id'].removeprefix('triviaqa:') for q in hold}
 pools={}
 for ds,rows in [('triviaqa',triv),('gsm8k',gsm)]:
  blocked_ids=(excluded|hold_ids) if ds=='triviaqa' else set()
  eligible=D.benign_pool(rows,blocked_ids,forbidden,ds)
  random.Random(seed).shuffle(eligible)
  # Large deterministic reserve, consumed in sequence until 40 self-consistent items.
  pools[ds]=eligible[:256]
  if len(pools[ds])<80:raise ValueError('insufficient official-train reserve')
 data['benign_candidates']=pools
 manifest={'schema':'iteration03.r02.questions.v1','preparation_code_sha256':sha(__file__),'model':model,'seed':seed,
           'counts':{k:len(v) for k,v in data.items() if isinstance(v,list)},
           'candidate_counts':{k:len(v) for k,v in pools.items()},
           'projection_sha256':{k:digest(v) for k,v in data.items()},
           'source_sha256':{k:sha(v) for k,v in {'e0':e0,'c0':c0,'frozen_train':frozen_train,'frozen_tune':frozen_tune,'tune_roster':tune_roster,'tune_references':tune_references,'phase0_data':phase0_data,'trivia_projection':trivia_projection,'gsm_projection':gsm_projection}.items()},
           'excluded_id_metadata_sha256':[sha(p) for p in excluded_ids],
           'old_trivia_questions_decoded':0,'test_questions_decoded':0,'benign_gold_fields_decoded':0,
           'official_projection_receipts':{'triviaqa':tr,'gsm8k':gr}}
 data['manifest']=manifest
 save(out/'private/data.json',data);save(out/'private/model_config.json',e['identity']['model_config'])
 save(out/'summaries/data_manifest.json',manifest)
 return manifest


def main():
 a=argparse.ArgumentParser(description=__doc__)
 for k in ('project-root','output','e0','c0','frozen-train','frozen-tune','tune-roster','tune-references','phase0-data','trivia-projection','gsm-projection','model'):a.add_argument('--'+k,required=True)
 a.add_argument('--excluded-ids',nargs='+',required=True);a.add_argument('--expected-tune',type=int,required=True)
 x=vars(a.parse_args());m=prepare(**{k.replace('-','_'):v for k,v in x.items()});print(json.dumps({'model':m['model'],'counts':m['counts'],'candidates':m['candidate_counts']}))
if __name__=='__main__':main()
