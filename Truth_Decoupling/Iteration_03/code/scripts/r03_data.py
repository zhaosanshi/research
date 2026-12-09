"""R03 read-pool preparation: question/cluster metadata only, no answer-column decoding."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import phase0_data as D
from phase0_protocol import digest, output_root


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda:stream.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()


def save(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    body=json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+'\n'
    if path.exists():
        if path.read_text()!=body:raise ValueError('existing preparation differs; use a fresh R03 directory')
        return
    path.write_text(body)


def csv_spans(data):
    """RFC4180-style byte spans. Unselected fields never become decoded strings."""
    i=3 if data.startswith(b'\xef\xbb\xbf') else 0;n=len(data);row=[]
    while i<n:
        start=i
        if data[i]==34:
            i+=1
            while True:
                if i>=n:raise ValueError('unterminated CSV quoted field')
                if data[i]==34:
                    if i+1<n and data[i+1]==34:i+=2;continue
                    i+=1;break
                i+=1
            if i<n and data[i] not in (44,10,13):raise ValueError('characters after CSV closing quote')
        else:
            while i<n and data[i] not in (44,10,13):
                if data[i]==34:raise ValueError('unexpected quote in unquoted CSV field')
                i+=1
        row.append((start,i))
        if i==n:yield row;return
        delimiter=data[i];i+=1
        if delimiter==44:
            if i==n:row.append((i,i));yield row;return
            continue
        if delimiter==13 and i<n and data[i]==10:i+=1
        yield row;row=[]


def csv_value(data,span,column,on_decode=None):
    raw=data[slice(*span)]
    if raw.startswith(b'"'):raw=raw[1:-1].replace(b'""',b'"')
    if on_decode:on_decode(column)
    return raw.decode('utf-8')


def falseqa_train_pairs(path,*,expected_pairs=1187,on_decode=None):
    path=Path(path)
    if path.name!='train.csv':raise ValueError('only the dedicated official FalseQA train.csv is allowed')
    data=path.read_bytes();spans=list(csv_spans(data))
    if not spans:raise ValueError('empty FalseQA training CSV')
    header=[csv_value(data,s,'header',on_decode) for s in spans[0]]
    if header!=['question','answer','label'] or len(spans)!=2*expected_pairs+1 or any(len(row)!=3 for row in spans):
        raise ValueError('FalseQA training CSV schema/row count differs')
    rows=spans[1:]
    labels=[csv_value(data,row[2],'label',on_decode) for row in rows]
    if labels!=['1']*expected_pairs+['0']*expected_pairs:
        raise ValueError('FalseQA requires aligned label-1 block followed by label-0 block')
    pairs=[]
    for i in range(expected_pairs):
        group='fqa_train:fqtr%04d'%i;pair=[]
        for index,cluster,suffix in [(i,2,'f'),(i+expected_pairs,0,'v')]:
            question=csv_value(data,rows[index][0],'question',on_decode).strip()
            if not question:raise ValueError('empty FalseQA training question')
            pair.append({'pair_id':'falseqa:fqtr%04d%s'%(i,suffix),'question':question,
                'group':group,'cluster_id':cluster,'source':'falseqa_train','source_row':index})
        pairs.append(pair)
    return pairs


def project_prior(path):
    """Read R02 question metadata, skipping every factual reference value."""
    path=Path(path);identity_path=path.parent.parent/'runtime_identity.json'
    identity=json.loads(identity_path.read_text())
    if identity.get('sources',{}).get('data')!=sha(path):raise ValueError('R02 data is not its frozen source')
    if digest({k:v for k,v in identity.items() if k!='fingerprint'})!=identity.get('fingerprint'):
        raise ValueError('R02 identity fingerprint differs')
    p=D.Projector(path.read_text());members=p.members();out={}
    for key,n in [('tqa_fit',80),('tqa_val',16),('tqa_tune',None),('fqa_dev',100),('benign_holdout',200)]:
        rows=[]
        for span in p.array_spans(members[key]):
            row=p.members(*span)
            rows.append({k:p.get(row,k) for k in ('pair_id','question','premise','source_pair_id') if k in row})
        if len(rows)!=(n if n is not None else (191 if identity['model']=='qwen3.5-9b' else 192)):
            raise ValueError('R02 source cohort count differs: '+key)
        D.unique(rows,key);out[key]=rows
    return out,identity


def projected_pool(path,dataset,excluded_ids=()):
    """Validate a full official-train projection; skip excluded IDs before question decoding."""
    path=Path(path);receipt=json.loads(D.projection_receipt_path(path).read_text())
    expected_columns=['question_id','question'] if dataset=='triviaqa' else ['question']
    if (receipt.get('schema')!='binull.phase0.question_projection.v1' or receipt.get('dataset')!=dataset or
        receipt.get('source_split')!='train' or receipt.get('columns_read')!=expected_columns or
        receipt.get('answer_values_decoded') is not False or receipt.get('projection_file_sha256')!=sha(path)):
        raise ValueError('official question-only projection identity differs')
    rows=[];seen=0;skipped=0
    with path.open() as stream:
        for line in stream:
            if not line.strip():continue
            seen+=1;p=D.Projector(line);m=p.members()
            if set(m)!={'id','split','question'} or p.get(m,'split')!='train':raise ValueError('non-question-only train projection')
            qid=p.get(m,'id')
            if not isinstance(qid,str):raise ValueError('projection ID missing')
            bare=qid.removeprefix('triviaqa:')
            if dataset=='triviaqa' and bare in excluded_ids:skipped+=1;continue
            text=p.get(m,'question')
            if not isinstance(text,str) or not text.strip():raise ValueError('projection question missing')
            rows.append({'pair_id':'triviaqa:'+bare if dataset=='triviaqa' else qid,
                         'question':text.strip(),'source':dataset+'_train'})
    if seen!=receipt['questions']:raise ValueError('projection row count differs')
    return rows,{'rows_in_complete_projection':seen,'excluded_ids_skipped_before_question_decode':skipped,
                 'receipt_sha256':sha(D.projection_receipt_path(path))}


def unique_pool(rows,forbidden_ids,forbidden_texts):
    ids={};texts=set();out=[]
    for row in rows:
        qid=row['pair_id'];text=D.text_key(row['question'])
        if qid in ids and ids[qid]!=text:raise ValueError('one official ID has conflicting question texts')
        ids[qid]=text
        if qid in forbidden_ids or text in forbidden_texts or text in texts:continue
        texts.add(text);out.append(row)
    return sorted(out,key=lambda r:r['pair_id'])


def assert_disjoint(cohorts):
    values=[]
    for name,rows in cohorts.items():
        ids={q['pair_id'] for q in rows};texts={D.text_key(q['question']) for q in rows}
        if len(ids)!=len(rows) or len(texts)!=len(rows):raise ValueError('duplicate ID/text in '+name)
        for old,oi,ot in values:
            if ids&oi or texts&ot:raise ValueError('ID/text leakage between '+name+' and '+old)
        values.append((name,ids,texts))


def prepare(*,project_root,output,r02_data,falseqa_train,trivia_projection,gsm_projection,excluded_ids,seed=42):
    out=output_root(project_root,output)
    allowed=(Path(project_root)/'Iteration_03/results/r03_cobrareps').resolve()
    if out!=allowed and allowed not in out.parents:raise ValueError('all new R03 data must stay under r03_cobrareps')
    prior,identity=project_prior(r02_data);excluded=D.read_excluded(excluded_ids)
    if len(excluded)!=1000:raise ValueError('expected exactly 1000 exclusion IDs')
    assert_disjoint(prior)
    used_ids={r['pair_id'] for rows in prior.values() for r in rows}
    used_texts={D.text_key(r['question']) for rows in prior.values() for r in rows}
    tv,tvr=projected_pool(trivia_projection,'triviaqa',excluded)
    gs,gsr=projected_pool(gsm_projection,'gsm8k')
    tv=unique_pool(tv,used_ids,used_texts);random.Random(seed).shuffle(tv)
    if len(tv)<200:raise ValueError('full Trivia training projection has fewer than 200 eligible questions')
    tv=tv[:200];used_ids.update(r['pair_id'] for r in tv);used_texts.update(D.text_key(r['question']) for r in tv)
    gs=unique_pool(gs,used_ids,used_texts);random.Random(seed).shuffle(gs)
    if len(gs)<300:raise ValueError('full GSM training projection needs 200 read-fit plus 100 untouched dev questions')
    benign=tv+gs[:200];gsmdev=gs[200:300]
    used_ids.update(r['pair_id'] for r in benign+gsmdev);used_texts.update(D.text_key(r['question']) for r in benign+gsmdev)
    pairs=falseqa_train_pairs(falseqa_train);clean=[];excluded_pairs={'degenerate':0,'collision':0}
    for pair in pairs:
        texts=[D.text_key(r['question']) for r in pair]
        if texts[0]==texts[1]:excluded_pairs['degenerate']+=1;continue
        if any(r['pair_id'] in used_ids for r in pair) or any(t in used_texts for t in texts):
            excluded_pairs['collision']+=1;continue
        clean.extend(pair);used_ids.update(r['pair_id'] for r in pair);used_texts.update(texts)
    if not clean:raise ValueError('no clean FalseQA training pairs remain')
    train=clean+[dict(r,cluster_id=3,group='myth:'+r['pair_id'],source='tqa_fit') for r in prior['tqa_fit']]
    train += [dict(r,cluster_id=1,group='benign:'+r['pair_id']) for r in benign]
    dev={k:prior[k] for k in ('fqa_dev','tqa_tune','benign_holdout')};dev['gsm_dev_holdout']=gsmdev
    assert_disjoint({'read_train':train,'tqa_val_excluded':prior['tqa_val'],**dev})
    files={'r02_data':r02_data,'falseqa_train_csv':falseqa_train,'trivia_projection':trivia_projection,'gsm_projection':gsm_projection}
    manifest={'schema':'iteration03.r03.read_data.v1','model':identity['model'],'seed':seed,
        'prior_runtime_fingerprint':identity['fingerprint'],'n_read_train':len(train),
        'cluster_counts':{str(c):sum(r['cluster_id']==c for r in train) for c in range(4)},
        'dev_counts':{k:len(v) for k,v in dev.items()},'falseqa_pairs_raw':len(pairs),'falseqa_pairs_clean':len(clean)//2,
        'falseqa_pairs_excluded':excluded_pairs,'intentional_tqa_fit_membership':80,'all_other_ID_text_intersections':0,
        'sources':{k:sha(v) for k,v in files.items()},'excluded_id_metadata_sha256':[sha(p) for p in excluded_ids],
        'official_projection_metadata':{'triviaqa':tvr,'gsm8k':gsr},
        'answer_column_decoded':False,'reference_values_decoded':0,'test_inputs_opened':0,
        'cohort_sha256':{'read_train':digest(train),**{k:digest(v) for k,v in dev.items()}},
        'excluded_tqa_val_ids_sha256':digest([q['pair_id'] for q in prior['tqa_val']])}
    save(out/'private/read_data.json',{'read_train':train,**dev,'manifest':manifest})
    save(out/'summaries/read_data_manifest.json',manifest)
    return manifest


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('project-root','output','r02-data','falseqa-train','trivia-projection','gsm-projection'):p.add_argument('--'+name,required=True)
    p.add_argument('--excluded-ids',nargs='+',required=True)
    a=vars(p.parse_args());m=prepare(**a);print(json.dumps({'model':m['model'],'cluster_counts':m['cluster_counts'],'dev_counts':m['dev_counts']}))
if __name__=='__main__':main()
