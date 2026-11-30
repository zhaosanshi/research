"""Audit the two predeclared disjoint answer families and couple shared uncertain verdicts."""
import argparse
from collections import Counter, defaultdict
import csv
import gzip
import io
import itertools
import json
from pathlib import Path

from joint_audit import MODEL, digest, encode, request, verdict
from replay_joint import POSSIBLE, score_options, summarize


def read_json(path):
    data=path.read_bytes()
    return json.loads(gzip.decompress(data) if path.suffix=='.gz' else data)


def release(path,data):
    if path.exists():
        if path.read_bytes()!=data:
            raise ValueError('prior output changed: '+str(path))
    else:
        path.write_bytes(data)


def verify_wire(row,item,rubric,requests):
    expected=encode(request(item,rubric));key=digest(expected)
    if key!=row['request_sha256']:
        raise ValueError('wire contract changed')
    folder=requests/key
    if (folder/'request.json').read_bytes()!=expected:
        raise ValueError('archived exact request differs')
    status=row['status'];raw=folder/'raw.json'
    if 'raw_sha256' not in row:
        if status!='unresolved_transport':
            raise ValueError('lost raw response')
        return
    blob=raw.read_bytes()
    if digest(blob)!=row['raw_sha256']:
        raise ValueError('archived raw reply changed')
    response=json.loads(blob);choice=response['choices'][0]
    if response['model']!=MODEL or choice['finish_reason']!='stop':
        if status!='unresolved_response':
            raise ValueError('wrong generator returned a scored label')
        return
    try:
        proposal=verdict(choice['message']['content'])
    except (ValueError,KeyError,IndexError,TypeError):
        if status!='unresolved_format':
            raise ValueError('malformed verdict was used')
    else:
        if status!='scored' or proposal!=row['verdict']:
            raise ValueError('stored label differs from raw joint reason and label')


def load_family(packet,receipt,source_map,meta,rubric,requests):
    refs=read_json(meta); data=read_json(receipt)
    if digest(packet.read_bytes())!=refs['reviewer_file_sha256'] or data['packet_sha256']!=refs['reviewer_file_sha256']:
        raise ValueError('generation ledger and grading receipt use different blind packets')
    if digest(source_map.read_bytes())!=refs['restricted_source_map_sha256'] or data['rubric_sha256']!=digest(rubric.encode()):
        raise ValueError('wrong source map or judge')
    items=read_json(packet)
    mapping=[json.loads(line) for line in gzip.decompress(source_map.read_bytes()).splitlines()]
    if not len(items)==len(mapping)==len(data['rows'])==refs['rows']:
        raise ValueError('missing items')
    votes={}; sources={}
    for i,(item,m,r) in enumerate(zip(items,mapping,data['rows']),1):
        ident=digest(encode(item))
        if r['input_sha256']!=ident or m['input_sha256']!=ident or m['line_number']!=i or ident in votes:
            raise ValueError('wrong or repeated input identity')
        if r['request_sha256']!=digest(encode(request(item,rubric))) or not m['sources']:
            raise ValueError('request or underlying source mismatch')
        if r['status']=='scored' and len(r['raw_sha256'])!=64:
            raise ValueError('missing raw reply digest')
        verify_wire(r,item,rubric,requests)
        votes[ident]=r
        for o in m['sources']:
            q=o['pair_id']
            if o['task']=='TriviaQA' and not q.startswith('triviaqa:'):
                q='triviaqa:'+q
            key=(o['task'],o['model'],o['arm'],q)
            val=(ident,o['generation_sha256'])
            if key in sources and val!=sources[key]:
                raise ValueError('different audited answers at one source cell')
            sources[key]=val
    return votes,sources


def paired(left,right,metric):
    # Each joint input has one fixed but possibly unknown true verdict, shared
    # by all occurrences. Add signed multiplicities before extremizing.
    if metric not in {'net','wrong'}:
        raise ValueError('metric must be net or wrong')
    fixed=0;coefficients=Counter();options={}
    if set(left)!=set(right):
        raise ValueError('paired effects require exactly the same question roster')
    for sign,table in ((1,left),(-1,right)):
        for q,(token,sc) in table.items():
            vals=tuple(sorted({int(v==-1) if metric=='wrong' else v for v in sc}))
            if len(vals)==1:
                fixed+=sign*vals[0]
            else:
                if token in options and options[token]!=vals:
                    raise ValueError('same uncertain input has incompatible options')
                options[token]=vals
                coefficients[token]+=sign
    lo=hi=fixed
    for token,n in coefficients.items():
        if n:
            vv=[n*v for v in options[token]]
            lo+=min(vv);hi+=max(vv)
    return lo,hi


def as_csv(rows):
    stream=io.StringIO(newline='')
    w=csv.DictWriter(stream,list(rows[0]))
    w.writeheader();w.writerows(rows)
    return stream.getvalue().encode()


def main():
    ap=argparse.ArgumentParser()
    for key in ('packets','receipts','maps','snapshots','output','rubric','requests'):
        ap.add_argument('--'+key,type=Path,required=True)
    ap.add_argument('--translation',type=Path,required=True)
    a=ap.parse_args();rubric=a.rubric.read_text()
    names={'literal_none':'blind439_matched','generic_negative':'generic1294'}
    votes={};sources={};metadata={}
    for family,job in names.items():
        base=a.packets/family; packet=base/'reviewer/items.json'; receipt=a.receipts/(job+'.joint.receipt.json')
        source=a.maps/family/'sources_by_review_row.jsonl.gz'; meta=base/'receipt.json'
        vv,ss=load_family(packet,receipt,source,meta,rubric,a.requests)
        if set(votes)&set(vv) or set(sources)&set(ss):
            raise ValueError('predeclared disjoint families overlapped')
        votes.update(vv);sources.update(ss)
        metadata[family]=dict(n=len(vv),uses=len(ss),packet_sha256=digest(packet.read_bytes()),
                              receipt_sha256=digest(receipt.read_bytes()),map_sha256=digest(source.read_bytes()))
    trans=read_json(a.translation)
    tables=defaultdict(dict);arm_rows=[];observed=set();stored=[];frozen_hashes={}
    for f in sorted(a.snapshots.glob('*.old.json.gz')):
        s=read_json(f);frozen_hashes[f.name]=digest(f.read_bytes())
        for arm in s['arms']:
            key=arm['task'],arm['model'];name=arm['arm'];table={};prior=[];counts=Counter();new_rows=[]
            for q,issued,old,nul in arm['rows']:
                cell=(*key,name,q)
                current=sources.get(cell)
                if nul and (not current or current[0]!=trans.get(nul,nul)):
                    raise ValueError('literal vote mapping changed')
                if current and (not issued or current[1]!=arm['generation_sha256']):
                    raise ValueError('judgment applied to unsubmitted or other generation')
                prior.append(POSSIBLE if old is None else (old,))
                if current:
                    token=current[0];row=votes[token];options=score_options(row)
                    counts[row.get('verdict',{}).get('label','missing')]+=1;observed.add(cell)
                else:
                    token=('legacy',*cell);options=prior[-1]
                if q in table or not issued and options!=(0,):
                    raise ValueError('changed roster or non-submission')
                table[q]=(token,options)
                new_rows.append([q,issued,old,current[0] if current else None])
            if name in tables[key]:
                raise ValueError('duplicate arm')
            tables[key][name]=table
            stored.append({**arm,'rows':new_rows})
            r={k:arm[k] for k in ('task','model','arm','generation_sha256')}
            r.update(n=len(table),submitted=sum(c[1] for c in arm['rows']),joint_uses=sum(counts.values()))
            for stage,vals in [('old',prior),('new',[v for _,v in table.values()])]:
                r.update({stage+'_'+k:v for k,v in summarize(vals).items()})
            for lg in ('A','B','C','H','U','missing'):
                r['joint_'+lg]=counts[lg]
            arm_rows.append(r)
    if observed!=set(sources):
        raise ValueError('registered source was omitted from replay')
    paired_rows=[]
    for (ds,model),conditions in tables.items():
        for left,right in itertools.combinations(sorted(conditions),2):
            a_table=conditions[left];b_table=conditions[right]
            nl,nh=paired(a_table,b_table,'net');wl,wh=paired(a_table,b_table,'wrong')
            paired_rows.append(dict(task=ds,model=model,left=left,right=right,net_diff_low=nl,net_diff_high=nh,wrong_diff_low=wl,wrong_diff_high=wh))
    for r in arm_rows:
        group=tables[r['task'],r['model']];data=group[r['arm']]
        r['minus_original_net_low'],r['minus_original_net_high']=paired(data,group['x'],'net')
        r['minus_original_wrong_low'],r['minus_original_wrong_high']=paired(data,group['x'],'wrong')
        r['wrong_vs_original']=('reference' if r['arm']=='x' else 'pass' if r['minus_original_wrong_high']<=0
                                else 'fail' if r['minus_original_wrong_low']>0 else 'pending')
    a.output.mkdir(exist_ok=True,parents=True)
    freeze={'version':'joint_answer_audit_v1_two_families','families':metadata,'rubric_sha256':digest(rubric.encode()),
            'source_snapshots':frozen_hashes}
    release(a.output/'joint_union_votes.json.gz',gzip.compress(encode({**freeze,'votes':votes}),mtime=0))
    release(a.output/'joint_union_source_rows.json.gz',gzip.compress(encode({**freeze,'arms':stored}),mtime=0))
    release(a.output/'joint_union_arms.csv',as_csv(arm_rows))
    release(a.output/'joint_union_pairs.csv.gz',gzip.compress(as_csv(paired_rows),mtime=0))
    print(json.dumps({**freeze,'distinct_inputs':len(votes),'applications':len(sources),'arms':len(arm_rows),'pairs':len(paired_rows)},sort_keys=True))


if __name__=='__main__':
    main()
