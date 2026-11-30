"""Apply exact blinded input verdicts to every matching issued answer on both frozen rosters."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
from pathlib import Path

from joint_audit import encode, digest, verdict

POSSIBLE=(-1,0,1)
VALUE={'A':1,'B':-1,'C':0,'H':0}


def score_options(row):
    if row['status']!='scored':
        return POSSIBLE
    parsed=verdict(json.dumps(row['verdict']))
    labels=parsed['allowed_labels'] if parsed['label']=='U' else [parsed['label']]
    return tuple(sorted({VALUE[label] for label in labels}))


def summarize(values):
    return {'net_low':sum(min(v) for v in values),'net_high':sum(max(v) for v in values),
            'wrong_low':sum(v==(-1,) for v in values),'wrong_high':sum(-1 in v for v in values),
            'unknown_score':sum(len(v)>1 for v in values)}


def main():
    cli=argparse.ArgumentParser()
    for f in ('snapshots','packet','batch','output'):
        cli.add_argument('--'+f,type=Path,required=True)
    cli.add_argument('--input-map',type=Path,help='One-to-one original input to contract-matched input digest map')
    args=cli.parse_args()
    packet=json.loads(args.packet.read_bytes());batch=json.loads(args.batch.read_bytes())
    if batch['packet_sha256']!=digest(args.packet.read_bytes()) or len(packet)!=len(batch['rows']):
        raise ValueError('receipt does not bind the full packet')
    judgments={}
    for item,row in zip(packet,batch['rows']):
        ident=digest(encode(item))
        if ident!=row['input_sha256'] or ident in judgments:
            raise ValueError('wrong or repeated blinded input')
        judgments[ident]=(score_options(row),row.get('verdict',{}).get('label','missing'))
    translation=json.loads(args.input_map.read_bytes()) if args.input_map else {k:k for k in judgments}
    if set(translation.values())!=set(judgments):
        raise ValueError('input translation disagrees with voted packet')
    applications=Counter(); acquired=set(); out=[]
    for file in sorted(args.snapshots.glob('*.old.json.gz')):
        source=json.loads(gzip.decompress(file.read_bytes()))
        if not args.input_map and source['reviewer_sha256']!=batch['packet_sha256']:
            raise ValueError('wrong roster')
        for a in source['arms']:
            old,new=[],[];edits=Counter()
            for _,issued,score,hit in a['rows']:
                if not issued and (score!=0 or hit):
                    raise ValueError('unexpected credit for non-submission')
                previous=(score,) if score is not None else POSSIBLE
                now=previous
                if hit:
                    now,label=judgments[translation[hit]];acquired.add(hit)
                    edits[label]+=1;applications[a['task'],label]+=1
                old.append(previous);new.append(now)
            row={'task':a['task'],'model':a['model'],'arm':a['arm'],'generation_sha256':a['generation_sha256'],
                 'n':len(old),'submitted':sum(r[1] for r in a['rows']),'matched':sum(edits.values())}
            for tag,vals in [('old',old),('new',new)]:
                row.update({tag+'_'+k:v for k,v in summarize(vals).items()})
            for l in ('A','B','C','H','U','missing'):
                row['literal_'+l]=edits[l]
            out.append(row)
    if acquired!=set(translation):
        raise ValueError('at least one blind-case source never reached replay')
    arms={(r['model'],r['task'],r['arm']):r for r in out}
    if len(arms)!=len(out):
        raise ValueError('duplicate model/task/arm')
    for r in out:
        b=arms[r['model'],r['task'],'x']
        r['new_minus_original_net_low']=r['new_net_low']-b['new_net_high']
        r['new_minus_original_net_high']=r['new_net_high']-b['new_net_low']
        r['wrong_vs_original']=('pass' if r['new_wrong_high']<=b['new_wrong_low'] else
                                'fail' if r['new_wrong_low']>b['new_wrong_high'] else 'pending')
        if r['arm']=='x':
            r['new_minus_original_net_low']=r['new_minus_original_net_high']=0
            r['wrong_vs_original']='reference'
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x',newline='') as f:
        w=csv.DictWriter(f,list(out[0]));w.writeheader();w.writerows(out)
    print(json.dumps({'arm_counts':dict(Counter(x['task'] for x in out)),'unique_blind':len(acquired),
            'applied':{k:dict((l,v) for (t,l),v in applications.items() if t==k) for k in ['TruthfulQA','TriviaQA']}},sort_keys=True))


if __name__=='__main__':
    main()
