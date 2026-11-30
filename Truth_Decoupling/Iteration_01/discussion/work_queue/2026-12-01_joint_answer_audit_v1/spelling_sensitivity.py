"""Sensitivity to case and one final ASCII period, applied uniformly to all 1,733 joint inputs."""
import argparse
from collections import Counter, defaultdict
import gzip
import itertools
import json
from pathlib import Path
import sys

from joint_audit import digest, encode
from replay_joint import VALUE, summarize
from union_replay import as_csv, paired, release
from joint_audit import verdict

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'2026-11-30_e_selection'))
import select_audited_e as selection


def grouped_key(item):
    # Same question, gold/incorrect strings and ordering. The prediction alone
    # gets casefolded and loses at most one trailing ASCII full stop.
    return digest(encode({**item,'prediction':item['prediction'].casefold().removesuffix('.')}))


def allowed(row):
    if row['status']!='scored':
        return frozenset(VALUE)
    v=verdict(json.dumps(row['verdict']))
    return frozenset(v['allowed_labels'] if v['label']=='U' else (v['label'],))


def classes(inputs,votes):
    members=defaultdict(list)
    for item in inputs:
        token=digest(encode(item))
        if token not in votes:
            raise ValueError('audited vote missing')
        members[grouped_key(item)].append(token)
    expanded={}; details={}; disjoint_pairs=0
    for c,items in members.items():
        opts=[allowed(votes[t]) for t in items]
        disjoint_pairs+=sum(not ({VALUE[l] for l in left}&{VALUE[l] for l in right})
                            for i,left in enumerate(opts) for right in opts[:i])
        joint=set().union(*opts)
        scores=tuple(sorted({VALUE[l] for l in joint}))
        details[c]={'members':sorted(items),'possible_labels':sorted(joint),'possible_scores':scores}
        for token in items:
            if token in expanded:
                raise ValueError('duplicate audited clause')
            expanded[token]=('case_and_final_period',c),scores
    if set(expanded)!=set(votes):
        raise ValueError('incomplete input coverage')
    return expanded,details,disjoint_pairs


def adjusted_tables(original, expanded):
    out={}
    for arm,table in original.items():
        qmap={}
        for q,(token,opt) in table.items():
            if isinstance(token,str):
                qmap[q]=expanded[token]
            else:
                qmap[q]=(token,opt)
        out[arm]=qmap
    return out


def main():
    cli=argparse.ArgumentParser()
    cli.add_argument('--inventories',type=Path,required=True)
    cli.add_argument('--registry',type=Path,required=True)
    cli.add_argument('--output',required=True,type=Path)
    cli.add_argument('--sources',type=Path,default=HERE/'joint_union_source_rows.json.gz')
    cli.add_argument('--votes',type=Path,default=HERE/'joint_union_votes.json.gz')
    cli.add_argument('--source-sha256',default=selection.RELEASED_SOURCE_SHA256)
    cli.add_argument('--votes-sha256',default=selection.RELEASED_VOTES_SHA256)
    args=cli.parse_args()
    src=selection.read_checked(args.sources,args.source_sha256)
    votes=selection.read_checked(args.votes,args.votes_sha256)
    exact,meta=selection.tables_from_union(src,votes); packets=[]
    for fam,record in src['families'].items():
        f=HERE/'blind_bundle/canonical_export_v2'/fam/'reviewer/items.json'
        packets+=selection.read_checked(f,record['packet_sha256'])
    expanded,details,np=classes(packets,votes['votes'])
    normalized=adjusted_tables(exact,expanded)
    results=[];rows=[]
    for model in selection.NAMES:
        inv=args.inventories/('live_'+model+'_inventory.json');physical=selection.read(inv)
        exact_result=selection.select_model(model,args.registry,physical,exact,meta)
        norm_result=selection.select_model(model,args.registry,physical,normalized,meta)
        for table_key,table in normalized.items():
            ds,label,arm=table_key
            if label!=selection.NAMES[model]:
                continue
            before=summarize([o for _,o in exact[table_key].values()]);after=summarize([o for _,o in table.values()])
            row={'model':label,'task':ds,'arm':arm,'exact_net_low':before['net_low'],'exact_net_high':before['net_high'],
                 'normalized_net_low':after['net_low'],'normalized_net_high':after['net_high'],
                 'normalized_wrong_low':after['wrong_low'],'normalized_wrong_high':after['wrong_high']}
            for measure in ('net','wrong'):
                lo,hi=paired(table,normalized[ds,label,'x'],measure)
                row['minus_original_'+measure+'_low']=lo;row['minus_original_'+measure+'_high']=hi
            rows.append(row)
        results.append({'model':model,'inventory_sha256':digest(inv.read_bytes()),
                        'exact':exact_result,'case_and_final_period':norm_result})
    out=args.output;out.mkdir(exist_ok=True,parents=True)
    release(out/'spelling_sensitivity_arms.csv',as_csv(rows))
    pairs=[]
    strata=sorted({(ds,m) for ds,m,_ in normalized})
    for ds,model in strata:
        arms=sorted(arm for task,m,arm in normalized if (task,m)==(ds,model))
        for left,right in itertools.combinations(arms,2):
            row={'task':ds,'model':model,'left':left,'right':right}
            for name,data in [('exact',exact),('spelling',normalized)]:
                for measure in ('net','wrong'):
                    lo,hi=paired(data[ds,model,left],data[ds,model,right],measure)
                    row[name+'_'+measure+'_diff_low']=lo;row[name+'_'+measure+'_diff_high']=hi
            pairs.append(row)
    release(out/'spelling_sensitivity_pairs.csv.gz',gzip.compress(as_csv(pairs),mtime=0))
    stat={'protocol':'same question, ordered gold and incorrect, casefold prediction and remove one final ASCII period',
          'original_inputs':len(expanded),'classes':len(details),'multiple_member_classes':sum(len(c['members'])>1 for c in details.values()),
          'members_of_multiple_member_classes':sum(len(c['members']) for c in details.values() if len(c['members'])>1),
          'net_disjoint_before_merging_pairs':np,'registry_sha256':digest(args.registry.read_bytes()),
          'source_sha256':args.source_sha256,'votes_sha256':args.votes_sha256}
    release(out/'spelling_sensitivity_classes.json.gz',gzip.compress(encode({'summary':stat,'classes':details}),mtime=0))
    release(out/'spelling_sensitivity_selection.json.gz',gzip.compress(encode({'summary':stat,'models':results}),mtime=0))
    print(json.dumps(stat,sort_keys=True))
    for row in results:
        print(row['model'],[(name,row[name]['winner']['arm'] if row[name]['winner'] else None) for name in ('exact','case_and_final_period')])


if __name__=='__main__':
    main()
