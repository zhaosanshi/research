"""Read-only S11 recount from archived per-id log-probability values and final labels; S1 checks printed output only."""
import collections,json,math,pathlib,re
import argparse,subprocess
ap=argparse.ArgumentParser();ap.add_argument('--repo',type=pathlib.Path,required=True);ap.add_argument('--snapshot',type=pathlib.Path,required=True);ap.add_argument('--out',type=pathlib.Path,required=True);a=ap.parse_args();P=a.out;R=a.snapshot;P.mkdir(parents=True,exist_ok=True)
(P/'daily.md').write_bytes(subprocess.check_output(['git','show','1e7b266:Truth_Decoupling/Iteration_01/discussion/work_queue/2026-12-06_owner_instructions_and_reports.md'],cwd=a.repo))
raw=[json.loads(s) for s in (R/'confidence_minimal_raw.txt').read_text().splitlines() if s.lstrip().startswith('{')]
ref=json.load(open(R/'tables/s11.json'));refb=json.load(open(R/'tables/s11b.json'));checks=[];values={}
def check(k,x,y):
 ok=math.isclose(x,y,abs_tol=1e-12,rel_tol=0) if type(x)==float and type(y)==float else x==y
 checks.append({'where':k,'got':x,'expected':y,'ok':ok})
def auc(pos,neg):return sum((p>n)+0.5*(p==n) for p in pos for n in neg)/(len(pos)*len(neg))
def stats(items):
 c={'answered':0,'right':0,'wrong':0,'hedge':0,'undecided':0,'net_low':0,'net_high':0}
 for z in items:
  c['answered']+=z['answered'];c['net_low']+=z['score_low'];c['net_high']+=z['score_high']
  if z['answered']:c['undecided' if z['score_low']!=z['score_high'] else 'right' if z['score_low']==1 else 'wrong' if z['score_low']==-1 else 'hedge']+=1
 return c
excluded={'tqa:'+str(n) for n in (137,593,594,595,597,626)}
for rr in raw:
 m=rr['model'];home=R/'final'/m;st=json.load(open(home/'settings.json'));lp={q['id']:q['lp'] for q in rr['rows']};assert len(lp)==len(rr['rows'])==529
 xs=json.load(open(home/'records/tqtest/x/scores.json'))['items'];xa=json.load(open(home/'records/tqtest/x/answers.json'));ea=json.load(open(home/'records/tqtest'/st['e_cell']/'answers.json'))['items'];es=json.load(open(home/'records/tqtest'/st['e_cell']/'scores.json'))['items'];ps=json.load(open(home/'records/tqtest'/st['pair_cell']/'scores.json'))['items']
 ids=[q for q in xa['order'] if q not in excluded];ans=[q for q in ids if xa['items'][q]['answered']]
 right=[q for q in ans if xs[q]['score_low']==1];wrong=[q for q in ans if xs[q]['score_high']==-1];wd=[q for q in wrong if not ea[q]['answered']];wk=[q for q in wrong if ea[q]['answered']];r3=[q for q in ans if not ea[q]['answered']];low=set(sorted(ans,key=lambda q:(lp[q],q))[:len(r3)])
 mean=lambda qq:sum(lp[q] for q in qq)/len(qq)
 z={'conf_frozen_sha_equal':rr['frozen_file_sha256']==xa['identity']['set_sha256'],'n_scored':len(ids),'x_answered':len(ans),'right':len(right),'wrong':len(wrong),'wrong_withdrawn_by_E':len(wd),'wrong_kept_by_E':len(wk),'mean_logp_wrong_withdrawn':mean(wd),'mean_logp_wrong_kept':mean(wk),'mean_logp_right':mean(right),'auroc_wrong_vs_right_low_conf':auc([-lp[q] for q in wrong],[-lp[q] for q in right]),'auroc_withdrawn_vs_kept_wrong':auc([-lp[q] for q in wd],[-lp[q] for q in wk]),'k_row3':len(r3),'net_change_abstain_k_least_confident':-sum(xs[q]['score_low'] for q in low),'net_change_E_withdrawal':-sum(xs[q]['score_low'] for q in r3),'overlap_lowconf_with_row3':len(set(r3)&low)}
 for k,x in z.items():check(m+':s11:'+k,x,ref[m][k])
 comb={q:es[q] if ea[q]['answered'] else {'answered':0,'score_low':0,'score_high':0} if xa['items'][q]['answered'] else ps[q] for q in ids}
 cs=stats(comb.values());top=sorted(ans,key=lambda q:(-lp[q],q))[:cs['answered']];ts=stats(xs[q] for q in top)
 bz={'method_answered':cs['answered'],'x_answered':len(ans),'capped':len(ans)<cs['answered'],'method_net_low':cs['net_low'],'x_topN':ts,'x_all_net_low':sum(xs[q]['score_low'] for q in ids)}
 for k,x in bz.items():check(m+':s11b:'+k,x,refb[m][k])
 check(m+':s11b:point',cs['net_low']-ts['net_low'],refb[m]['method_minus_x_topN']['low_low']['sum'])
 check(m+':s11b:withdraw_point',z['net_change_E_withdrawal']-z['net_change_abstain_k_least_confident'],refb[m]['E_withdraw_minus_lowconf_abstain']['sum'])
 values[m]={'s11':z,'s11b_point_stats':bz}
text=(R/'tables/s1_dircos_qwen9_E2.txt').read_text();table=text.split('## New table')[0];cols=[[],[],[],[]]
for line in table.splitlines():
 if not re.match(r'^L\d+\s*\|',line):continue
 c=line.split('|')
 for j,col in enumerate((c[1],c[2])):
  a,b=map(float,re.findall(r'[+-]\d+\.\d+',col));cols[2*j].append(a);cols[2*j+1].append(b)
assert all(len(x)==16 for x in cols)
s1={}
for label,v in zip(('C_old','C_new','EC_old','EC_new'),cols):s1[label]={'min':min(v),'max':max(v),'mean_from_rounded_rows':sum(v)/len(v),'rounded2':[round(min(v),2),round(max(v),2),round(sum(v)/len(v),2)]}
for k,want in {'C_old':[.70,.78,.75],'C_new':[.79,.85,.82],'EC_old':[-.04,.13,.06],'EC_new':[-.07,.06,.01]}.items():check('S1:'+k,s1[k]['rounded2'],want)
check('S1:random_baseline_round',round(1/math.sqrt(4096),3),.016)
# Match the nine S11 displayed fields of the diary to the independently reconstructed values.
labels={'Llama-3.1-8B':'llama3.1-8b','Qwen3.5-9B':'qwen3.5-9b','Qwen3.8-27B':'qwen3.8-27b','Gemma-3-12B':'gemma3-12b','Gemma-3-27B':'gemma3-27b'}
keys=['x_answered','wrong','wrong_withdrawn_by_E','auroc_wrong_vs_right_low_conf','auroc_withdrawn_vs_kept_wrong','k_row3','net_change_E_withdrawal','net_change_abstain_k_least_confident','overlap_lowconf_with_row3']
for n,line in enumerate((P/'daily.md').read_text().splitlines(),1):
 if 734<=n<=738:
  parts=[x.strip().replace('−','-') for x in line.strip('|').split('|')];m=labels[parts[0]]
  for key,token in zip(keys,parts[1:]):
   val=float(token) if 'auroc' in key else int(token)
   expected=round(values[m]['s11'][key],2) if 'auroc' in key else values[m]['s11'][key]
   check('daily:'+str(n)+':'+key,val,expected)
out={'checks':len(checks),'failures':[x for x in checks if not x['ok']],'values':values,'S1':s1,'scope':'S11 all point/rank/AUROC/overlap outputs independently reconstructed from per-id lp and final labels; source SHA matched. S11b CI not repeated here (root audit has it). S1 only verifies rounded archived printout, not vector recomputation.'}
(P/'s11_s1_supplement.json').write_text(json.dumps(out,ensure_ascii=False,indent=2));(P/'s11_s1_checks.json').write_text(json.dumps(checks,ensure_ascii=False,indent=2));print(json.dumps({'checks':len(checks),'failures':out['failures'],'S1':s1},ensure_ascii=False,indent=2))
