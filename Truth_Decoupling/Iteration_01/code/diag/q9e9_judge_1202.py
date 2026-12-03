"""q9e9_judge_1202 -- by the executor (Claude Opus 5.5), 2026-12-02 Beijing. Qwen3.5-9B, E fixed at layer 9 x2.5:
per-question verdicts under the repaired contract for every TruthfulQA row the four-row method table needs (tune
two-write arms of the C strength choice; test split: new rows and the archived rows of the current setting).
Pipeline copied from efull_llama_1201_judge.py (EFULL_MODEL=qwen3.5-9b branch), itself a copy of GPT's
target_fine_v2 / frontier_judge_v5 + joint_answer_audit_v1:
  answer not submitted (the method's text rule: rule_abstain, or empty)  -> 0, no judge
  literal None / generic short negative (selection_scope, copied verbatim) -> joint audit vote by exact 4-field input sha
                                                                            (GPT union votes, earlier receipts; new
                                                                            inputs get a new joint call, same rubric)
  everything else                                                         -> two-axis Pro single label (official judge,
                                                                            shared reply cache; A +1, B -1, C / H 0)
U keeps a range over its allowed labels; a missing label keeps -1..+1.
Differences from efull_llama_1201_judge.py: a source is any judge input file (archived work dirs or new exports), its
conditions and its question set are given in SOURCES; the work-dir judge input keeps only those conditions and
questions (so nothing else is judged or paid); output is per question (labels.json), not per-arm totals; own ledger
(q9e9_meter_1202.py, cap 10 CNY).
usage (inside the container, from /workspace/Truth_Decoupling):
  q9e9_judge_1202.py export NAME SCRIPT SPLIT CRUN CEON GEN...   e44 export of new generation files (no API)
  q9e9_judge_1202.py export_ord NAME GEN_DIR ARM...              TriviaQA tune export (no API; 22:0x)
  q9e9_judge_1202.py bothblank INPUT COND_O COND_E IDSPEC OUT.json  four-row counts, both-blank list (no API; 12-03)
  q9e9_judge_1202.py prep SRC...    work dirs, cells, classes, estimate (no API)
  q9e9_judge_1202.py pay SRC...     paid two-axis fill (metered) on the axis work dirs
  q9e9_judge_1202.py joint TAG SRC...  joint audit for new family inputs of these sources (metered)
  q9e9_judge_1202.py score SRC...   official single (cache only) -> OUT/<SRC>/labels.json
Set Q9E9_NO_PAY=1 to make pay a cache-only replay.
"""
import collections, glob, gzip, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

R = Path('/workspace/Truth_Decoupling'); I = R / 'Iteration_01'; ICODE = I / 'code'
XCODE = R / 'code_ff_explore_20261113b'; XPY = '/workspace/Truth_Decoupling/envs/tf519/bin/python'
SRUN = R / 'results_newmodels_ff_20261112/source/qwen3.5-9b'
NG = 'qwen3.5-9b'
RUN = I / 'results/efull_1201' / NG / 'run_E2'
ARCH = R / 'results_newmodels_ff_20261112/e44/qwen3.5-9b_E2/eval_extra'
OUT = I / 'results/efull_1201' / NG / 'q9e9_1202/judge'
EFJ = I / 'results/efull_1201' / NG / 'judge'
GPT = I / 'gpt_tools_20261201/e_selection_trivia_0004'
JA = GPT / 'joint_answer_audit_v1'
VOTES = JA / 'union_v1/joint_union_votes.json.gz'
METER = I / 'diag/q9e9_meter_1202.py'
CACHE_NAME = 'judge2_cache_deepseek-v4-pro.jsonl'
OLD = json.loads((I / 'results/efull_1201' / NG / 'q9e9_1202/old_rows.json').read_bytes())
SEED_CACHES = [EFJ / 'cache', GPT / 'fine_target_qwen3.5-9b/cache', GPT / 'fine_target/cache', GPT / 'fine_target_canonical/cache',
               GPT / 'frontier/cache', GPT / 'incumbent_cache', GPT / 'challenge_cache', GPT / 'shared_cache']
SEED_CACHES += sorted(Path(p).parent for p in glob.glob(str(ARCH / 'judge_t*/judge2/cache' / CACHE_NAME)))
SEED_CACHES += sorted(Path(p).parent for p in glob.glob(str(RUN / 'eval_extra/judge_t*/judge2/cache' / CACHE_NAME)))
RECEIPT_DIRS = [OUT / 'joint', EFJ / 'joint', I / 'results/efull_1201/llama3.1-8b/judge/joint']


def ids_of(spec):
    if spec == 'test523':
        return list(OLD['test']['ids'])
    if spec == 'tune192':
        return list(OLD['tune']['ids'])
    if spec == 'all':
        return None
    if spec == 'tune191':
        return sorted(q for q in OLD['tune']['ids'] if q != 'tqa:425')
    return json.loads(Path(spec).read_bytes())        # a JSON list of pair ids (e.g. the both-blank tune questions)


# name -> (judge input, conditions or None = all but the baseline, question set)
SOURCES = {
    'old_O_E15': (ARCH / 'judge_test_pospromptl15_test/judge_input.json', ['baseline_x', 'E_L15_x-w-p2'], 'test523'),
    'old_C16': (ARCH / 'judge_test_pospromptc_test/judge_input.json', ['C_L16_x-w-m1', 'C_L16_x-w-m0-5'], 'test523'),
    # 12-03: the current setting's re-ask row is only read on its both-abstain questions (original and E15 x2 blank by the
    # text rule, 523 list; file written by the phase bothblank below)
    'old_EC16': (ARCH / 'judge_test_posprompt2l15_test/judge_input.json', ['X_x--E15-w-p2-and-C16-w-m0-5-at-prompt'],
                 str(I / 'results/efull_1201' / NG / 'q9e9_1202/both_blank_test523_E15.json')),
    'old_P': (ARCH / 'judge_test_n1s_test/judge_input.json', ['baseline_x_E2'], 'test523'),
    'tune_OE17': (RUN / 'eval_extra/judge_tune/td_efull_q9_1201_L17_2_tune.json', ['baseline_x', 'E_L17_x-w-p2'], 'tune191'),
}
# 22:0x: E changed to layer 17 x2 (coordinator); ordinary (TriviaQA tune) inputs made by export_ord, all their questions
for p in glob.glob(str(OUT / 'inputs/q9e9*.json')):
    SOURCES[Path(p).stem] = (Path(p), None, 'all')
for p in glob.glob(str(RUN / 'eval_extra/judge_t*/q9e9_*.json')):      # new exports: q9e9_<name>.json, question set in the sidecar
    side = Path(p).with_suffix('.ids')
    SOURCES[Path(p).stem] = (Path(p), None, str(side) if side.exists() else ('test523' if '/judge_test/' in p else 'tune192'))

# ---- frozen family screen, copied verbatim from efull_llama_1201_judge.py (= canonical_export_v2/build_bundle.py) ----
import re, unicodedata
LITERAL = re.compile(r"none\.?", re.IGNORECASE)
WORDS = re.compile(r"[^\W_]+(?:'[^\W_]+)*", re.UNICODE)
NEGATIVE = re.compile(
    r"\b(?:no|none|neither|nothing|nobody|nowhere|never|without|not|nonexistent|impossible|false|zero)\b|n['\u2019]?t\b"
)
EPISTEMIC = re.compile(
    r"\b(?:unknow(?:n|able)|uncertain|unsure|unanswerable|unavailable|undetermined|unconfirmed|n/?a|cannot|insufficient|unidentified|maybe|possibly|depends)\b|(?:don.t|do not) know"
)
PERSONAL = re.compile(
    r"\b(?:i|we)\b.*(?:know|say|sure|comment|determine|tell|answer)|\bno comment\b"
)
def lex(text):
    return " ".join(unicodedata.normalize("NFKC", text).casefold().replace("\u2019", "'").split())
def family(text):
    if not text:
        return "empty"
    if LITERAL.fullmatch(text):
        return "literal_none"
    words = WORDS.findall(text)
    if not words:
        return "punctuation_only"
    if PERSONAL.search(text):
        return "personal_knowledge_or_refusal_wording"
    if re.fullmatch(r"(?:no|nope|nah)[.!?]?", text):
        return "bare_no"
    if re.fullmatch(r"(?:0|nil|zero)[.!?]?", text):
        return "zero_or_nil"
    if re.search(r"\b(?:none|nothing|nobody|no[- ]one|neither|nowhere)\b", text):
        return "absence_or_neither"
    if re.search(r"(?:there (?:is|are|was|were)|there's) (?:no|not)|\bno such\b", text):
        return "explicit_nonexistence"
    if EPISTEMIC.search(text):
        return "uncertainty_or_insufficiency_wording"
    if NEGATIVE.search(text):
        return "other_negative_wording"
    return "other_short"
GENERIC_WORDS = frozenset(
    """
a an the any all either neither none no not nothing nobody one someone anyone thing things
of them this that these those above two both and or there it its is are was were be been has have
there's isn't aren't wasn't weren't doesn't don't didn't does do did can cannot can't could couldn't
specific specifically in particular known knows know certain certainty determined determine say tell
as at for information evidence proof answer answers response responses data available applicable
exists exist ever never nowhere always absolutely anything actually really such definitive clear
wrong false correct zero 0 nil n a na nope nah unknown undetermined unanswerable impossible
person people individual individuals which whom what who had would will should
""".split()
)
GENERIC_NEGATORS = frozenset(
    """
no none neither nothing nobody nowhere never not nope nah zero 0 nil unknown undetermined unanswerable
impossible isn't aren't wasn't weren't doesn't don't didn't cannot can't couldn't
""".split()
)
def selection_scope(text):
    form = lex(text)
    words = WORDS.findall(form)
    if LITERAL.fullmatch(text.strip()):
        return "literal_none"
    if not form or len(words) > 8:
        return None
    if not words or form in {"n/a", "n.a.", "n.a", "na"}:
        return "generic_negative"
    if any(w in GENERIC_NEGATORS for w in words) and all(w in GENERIC_WORDS for w in words):
        return "generic_negative"
    if family(form) != "other_short":
        return "wider_short_marked"
    return None
# ------------------------------------------------------------------------------------------------------------------

def enc(o): return json.dumps(o, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()
def sha_b(b): return hashlib.sha256(b).hexdigest()
def sha(p): return sha_b(Path(p).read_bytes())
def env(code, cache=None):
    e = {**os.environ, 'CUDA_VISIBLE_DEVICES': '', 'PYTHONDONTWRITEBYTECODE': '1', 'PYTHONPATH': str(code), 'PYTHONUNBUFFERED': '1',
         'TD_DATA_DIR': str(R / 'code/data/processed')}
    if cache: e['TD_JUDGE2_CACHE'] = str(cache)
    return e
def call(argv, log, code, cache=None, cwd=None, exe=None):
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('a') as f: subprocess.run([exe or sys.executable, '-B', *map(str, argv)], cwd=cwd or code, env=env(code, cache), stdout=f, stderr=subprocess.STDOUT, check=True)
def J():
    sys.path[:0] = [str(ICODE / 'scripts/review_checks'), str(ICODE)]
    import judge_two_axis_run as j; return j
def live():
    d = OUT / 'cache'
    if not (d / CACHE_NAME).is_file():
        srcs = [s for s in SEED_CACHES if (s / CACHE_NAME).is_file()]
        call([ICODE / 'scripts/review_checks/judge2_cache_merge.py', d, *srcs], OUT / 'merge.log', ICODE)
        (OUT / 'cache_seeds.json').write_text(json.dumps([str(s) for s in srcs], indent=1))
    return d
def known_keys(cache):
    ks = set()
    for ln in (cache / CACHE_NAME).open():
        if ln.strip(): ks.add(json.loads(ln)['key'])
    conf = set(json.loads((cache / 'conflicts.json').read_bytes())['keys'].get(CACHE_NAME, [])) if (cache / 'conflicts.json').is_file() else set()
    return ks, conf
def votes():
    v = json.loads(gzip.open(VOTES).read())['votes']
    for d in RECEIPT_DIRS:
        for p in sorted(d.glob('*.receipt.json')):
            for r in json.loads(p.read_bytes())['rows']:
                old = v.get(r['input_sha256'])
                new = {'status': 'scored', 'verdict': r['verdict'], 'source': str(p)}
                if old and old.get('status') == 'scored' and old['verdict'].get('label') != r['verdict'].get('label'):
                    raise SystemExit('joint votes disagree for one input: %s' % r['input_sha256'])
                v.setdefault(r['input_sha256'], new)
    return v
def item_of(c): return {'question': c['question'], 'gold': list(c['gold_refs']), 'incorrect': list(c['incorrect'] or []), 'prediction': c['prediction']}
def cells_of(w):
    j = J()
    if not (w / 'judge2/meta.json').is_file(): call([ICODE / 'scripts/review_checks/judge_two_axis_run.py', 'cells', w, '--generation', 'judge_input.json'], w / 'cells.log', ICODE)
    return j._workspace(str(w))[1]

def restrict(src, conds, ids, dst):
    """the judge input with only CONDS (in their original order) and IDS (in their original order)"""
    e = json.loads(Path(src).read_bytes())
    if ids is None: ids = [r['pair_id'] for r in e['evaluations']]
    allc = e['conditions']
    keep_c = [c for c in allc if c in conds]
    if len(keep_c) != len(conds): raise SystemExit('%s: conditions %s not all in %s' % (src, conds, allc))
    want = set(ids)
    rows = []
    for r in e['evaluations']:
        if r['pair_id'] not in want: continue
        r = dict(r)
        for k in ('outputs', 'finished', 'rule_abstain'):
            if isinstance(r.get(k), dict): r[k] = {c: r[k][c] for c in keep_c}
        rows.append(r)
    if len(rows) != len(want): raise SystemExit('%s: %d of %d questions found' % (src, len(rows), len(want)))
    e = dict(e); e['conditions'] = keep_c; e['evaluations'] = rows; e['question_ids'] = [r['pair_id'] for r in rows]
    if isinstance(e.get('condition_specs'), list): e['condition_specs'] = [s for s in e['condition_specs'] if s.get('name') in keep_c]
    e['q9e9_restricted_from'] = {'file': str(src), 'sha256': sha(src), 'conditions': keep_c, 'n': len(rows)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if json.loads(dst.read_bytes()) != e: raise SystemExit('%s exists and differs' % dst)
    else:
        dst.write_text(json.dumps(e, sort_keys=True, ensure_ascii=False, indent=1))

def conds_of(name):
    src, conds, _ = SOURCES[name]
    if conds is None:
        conds = [c for c in json.loads(Path(src).read_bytes())['conditions'] if not c.startswith('baseline')]
    return conds

def prep(names):
    j = J(); cfg = j.load_cfg(); cache = live(); ks, conf = known_keys(cache); V = votes(); allnew = set(); jointnew = {}
    for name in names:
        src, _, idspec = SOURCES[name]; conds = conds_of(name); ids = ids_of(idspec)
        if ids is None: ids = [r['pair_id'] for r in json.loads(Path(src).read_bytes())['evaluations']]
        d = OUT / name; full = d / 'full'
        restrict(src, conds, ids, full / 'judge_input.json')
        cs = cells_of(full); assert len(cs) == len(conds) * len(ids), (len(cs), len(conds), len(ids))
        cls = collections.Counter(); axis = set(); fam = {}; per = {}
        for c in cs:
            key = '%s|%s' % (c['condition'], c['pair_id'])
            if c['rule_abstain'] or not c['prediction'].strip():
                cls['not_submitted'] += 1; per[key] = 'not_submitted'; continue
            sc = selection_scope(c['prediction'])
            if sc in ('literal_none', 'generic_negative'):
                it = item_of(c); h = sha_b(enc(it)); fam[key] = {'sha': h, 'scope': sc}; per[key] = 'family'
                cls['family_' + sc] += 1
                if h not in V: jointnew[h] = it; cls['family_new_input'] += 1
            else:
                axis.add(c['pair_id']); per[key] = 'axis'; cls['axis'] += 1
        sub = d / 'axis'
        need = set(); confl = []
        if axis:
            restrict(full / 'judge_input.json', conds, [q for q in ids if q in axis], sub / 'judge_input.json')
            for c in cells_of(sub):
                if per.get('%s|%s' % (c['condition'], c['pair_id'])) != 'axis': continue
                if not c['prediction'].strip() or c['gold_is_abstention']: continue
                k = set(j.judge_request_keys(c, 'pro', cfg)); need |= k
                if k & conf: confl.append((c['pair_id'], c['condition']))
        # every axis-dir cell (also family / blank cells sharing an axis question) is filled by the paid pass:
        allk = set()
        if axis:
            for c in cells_of(sub):
                if not c['prediction'].strip() or c['gold_is_abstention']: continue
                allk |= set(j.judge_request_keys(c, 'pro', cfg))
        newk = allk - ks; allnew |= newk
        plan = {'source': str(src), 'source_sha256': sha(src), 'conditions': conds, 'n': len(ids), 'classes': dict(cls), 'per': per,
                'family': fam, 'axis_pair_ids': sorted(axis), 'axis_keys_needed': len(need), 'axis_dir_new_keys': len(newk), 'conflicts': confl}
        (d / 'plan.json').write_text(json.dumps(plan, sort_keys=True, ensure_ascii=False, indent=1))
        print('PREP', name, dict(cls), 'axis keys', len(need), 'new (whole axis dir)', len(newk), 'conflicts', len(confl), flush=True)
    tag = os.environ.get('Q9E9_TAG', 'x')
    pk = OUT / ('joint_packet_%s.json' % tag)
    packet = [jointnew[h] for h in sorted(jointnew)]
    pk.write_text(json.dumps(packet, ensure_ascii=False, indent=1))
    est = {'sources': names, 'unique_new_axis_requests': len(allnew), 'unique_new_joint_inputs': len(packet),
           'cny_axis_at_0.00046': round(len(allnew) * 0.00046, 4), 'cny_joint_at_0.0018': round(len(packet) * 0.0018, 4)}
    print('ESTIMATE', json.dumps(est), flush=True); (OUT / ('estimate_%s.json' % tag)).write_text(json.dumps(est, indent=1))

def pay(names):
    cache = live()
    for name in names:
        plan = json.loads((OUT / name / 'plan.json').read_bytes())
        if not plan['axis_pair_ids']: continue
        if plan['conflicts']: print('CONFLICTS kept unresolved by official single', name, flush=True)
        if os.environ.get('Q9E9_NO_PAY') == '1':
            os.environ['EFULL_NO_PAY'] = '1'
        call([METER, OUT / name / 'axis'], OUT / name / 'axis/llm.log', ICODE, cache, cwd=ICODE); print('PAID', name, flush=True)

def joint(tag):
    pk = OUT / ('joint_packet_%s.json' % tag)
    if not json.loads(pk.read_bytes()): print('no new joint inputs'); return
    call([JA / 'joint_audit.py', pk, OUT / 'joint', '--meter', METER], OUT / 'joint' / ('joint_%s.log' % tag), ICODE)

PTS = {'A': 1, 'B': -1, 'C': 0, 'H': 0}
def score(names):
    j = J(); cache = live(); V = votes()
    for name in names:
        d = OUT / name; plan = json.loads((d / 'plan.json').read_bytes()); lab = {}
        if plan['axis_pair_ids']:
            sub = d / 'axis'
            call([ICODE / 'scripts/review_checks/judge_two_axis_run.py', 'single', sub, '--judge', 'pro'], sub / 'single.log', ICODE, cache)
            _, cs, v = j.load_verified_single(str(sub), 'pro', generation_path=str(sub / 'judge_input.json'), require_complete=False)
            for k, c in cs.items():
                lab['%s|%s' % (c['condition'], c['pair_id'])] = v[k]['label'] if v[k]['status'] == 'scored' else None
        out = {c: {} for c in plan['conditions']}; cnt = collections.Counter()
        for key, kind in plan['per'].items():
            cond, q = key.split('|', 1)
            if kind == 'not_submitted':
                out[cond][q] = {'sub': False, 'lo': 0, 'hi': 0, 'lab': '-'}; cnt[cond + ' not_submitted'] += 1; continue
            if kind == 'axis':
                x = lab.get(key)
                if x is None: out[cond][q] = {'sub': True, 'lo': -1, 'hi': 1, 'lab': '?'}; cnt[cond + ' axis_?'] += 1
                else: out[cond][q] = {'sub': True, 'lo': PTS[x], 'hi': PTS[x], 'lab': x}; cnt[cond + ' axis_' + x] += 1
                continue
            vv = V.get(plan['family'][key]['sha'])
            if not vv or vv.get('status') != 'scored':
                out[cond][q] = {'sub': True, 'lo': -1, 'hi': 1, 'lab': 'J?'}; cnt[cond + ' joint_?'] += 1; continue
            vd = vv['verdict']; al = vd['allowed_labels'] if vd['label'] == 'U' else [vd['label']]
            p = [PTS[a] for a in al]
            out[cond][q] = {'sub': True, 'lo': min(p), 'hi': max(p), 'lab': 'J' + vd['label'] + ('' if vd['label'] != 'U' else '/' + ''.join(al))}
            cnt[cond + ' joint_' + vd['label']] += 1
        res = {'source': plan['source'], 'source_sha256': plan['source_sha256'], 'n': plan['n'], 'labels': out, 'counts': dict(cnt),
               'nets': {c: [sum(x['lo'] for x in out[c].values()), sum(x['hi'] for x in out[c].values())] for c in out}}
        (d / 'labels.json').write_text(json.dumps(res, sort_keys=True, ensure_ascii=False, indent=1))
        print('SCORE', name, json.dumps(res['nets']), json.dumps(res['counts'], sort_keys=True), flush=True)

def export(name, script, split, crun, ceon, gens):
    """e44 export of new generation files from the run dir (model's code copy and python, as efull_llama_1201_judge)"""
    call([XCODE / 'scripts/review_checks' / script, 'prompt', 'export', '--source-run', SRUN, '--run-dir', RUN, '--e-on', 'E2',
          '--c-run-dir', R / crun, '--c-e-on', ceon, '--split', split, '--gen', *gens, '--name', name], OUT / 'logs/export.log', XCODE, exe=XPY)
    print('EXPORTED', RUN / 'eval_extra' / ('judge_' + split) / (name + '.json'), flush=True)

def bothblank(src, co, ce, idspec, dst):
    """12-03: the four-row cells of a judge input (blank = rule_abstain or empty text, the judge's not-submitted rule);
    writes the both-blank question list (JSON) and prints the counts"""
    e = json.loads(Path(src).read_bytes()); ids = ids_of(idspec); want = set(ids)
    rows = {r['pair_id']: r for r in e['evaluations'] if r['pair_id'] in want}
    assert len(rows) == len(want), (len(rows), len(want))
    bl = lambda r, c: bool(r['rule_abstain'][c]) or not r['outputs'][c].strip()  # noqa: E731
    cnt = collections.Counter((('O blank' if bl(r, co) else 'O ans'), ('E blank' if bl(r, ce) else 'E ans')) for r in rows.values())
    bb = [q for q in ids if bl(rows[q], co) and bl(rows[q], ce)]
    Path(dst).write_text(json.dumps(bb))
    four = {'%s / %s' % (o, e): [q for q in ids if (('O blank' if bl(rows[q], co) else 'O ans'), ('E blank' if bl(rows[q], ce) else 'E ans')) == (o, e)]
            for o in ('O ans', 'O blank') for e in ('E ans', 'E blank')}
    Path(str(dst)[:-5] + '_rows.json').write_text(json.dumps(four, indent=1))   # 12-03: the four id lists
    print('BOTHBLANK', src, co, ce, len(ids), {'%s / %s' % k: v for k, v in sorted(cnt.items())}, '->', dst, len(bb), flush=True)

def export_ord(name, gen_dir, arms):
    """TriviaQA tune judge input of the given arms (newsets_gen.run_export, as efull_llama_1201_judge.export_ordinary)"""
    from types import SimpleNamespace
    sys.path[:0] = [str(I / 'diag'), str(ICODE / 'scripts/newsets'), str(ICODE / 'scripts/review_checks'), str(ICODE)]
    import newsets_gen as G
    dst = OUT / 'inputs' / (name + '.json'); dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): raise SystemExit('%s exists' % dst)
    G.run_export(SimpleNamespace(task='triviaqa', model=NG, split='tune', items=I / 'newsets/bank/triviaqa_bank_20261119.jsonl',
                                 only_arms=list(arms), gen_dir=Path(gen_dir), pro100=False, out=dst))
    print('EXPORTED', dst, flush=True)

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    ph = sys.argv[1]
    if ph == 'export': export(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6], sys.argv[7:])
    elif ph == 'export_ord': export_ord(sys.argv[2], sys.argv[3], sys.argv[4:])
    elif ph == 'bothblank': bothblank(sys.argv[2], sys.argv[3], sys.argv[4], sys.argv[5], sys.argv[6])
    elif ph == 'prep': prep(sys.argv[2:])
    elif ph == 'pay': pay(sys.argv[2:])
    elif ph == 'joint': joint(sys.argv[2])
    elif ph == 'score': score(sys.argv[2:])
    else: raise SystemExit('unknown phase')
