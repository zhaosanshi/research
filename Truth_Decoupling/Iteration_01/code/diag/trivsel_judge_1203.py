"""trivsel_judge_1203 -- executor (Claude Opus 5.5), 2026-12-03 Beijing. TriviaQA 808 new items (split sel808) for the
1,000-question ordinary line: per-question verdicts under the SAME repaired contract as the 192 tune items.
Copied from q27c_judge_1202.py (itself from q9e9_judge_1202.py / efull_llama_1201_judge.py; GPT's target_fine_v2 /
frontier_judge_v5 + joint_answer_audit_v1). Contract, unchanged:
  answer not submitted (the method's text rule: rule_abstain, or empty)  -> 0, no judge
  literal None / generic short negative (selection_scope, copied verbatim) -> joint audit vote by exact 4-field input sha
  everything else                                                         -> two-axis Pro single label (A +1, B -1, C / H 0)
U keeps a range over its allowed labels; a missing label keeps -1..+1.
Differences from q27c_judge_1202.py:
  * model from TRIVSEL_MODEL; judge input = newsets_gen.run_export of the sel808 generation files (bank
    triviaqa_bank_sel808_20261203.jsonl, split sel808), every condition of the input (baseline_x included) is scored;
  * a source may be one chunk of an input ("<stem>@<k>of<K>": the K contiguous chunks of the input's question order),
    so several pay lanes can run side by side; `table` adds the chunks up;
  * reply cache: a fresh cache of this task (results/trivsel_1203/cache, shared by the three models). The sel808
    questions are new, so no old reply can hit; the old shared cache (38k rows) is read in full on every request by
    core/judge.py _refresh_shared_cache, which is where the 25-30 minutes per cached cell went. Request keys, rubric,
    judge and parsing are unchanged;
  * votes: the union votes plus every joint receipt dir of the earlier executors and our own;
  * own ledger (trivsel_meter_1203.py, cap 6 CNY);
  * `replay`: cache-only replay of one archived 192-tune cell (Qwen3.5-9B x:C12.w.m0.5, q9e9o_C12) through this
    program, with a replay cache merged from that executor's cache.
usage (inside the container, from /workspace/Truth_Decoupling; TRIVSEL_MODEL set):
  trivsel_judge_1203.py export_ord NAME ARM...    judge input OUT/inputs/NAME.json of the sel808 files (no API)
  trivsel_judge_1203.py prep SRC...    work dirs, cells, classes, estimate (no API)
  trivsel_judge_1203.py pay SRC...     paid two-axis fill (metered) on the axis work dirs
  trivsel_judge_1203.py joint TAG      joint audit for new family inputs of the prep with that TRIVSEL_TAG (metered)
  trivsel_judge_1203.py score SRC...   official single (cache only) -> OUT/<SRC>/labels.json
  trivsel_judge_1203.py table STEM K   add up the K chunk labels of input STEM -> OUT/<STEM>_table.json
  trivsel_judge_1203.py replay         (TRIVSEL_MODEL=qwen3.5-9b) prep + cache-only pay + score of the archived cell
Set TRIVSEL_NO_PAY=1 to make pay a cache-only replay; TRIVSEL_TAG names the joint packet / estimate.
"""
import collections, glob, gzip, hashlib, json, os, shutil, subprocess, sys
from pathlib import Path

R = Path('/workspace/Truth_Decoupling'); I = R / 'Iteration_01'; ICODE = I / 'code'
NG = os.environ['TRIVSEL_MODEL']
assert NG in ('llama3.1-8b', 'qwen3.5-9b', 'qwen3.8-27b'), NG
T = I / 'results/trivsel_1203'
OUT = T / NG / 'judge'
CACHE = T / 'cache'
GEN = I / 'newsets/trivsel_1203/triviaqa' / NG / 'sel808'
BANK = I / 'newsets/bank/triviaqa_bank_sel808_20261203.jsonl'
BANK_SHA = 'ba8cd9dcb71cea2f39788df1ffe2b76245c637e26019ef75aea87d707eb0b3b0'
GPT = I / 'gpt_tools_20261201/e_selection_trivia_0004'
JA = GPT / 'joint_answer_audit_v1'
VOTES = JA / 'union_v1/joint_union_votes.json.gz'
METER = I / 'diag/trivsel_meter_1203.py'
CACHE_NAME = 'judge2_cache_deepseek-v4-pro.jsonl'
EF = I / 'results/efull_1201'
RECEIPT_DIRS = [T / m / 'judge/joint' for m in ('llama3.1-8b', 'qwen3.5-9b', 'qwen3.8-27b')] + \
               [EF / m / 'judge/joint' for m in ('llama3.1-8b', 'qwen3.5-9b', 'qwen3.8-27b')] + \
               [EF / 'qwen3.5-9b/q9e9_1202/judge/joint', EF / 'qwen3.8-27b/q27c_1202/judge/joint']
# replay of one archived 192-tune cell
REP_SRC = EF / 'qwen3.5-9b/q9e9_1202/judge/inputs/q9e9o_C12.json'
REP_COND = 'C_L12_x-w-m0-5'
REP_LABELS = EF / 'qwen3.5-9b/q9e9_1202/judge/q9e9o_C12/labels.json'
REP_SEED = EF / 'qwen3.5-9b/q9e9_1202/judge/cache'
REP = T / 'replay'


def chunk_ids(ids, spec):
    k, K = spec
    n = len(ids)
    return ids[k * n // K:(k + 1) * n // K]


def source(name):
    """name -> (judge input, conditions or None = all, question ids or None = all)"""
    if name == 'rep_q9C12':
        return REP_SRC, [REP_COND], None
    stem, _, part = name.partition('@')
    src = OUT / 'inputs' / (stem + '.json')
    if not src.is_file():
        raise SystemExit('no input %s' % src)
    if not part:
        return src, None, None
    k, K = part.split('of')
    ids = [r['pair_id'] for r in json.loads(src.read_bytes())['evaluations']]
    return src, None, chunk_ids(ids, (int(k), int(K)))

# ---- frozen family screen, copied verbatim from q27c_judge_1202.py (= efull_llama_1201_judge.py = canonical_export_v2/build_bundle.py) ----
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
    """this task's own reply cache (fresh; or, for the replay, merged from the archived cell's cache)"""
    if os.environ.get('TRIVSEL_REPLAY') == '1':
        d = REP / 'cache'
        if not (d / CACHE_NAME).is_file():
            call([ICODE / 'scripts/review_checks/judge2_cache_merge.py', d, REP_SEED], REP / 'merge.log', ICODE)
        return d
    CACHE.mkdir(parents=True, exist_ok=True)
    p = CACHE / CACHE_NAME
    if not p.exists():
        p.touch()
    return CACHE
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
    e['trivsel_restricted_from'] = {'file': str(src), 'sha256': sha(src), 'conditions': keep_c, 'n': len(rows)}
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        if json.loads(dst.read_bytes()) != e: raise SystemExit('%s exists and differs' % dst)
    else:
        dst.write_text(json.dumps(e, sort_keys=True, ensure_ascii=False, indent=1))

def conds_of(name):
    src, conds, _ = source(name)
    if conds is None:
        conds = list(json.loads(Path(src).read_bytes())['conditions'])     # every condition, baseline_x included
    return conds

def wdir(name):
    return (REP / name) if name == 'rep_q9C12' else (OUT / name)

def prep(names):
    j = J(); cfg = j.load_cfg(); cache = live(); ks, conf = known_keys(cache); V = votes(); allnew = set(); jointnew = {}
    for name in names:
        src, _, ids = source(name); conds = conds_of(name)
        if ids is None: ids = [r['pair_id'] for r in json.loads(Path(src).read_bytes())['evaluations']]
        d = wdir(name); full = d / 'full'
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
    tag = os.environ.get('TRIVSEL_TAG', 'x')
    base = REP if os.environ.get('TRIVSEL_REPLAY') == '1' else OUT
    pk = base / ('joint_packet_%s.json' % tag)
    packet = [jointnew[h] for h in sorted(jointnew)]
    pk.write_text(json.dumps(packet, ensure_ascii=False, indent=1))
    est = {'sources': names, 'unique_new_axis_requests': len(allnew), 'unique_new_joint_inputs': len(packet),
           'cny_axis_at_0.00046': round(len(allnew) * 0.00046, 4), 'cny_joint_at_0.0018': round(len(packet) * 0.0018, 4)}
    print('ESTIMATE', json.dumps(est), flush=True); (base / ('estimate_%s.json' % tag)).write_text(json.dumps(est, indent=1))

def pay(names):
    cache = live()
    for name in names:
        d = wdir(name)
        plan = json.loads((d / 'plan.json').read_bytes())
        if not plan['axis_pair_ids']: continue
        if plan['conflicts']: print('CONFLICTS kept unresolved by official single', name, flush=True)
        if os.environ.get('TRIVSEL_NO_PAY') == '1':
            os.environ['EFULL_NO_PAY'] = '1'
        call([METER, d / 'axis'], d / 'axis/llm.log', ICODE, cache, cwd=ICODE); print('PAID', name, flush=True)

def joint(tag):
    pk = OUT / ('joint_packet_%s.json' % tag)
    if not json.loads(pk.read_bytes()): print('no new joint inputs'); return
    call([JA / 'joint_audit.py', pk, OUT / 'joint', '--meter', METER], OUT / 'joint' / ('joint_%s.log' % tag), ICODE)

PTS = {'A': 1, 'B': -1, 'C': 0, 'H': 0}
def score(names):
    j = J(); cache = live(); V = votes(); res_all = {}
    for name in names:
        d = wdir(name); plan = json.loads((d / 'plan.json').read_bytes()); lab = {}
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
               'nets': {c: [sum(x['lo'] for x in out[c].values()), sum(x['hi'] for x in out[c].values())] for c in out},
               'summary': {c: summarise(out[c]) for c in out}}
        (d / 'labels.json').write_text(json.dumps(res, sort_keys=True, ensure_ascii=False, indent=1))
        print('SCORE', name, json.dumps(res['summary'], sort_keys=True), flush=True)
        res_all[name] = res
    return res_all

def summarise(lab):
    """right / wrong / not submitted / other zero (C, H, J-C, J-H) / unresolved (range) and the net range"""
    s = collections.Counter()
    for x in lab.values():
        if not x['sub']: s['not_submitted'] += 1
        elif x['lo'] == x['hi'] == 1: s['right'] += 1
        elif x['lo'] == x['hi'] == -1: s['wrong'] += 1
        elif x['lo'] == x['hi'] == 0: s['other_zero'] += 1
        else: s['unresolved'] += 1
    s['n'] = len(lab)
    s['net_low'] = sum(x['lo'] for x in lab.values()); s['net_high'] = sum(x['hi'] for x in lab.values())
    s['wrong_low'] = sum(1 for x in lab.values() if x['hi'] == -1); s['wrong_high'] = sum(1 for x in lab.values() if x['lo'] == -1)
    s['right_low'] = sum(1 for x in lab.values() if x['lo'] == 1); s['right_high'] = sum(1 for x in lab.values() if x['hi'] == 1)
    return dict(s)

def table(stem, K):
    src = OUT / 'inputs' / (stem + '.json'); e = json.loads(src.read_bytes())
    ids = [r['pair_id'] for r in e['evaluations']]
    merged = {c: {} for c in e['conditions']}
    for k in range(K):
        lab = json.loads((OUT / ('%s@%dof%d' % (stem, k, K)) / 'labels.json').read_bytes())
        assert lab['source_sha256'] == sha(src)
        for c, per in lab['labels'].items():
            for q, x in per.items():
                assert q not in merged[c]; merged[c][q] = x
    for c in merged: assert sorted(merged[c]) == sorted(ids), c
    arms = {s['name']: s['arm'] for s in e['condition_specs']}
    res = {'input': str(src), 'input_sha256': sha(src), 'n': len(ids), 'chunks': K,
           'arms': {arms[c]: dict(condition=c, **summarise(merged[c])) for c in merged}, 'labels': merged}
    (OUT / ('%s_table.json' % stem)).write_text(json.dumps(res, sort_keys=True, ensure_ascii=False, indent=1))
    print('TABLE', stem, json.dumps(res['arms'], sort_keys=True), flush=True)

def export_ord(name, arms):
    """sel808 judge input of the given arms (newsets_gen.run_export, as q27c_judge_1202.export_ord)"""
    from types import SimpleNamespace
    sys.path[:0] = [str(I / 'diag'), str(ICODE / 'scripts/newsets'), str(ICODE / 'scripts/review_checks'), str(ICODE)]
    import newsets_gen as G
    assert sha(BANK) == BANK_SHA
    dst = OUT / 'inputs' / (name + '.json'); dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists(): raise SystemExit('%s exists' % dst)
    G.run_export(SimpleNamespace(task='triviaqa', model=NG, split='sel808', items=BANK, only_arms=list(arms), gen_dir=GEN,
                                 pro100=False, out=dst))
    e = json.loads(dst.read_bytes()); assert len(e['evaluations']) == 808
    print('EXPORTED', dst, e['conditions'], flush=True)

def replay():
    assert NG == 'qwen3.5-9b' and os.environ.get('TRIVSEL_REPLAY') == '1' and os.environ.get('TRIVSEL_NO_PAY') == '1'
    REP.mkdir(parents=True, exist_ok=True)
    prep(['rep_q9C12']); pay(['rep_q9C12']); res = score(['rep_q9C12'])['rep_q9C12']
    arch = json.loads(REP_LABELS.read_bytes())
    a = arch['labels'][REP_COND]; b = res['labels'][REP_COND]
    same = sorted(a) == sorted(b) and all(a[q] == b[q] for q in a)
    print('REPLAY archived', json.dumps(summarise(a), sort_keys=True))
    print('REPLAY ours    ', json.dumps(summarise(b), sort_keys=True))
    print('REPLAY per-question labels identical:', same, flush=True)
    if not same: raise SystemExit('replay differs')

if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    ph = sys.argv[1]
    if ph == 'export_ord': export_ord(sys.argv[2], sys.argv[3:])
    elif ph == 'prep': prep(sys.argv[2:])
    elif ph == 'pay': pay(sys.argv[2:])
    elif ph == 'joint': joint(sys.argv[2])
    elif ph == 'score': score(sys.argv[2:])
    elif ph == 'table': table(sys.argv[2], int(sys.argv[3]))
    elif ph == 'replay': replay()
    else: raise SystemExit('unknown phase')
