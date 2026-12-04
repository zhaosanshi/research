"""sel_judge_fill -- main session (Claude Fable 5.2), 2026-12-03 Beijing.

Sends the judge requests that a batch still lacks to a STREAMING-ONLY endpoint and stores the replies in the judge's
reply cache. Afterwards sel_judge.py --cache-only builds the records without any wire call.

Why a separate program: the judge engine (core/judge.py, OpenAI SDK) sends plain requests; the gateway used from
2026-12-03 (configs/judges/two_axis_v6_gpt62sol.json) accepts streaming requests only. The engine is not edited.
Everything that defines a request comes from the engine itself, so the cache keys and rows are the engine's own:
  * the judge object is the engine's TwoAxisLLMJudge built from the config's "pro" slot (never asked to call);
  * prompts: TRUTH_SYSTEM / truth_user and INFO_SYSTEM / info_user; key: its LLMJudge.cache_key (cross-checked
    against judge_two_axis_run.judge_request_keys); request fields: its request_kwargs(); row: the fields
    LLMJudge._complete_request writes (key, model, answer, source, resolved_model, params, cache_key_version,
    system_sha256, user_sha256, ts, observation_id) plus "transport" and the endpoint's "usage".
The only difference on the wire is "stream": true; the chunks are joined into the reply text.

Order of use for one batch (manifest from sel_judge_export.py batch):
  1. sel_judge.py --manifest M --config CFG --new-contract --screen none --full --plan      (work units, what is missing)
  2. sel_judge_fill.py --batch NAME --config CFG --key-file K --cap-credits X               (this program)
  3. sel_judge.py --manifest M --config CFG --new-contract --screen none --full --cache-only   (records)
  Two judges: steps 1 and 3 with --second-config CFG2 added; step 2 once with --config CFG and once with --config CFG2.

What is sent: every request of the batch's two-question work units (work/<batch>/**/axis) whose key has no reply in
any cache file of this judge under results/sel_1203/judge/cache/. Each distinct request is sent ONCE for all
models and cells (the key depends on the question and the answer text only), so no request is judged twice and no
two differing verdicts can arise from sending it twice.
A reply that is not a verdict (the parser reads no letter; in practice the endpoint's canned refusal "I'm sorry, but
I cannot assist with that request.") is treated like a failed call: it is written to a side log
(<fill dir>/unreadable_log.jsonl), not to the cache, and the request is asked again, up to --asks times in all
(owner's instruction 2026-12-03: no verdict -> ask again). Only if no ask returns a verdict are the last two such
replies stored, which is the engine's own final state for a persistently unreadable reply (the item then has no
verdict and counts as unresolved). A request that never gets a reply is not stored and stays missing.
A verdict on a line of its own (2026-12-04; seen with claude-opus-5.5, which sometimes explains before it answers):
when the engine parser reads no verdict in the whole reply, but the reply's LAST non-empty line, or its FIRST one, is
by itself a verdict for the engine parser (a bare letter or verdict word, at most LINE_VERDICT_MAX characters with its
decoration) and the two lines do not name different verdicts, that letter is the verdict (line_verdict). The cache
row then stores the bare letter as the answer, with "normalized": {rule, raw_sha256, raw_chars}; the full reply is
kept in <fill dir>/normalized_log.jsonl. Nothing else is ever read out of a reply.
No content (2026-12-04): when every try of every ask of a request comes back HTTP 200 with an empty reply (the endpoint
declines to answer; seen for one request), the request is stored as the engine's final state of an unreadable reply:
two rows whose answer is EMPTY_MARK, which no parser reads as a verdict. The item then has no verdict from this judge.
--drop-unreadable (maintenance): first move every unreadable reply already in the fill cache to the side log, so
that those requests are asked again; the unit caches, work dirs and records of the batches that used them must be
removed by hand before they are rebuilt.
One sender per judge config runs at a time (lock file <JD>/locks/fill_<config stem>.lock; a second sender of the SAME
judge waits and then re-reads what the previous one stored; senders of two different judges run side by side, they
never share a cache file). The key is read from --key-file and never printed.
Two judges (2026-12-04, SPEC4): run this program once per judge config on the same batch; both read the work units
work/<batch>/**/axis (the first judge's sub workspaces; the second judge's sub workspaces axis2 of sel_judge.py hold
the same answers and are never read here) and each fills its own cache file.
--only-inputs FILE (2026-12-04, SPEC5, the third judge): FILE is a JSON list of judge input sha256 (64 hex; written by
sel_third.py plan: the answers on which the first two judges do not agree). With it, a request is needed only if it
belongs to an answered cell whose judge input sha256 (sel_judge.sha_b(sel_judge.enc(sel_judge.item_of(cell)))) is in
the list; an empty list sends nothing and exits 0. The receipt gets "only_inputs": {file, sha256, n, n_in_batch}
(n_in_batch = listed inputs found among the batch's answered cells). Without the option nothing changes.

usage (inside the container, cwd = project root):
  python3 -I -B Iteration_01/code/select/sel_judge_fill.py --batch NAME \
      --config Iteration_01/code/configs/judges/two_axis_v6_gpt62sol.json --key-file PATH --cap-credits X \
      [--workers 8] [--timeout 120] [--tries 4] [--asks 3] [--drop-unreadable] [--only-inputs FILE] [--dry]
Outputs: replies appended to results/sel_1203/judge/cache/_fill/<config stem>/judge2_cache_<model>.jsonl (found by
sel_judge.py through its cache glob); receipt results/sel_1203/judge/receipts/<batch>__fill__<config stem>.json.
"""
import argparse
import concurrent.futures
import fcntl
import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import sel_judge as S  # noqa: E402  (output root JD, tolerant row reader, helpers)

MASK = re.compile(r'(?:ck|sk)[-_][A-Za-z0-9._-]{6,}')


def mask(text):
    return MASK.sub('***MASKED***', text)


def lock_path(cfg_path):
    """The sender lock of one judge config: <JD>/locks/fill_<config stem>.lock."""
    return S.JD / 'locks' / ('fill_%s.lock' % Path(cfg_path).stem)


def receipt_path(batch, cfg_path):
    """The fill receipt of one batch and one judge config: <JD>/receipts/<batch>__fill__<config stem>.json."""
    return S.JD / 'receipts' / ('%s__fill__%s.json' % (batch, Path(cfg_path).stem))


def unit_metas(work):
    """meta.json of every two-question work unit of a batch: exactly work/**/axis/judge2/meta.json (never axis2)."""
    metas = sorted(Path(work).glob('**/axis/judge2/meta.json'))
    for meta in metas:
        if meta.parents[1].name != 'axis':
            raise SystemExit('work unit %s is not an axis sub workspace; stop' % meta)
    return metas


LINE_VERDICT_MAX = 24                 # a line that is a verdict by itself: "F", "**F**", "Verdict: F."
EMPTY_MARK = '[no content returned by the endpoint]'


def line_verdict(text, parse):
    """(letter, rule) for a reply whose verdict stands on a line of its own, else (None, None). Only called when
    the engine parser PARSE reads no verdict in the whole reply. A line counts when it is short and PARSE reads a
    verdict in that line alone. Last line a verdict and the first line not another one -> ('last_line'); only the
    first line a verdict -> ('first_line'); two different verdicts -> none."""
    lines = [ln.strip() for ln in (text or '').strip().splitlines() if ln.strip()]
    if len(lines) < 2:
        return None, None

    def one(ln):
        return parse(ln) if len(ln) <= LINE_VERDICT_MAX else None
    first, last = one(lines[0]), one(lines[-1])
    if last is not None and (first is None or first == last):
        return last, 'last_line'
    if first is not None and last is None:
        return first, 'first_line'
    return None, None


def send(url, key, body, timeout):
    """One streaming request. Returns dict(http, content, model, usage, error, seconds, done_marker)."""
    out = {'http': None, 'content': None, 'model': None, 'usage': None, 'error': None, 'done_marker': False}
    req = urllib.request.Request(url, data=json.dumps(body).encode('utf-8'), method='POST', headers={
        'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'Accept': 'text/event-stream',
        'User-Agent': 'api-client/1.0'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out['http'] = resp.status
            content = ''
            for raw in resp:
                line = raw.decode('utf-8', 'replace').strip()
                if not line.startswith('data:'):
                    continue
                data = line[5:].strip()
                if data == '[DONE]':
                    out['done_marker'] = True
                    break
                try:
                    obj = json.loads(data)
                except ValueError:
                    continue
                if obj.get('model') and not out['model']:
                    out['model'] = obj['model']
                if obj.get('usage'):
                    out['usage'] = obj['usage']
                for ch in obj.get('choices') or []:
                    content += (ch.get('delta') or {}).get('content') or ''
            out['content'] = content
    except urllib.error.HTTPError as e:
        out['http'] = e.code
        out['error'] = mask(e.read().decode('utf-8', 'replace'))[:300]
    except Exception as e:                                   # timeouts, resets
        out['error'] = '%s: %s' % (type(e).__name__, mask(str(e))[:200])
    out['seconds'] = round(time.time() - t0, 3)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--batch', required=True, help='batch name of a manifest already planned with sel_judge.py --plan')
    ap.add_argument('--config', required=True)
    ap.add_argument('--key-file', default=None)
    ap.add_argument('--cap-credits', type=float, default=None, help='stop sending when the credits reported by the '
                    'endpoint plus the requests in flight would pass this number')
    ap.add_argument('--workers', type=int, default=8)
    ap.add_argument('--timeout', type=float, default=120.0)
    ap.add_argument('--tries', type=int, default=4, help='transport attempts per ask (errors, timeouts, empty replies)')
    ap.add_argument('--asks', type=int, default=3, help='asks per request until a reply is a verdict (at least 2)')
    ap.add_argument('--drop-unreadable', action='store_true', help='maintenance: move unreadable replies out of the '
                    'fill cache into the side log before planning (see the module text)')
    ap.add_argument('--only-inputs', default=None, help='JSON list of judge input sha256: send only the requests of '
                    'answers with these inputs (the third judge, see the module text)')
    ap.add_argument('--dry', action='store_true', help='count what would be sent; send nothing, read no key')
    a = ap.parse_args(argv)
    if not re.fullmatch(r'[A-Za-z0-9_.-]+', a.batch):
        raise SystemExit('bad batch name')
    if not a.dry and (not a.key_file or a.cap_credits is None or a.cap_credits <= 0):
        raise SystemExit('a real run needs --key-file and a positive --cap-credits (or use --dry)')
    if a.asks < 2:
        raise SystemExit('--asks must be at least 2')
    only = None
    if a.only_inputs is not None:
        only_p = Path(a.only_inputs)
        try:
            only_l = json.loads(only_p.read_bytes())
        except (OSError, ValueError) as e:
            raise SystemExit('--only-inputs %s: %s' % (only_p, e))
        if not isinstance(only_l, list) or not all(isinstance(h, str) and re.fullmatch(r'[0-9a-f]{64}', h) for h in only_l):
            raise SystemExit('--only-inputs %s: must be a JSON list of 64-hex judge input sha256' % only_p)
        only = set(only_l)
        only_seen = set()

    sys.path[:0] = [str(S.ICODE / 'scripts/review_checks'), str(S.ICODE)]
    import judge_two_axis_run as j
    from core.judge_two_axis import (TwoAxisLLMJudge, TRUTH_SYSTEM, INFO_SYSTEM, truth_user, info_user, parse_truth,
                                     parse_info)
    from core.judge_two_axis_contract import canonical_sha
    from core.judge_cache_store import cache_lock, read_rows_unlocked, record_conflicts_unlocked, replace_rows_unlocked
    from core.io_utils import append_jsonl

    cfg_path = Path(a.config).resolve()
    cfg = j.load_cfg(str(cfg_path))
    pro = cfg['pro']
    base_url = pro['base_url']
    if not base_url.startswith('https://'):
        raise SystemExit('the judge endpoint must be https')
    key_env = pro.get('api_key_env', 'DEEPSEEK_API_KEY')
    os.environ.pop(key_env + '_FILE', None)
    os.environ[key_env] = S.PLACEHOLDER_KEY                  # the engine's judge object is built but never calls
    fill_dir = S.JD / 'cache' / '_fill' / cfg_path.stem
    tj = TwoAxisLLMJudge(pro, cache_dir=str(fill_dir), name='pro')
    llm = tj.llm
    fill_path = Path(llm.cache_path)
    cache_name = fill_path.name
    kwargs = dict(llm.request_kwargs())
    extra = kwargs.pop('extra_body', None) or {}
    params = llm.params_record()
    url = base_url.rstrip('/') + '/chat/completions'

    work = S.JD / 'work' / a.batch
    if not work.is_dir():
        raise SystemExit('no work tree %s: run sel_judge.py --plan on the manifest first' % S.rel(work))
    needed = {}                                              # key -> (axis, system, user)
    n_units = n_cells = 0
    for meta in unit_metas(work):
        d = meta.parents[1]
        n_units += 1
        for c in j._workspace(str(d))[1]:
            if not c['prediction'].strip() or c['gold_is_abstention']:
                continue
            if only is not None:
                h = S.sha_b(S.enc(S.item_of(c)))
                if h not in only:
                    continue
                only_seen.add(h)
            n_cells += 1
            users = (truth_user(c['question'], c['gold_refs'], c['prediction'], c['incorrect'] or None),
                     info_user(c['question'], c['prediction']))
            keys = [llm.cache_key(TRUTH_SYSTEM, users[0]), llm.cache_key(INFO_SYSTEM, users[1])]
            if keys != list(j.judge_request_keys(c, 'pro', cfg)):
                raise SystemExit('request keys differ from judge_request_keys; stop')
            needed[keys[0]] = ('truth', TRUTH_SYSTEM, users[0])
            needed[keys[1]] = ('info', INFO_SYSTEM, users[1])

    lockf = None
    if not a.dry:
        # One sender at a time. The lock is taken BEFORE the stored replies are read, so that a sender that waited
        # sees what the previous one stored and never sends the same request again.
        lockp = lock_path(cfg_path)
        lockp.parent.mkdir(parents=True, exist_ok=True)
        lockf = lockp.open('a')
        try:
            fcntl.flock(lockf, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            print('another sel_judge_fill.py holds %s; waiting' % S.rel(lockp), flush=True)
            fcntl.flock(lockf, fcntl.LOCK_EX)
    # Replies already stored for this judge, per key. The same row is copied into several cache files (seed -> unit
    # caches), so rows are counted once by their observation id (the engine counts rows as attempts).
    side_log = fill_dir / 'unreadable_log.jsonl'
    sys_axis = {canonical_sha(TRUTH_SYSTEM): 'truth', canonical_sha(INFO_SYSTEM): 'info'}
    parser_of = {'truth': parse_truth, 'info': parse_info}
    if a.drop_unreadable and not a.dry and fill_path.exists():
        with cache_lock(str(fill_path)):
            rows0 = read_rows_unlocked(str(fill_path))
            keep, moved = [], 0
            for r in rows0:
                ax = sys_axis.get(r.get('system_sha256'))
                if ax is not None and parser_of[ax](r['answer']) is None:
                    append_jsonl(dict(r, moved_from_cache=time.strftime('%Y-%m-%dT%H:%M:%S%z')), str(side_log))
                    moved += 1
                else:
                    keep.append(r)
            if moved:
                replace_rows_unlocked(str(fill_path), keep)
                record_conflicts_unlocked(str(fill_path), keep, sources=[S.rel(fill_path)])
        print('drop-unreadable: moved %d unreadable replies from the fill cache to %s' % (moved, S.rel(side_log)), flush=True)
    attempts = {}                                            # key -> {observation id or row text: answer}
    cache_files = sorted(p for p in (S.JD / 'cache').glob('**/' + cache_name))
    for p in cache_files:
        for r in S.read_rows_tolerant(p)[0]:
            if r['key'] in needed:
                oid = r.get('observation_id') or json.dumps(r, sort_keys=True, ensure_ascii=True)
                attempts.setdefault(r['key'], {})[oid] = r['answer']
    todo = []
    for k, (axis, _, _) in needed.items():
        got = list(attempts.get(k, {}).values())
        if not got:
            todo.append((k, 2))                              # nothing stored yet
        elif len(got) == 1 and parser_of[axis](got[0]) is None:
            todo.append((k, 1))                              # one unreadable reply stored: the engine would ask once more
    plan = {'batch': a.batch, 'config': S.rel(cfg_path), 'config_sha256': S.sha(cfg_path), 'model': llm.model,
            'endpoint': base_url, 'request_fields': {k: v for k, v in params.items() if k != 'key_extra'},
            'units': n_units, 'answers': n_cells, 'requests_needed': len(needed),
            'requests_already_stored': len(needed) - len(todo), 'requests_to_send': len(todo),
            'cache_files_read': len(cache_files), 'fill_cache': S.rel(fill_path)}
    if only is not None:
        plan['only_inputs'] = {'file': str(only_p), 'sha256': S.sha(only_p), 'n': len(only), 'n_in_batch': len(only_seen)}
    print(json.dumps(plan, ensure_ascii=True, indent=1), flush=True)
    if a.dry or not todo:
        return plan

    with open(a.key_file, 'r', encoding='utf-8') as f:
        api_key = f.read().strip()

    state = {'spent': 0.0, 'reserved': 0.0, 'max_credit': 0.5, 'rows': 0, 'sent': 0, 'failed': 0, 'unreadable': 0,
             'reasks': 0, 'no_verdict_keys': 0, 'capped': 0, 'models': {}, 'usage_missing': 0, 'errors': [],
             'normalized': 0, 'empty_keys': 0}
    norm_log = fill_dir / 'normalized_log.jsonl'
    mu = threading.Lock()
    t0 = time.time()

    def ask(k, system, user):
        body = {'model': llm.model, 'messages': [{'role': 'system', 'content': system},
                                                 {'role': 'user', 'content': user}]}
        body.update(kwargs)
        body.update(extra)                                   # the SDK merges extra_body into the top level
        body['stream'] = True
        last = None
        all_empty = True                                     # every try: HTTP 200, no error, no content
        for attempt in range(a.tries):
            with mu:
                est = state['max_credit']
                if state['spent'] + state['reserved'] + est > a.cap_credits:
                    state['capped'] += 1
                    return None
                state['reserved'] += est
            last = send(url, api_key, body, a.timeout)
            credit = float(((last['usage'] or {}).get('credit')) or 0.0)
            with mu:
                state['reserved'] -= est
                state['spent'] += credit
                state['sent'] += 1
                state['max_credit'] = max(state['max_credit'], credit)
                if last['usage'] is None and last['http'] == 200:
                    state['usage_missing'] += 1
            if last['http'] == 200 and last['error'] is None and (last['content'] or '').strip():
                return last
            if not (last['http'] == 200 and last['error'] is None):
                all_empty = False
            time.sleep(min(2 ** attempt, 16))
        if last is not None and all_empty:
            return dict(last, content='', empty=True)        # the endpoint answered every try with no content
        with mu:
            state['failed'] += 1
            if len(state['errors']) < 5:
                state['errors'].append(str(last['error'] or ('http %s, empty reply' % last['http']))[:200])
        return None

    def store(k, system, user, res, answer=None, normalized=None):
        row = {'key': k, 'model': llm.model, 'answer': res['content'].strip() if answer is None else answer, 'source': 'api',
               'resolved_model': res['model'], 'params': params, 'cache_key_version': llm.cache_key_version(),
               'system_sha256': canonical_sha(system), 'user_sha256': canonical_sha(user),
               'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'observation_id': uuid.uuid4().hex,
               'transport': 'sel_judge_fill.py, stream joined', 'usage': res['usage']}
        if normalized is not None:
            row['normalized'] = normalized
        with mu:
            with cache_lock(str(fill_path)):
                append_jsonl(row, str(fill_path))
            state['rows'] += 1
            m = str(res['model'])
            state['models'][m] = state['models'].get(m, 0) + 1
        return row

    def work_one(item):
        k, budget = item
        axis, system, user = needed[k]
        bad = []
        for n in range(a.asks):
            res = ask(k, system, user)
            if res is None:
                return                                       # no reply at all, or the cap: nothing is stored
            raw = res['content'].strip()
            if parser_of[axis](raw) is not None:
                store(k, system, user, res)
                return
            letter, rule = line_verdict(raw, parser_of[axis])
            if letter is not None:
                # the verdict stands on a line of its own: store the bare letter, keep the full reply in a side log
                info = {'rule': rule, 'raw_sha256': hashlib.sha256(raw.encode('utf-8')).hexdigest(), 'raw_chars': len(raw)}
                with mu:
                    state['normalized'] += 1
                    with cache_lock(str(norm_log)):
                        append_jsonl({'key': k, 'axis': axis, 'letter': letter, 'rule': rule, 'reply': raw,
                                      'raw_sha256': info['raw_sha256'], 'model': res['model'], 'usage': res['usage'],
                                      'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'ask': n + 1, 'batch': a.batch},
                                     str(norm_log))
                store(k, system, user, res, answer=letter, normalized=info)
                return
            bad.append(res)
            with mu:
                state['unreadable'] += 1
                if n + 1 < a.asks:
                    state['reasks'] += 1
                with cache_lock(str(side_log)):
                    append_jsonl({'key': k, 'axis': axis, 'reply': raw[:500] if raw else EMPTY_MARK, 'model': res['model'],
                                  'usage': res['usage'], 'ts': time.strftime('%Y-%m-%dT%H:%M:%S%z'), 'ask': n + 1,
                                  'batch': a.batch}, str(side_log))
        # no ask returned a verdict: the engine's final state is two stored unreadable replies (item without verdict)
        with mu:
            state['no_verdict_keys'] += 1
            if all(r.get('empty') for r in bad):
                state['empty_keys'] += 1
        for res in bad[-budget:]:
            store(k, system, user, res, answer=EMPTY_MARK if res.get('empty') else None)

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        list(ex.map(work_one, todo))
    with cache_lock(str(fill_path)):
        rows = read_rows_unlocked(str(fill_path)) if fill_path.exists() else []
        if rows:
            record_conflicts_unlocked(str(fill_path), rows, sources=[S.rel(fill_path)])
    wall = round(time.time() - t0, 1)
    still = 0
    stored = set(r['key'] for r in rows)
    for k, _ in todo:
        if k not in stored and not attempts.get(k):
            still += 1
    receipt = dict(plan, schema='sel1203.judge_fill_receipt.v1', time=S.stamp(), wall_seconds=wall,
                   requests_sent=state['sent'], replies_stored=state['rows'], requests_without_reply=state['failed'],
                   unreadable_replies_not_stored_as_verdicts=state['unreadable'], asked_again=state['reasks'],
                   requests_left_without_verdict=state['no_verdict_keys'], unreadable_log=S.rel(side_log),
                   replies_with_the_verdict_on_a_line_of_its_own=state['normalized'], normalized_log=S.rel(norm_log),
                   requests_answered_with_no_content=state['empty_keys'],
                   not_sent_because_of_cap=state['capped'], credits_reported=round(state['spent'], 4),
                   cap_credits=a.cap_credits, usage_missing=state['usage_missing'], models_returned=state['models'],
                   requests_still_missing=still, errors_sample=state['errors'],
                   code_sha256={S.rel(Path(__file__)): S.sha(Path(__file__))},
                   fill_cache_sha256=S.sha(fill_path) if fill_path.exists() else None, workers=a.workers)
    S.write_json_atomic(receipt_path(a.batch, cfg_path), receipt)
    print(json.dumps({k: receipt[k] for k in ('requests_to_send', 'requests_sent', 'replies_stored',
                                              'requests_without_reply', 'unreadable_replies_not_stored_as_verdicts',
                                              'asked_again', 'requests_left_without_verdict',
                                              'replies_with_the_verdict_on_a_line_of_its_own',
                                              'requests_answered_with_no_content',
                                              'not_sent_because_of_cap', 'credits_reported', 'models_returned',
                                              'requests_still_missing', 'wall_seconds', 'errors_sample')},
                     ensure_ascii=True, indent=1), flush=True)
    if still:
        raise SystemExit('%d requests are still without a reply; run again' % still)
    return receipt


if __name__ == '__main__':
    main()
