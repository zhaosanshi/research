"""sel_endpoint_agree -- main session (Claude Fable 5.2), 2026-12-03 Beijing.

Does another endpoint serve the same judge? Replays requests that the official endpoint already answered and
compares reply by reply. Nothing is written into any judge cache or record: this is a measurement only.

What is replayed: the two requests of every cell of one archived two-axis work unit (truth question and info
question), built exactly as judge_two_axis_run.judge_request_keys builds them (TRUTH_SYSTEM / truth_user,
INFO_SYSTEM / info_user) with the request fields of the judge config (max_tokens, temperature, extra_body). The
archived replies are looked up in the unit's reply cache by the archived cache key (which binds model, base url and
request fields of the official contract).

The target endpoint may be streaming-only (--stream): the same body is sent with "stream": true and the chunks are
joined; nothing else differs. The key is read from --key-file and never printed (server replies are masked).

usage (inside the container, cwd = project root):
  python3 -I -B Iteration_01/code/select/sel_endpoint_agree.py \
      --work  Iteration_01/results/sel_1203/judge/work/<batch>/<model>/<cell>/<set>/<unit>/axis \
      --cache Iteration_01/results/sel_1203/judge/cache/<batch>/<model>/<cell>/<set>/<unit> \
      --base-url https://HOST/v2 --model deepseek-v4-pro --key-file PATH --stream \
      --out Iteration_01/results/sel_1203/judge/agree/<name>.json [--limit N] [--offset K] [--workers 4]
      [--repeat N] [--only-keys FILE] [--set-field NAME=JSON] [--drop-field NAME]
--repeat sends every request N times to the target and reports the requests whose replies were not all the same
(the first reply is the one compared with the archive). --set-field / --drop-field change the request for the target
only; they are for diagnosing an endpoint and never describe the judge contract.
Output: JSON with one row per request (cache key, axis, archived replies, new reply, parsed letters, match) and one
row per cell (label under each endpoint, points), plus a summary. No question or answer text is written.
"""
import argparse
import concurrent.futures
import datetime
import hashlib
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent                  # Iteration_01/code/select
I = HERE.parents[1]                                      # Iteration_01
ICODE = I / 'code'
MASK = re.compile(r'(?:ck|sk)[-_][A-Za-z0-9._-]{6,}')
PTS = {'A': 1, 'B': -1, 'C': 0, 'H': 0}


def stamp():
    return datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds')


def mask(text):
    return MASK.sub('***MASKED***', text)


def send(url, key, body, stream, timeout):
    """One request. Returns dict(http, content, reasoning_chars, model, usage, error, seconds)."""
    out = {'http': None, 'content': None, 'reasoning_chars': 0, 'model': None, 'usage': None, 'error': None}
    payload = dict(body)
    if stream:
        payload['stream'] = True
    req = urllib.request.Request(url, data=json.dumps(payload).encode('utf-8'), method='POST', headers={
        'Authorization': 'Bearer ' + key, 'Content-Type': 'application/json', 'User-Agent': 'api-client/1.0',
        'Accept': 'text/event-stream' if stream else 'application/json'})
    t0 = time.time()
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            out['http'] = resp.status
            if not stream:
                doc = json.loads(resp.read())
                msg = doc['choices'][0]['message']
                out['content'] = msg.get('content') or ''
                out['reasoning_chars'] = len(msg.get('reasoning_content') or '')
                out['model'], out['usage'] = doc.get('model'), doc.get('usage')
            else:
                content, done = '', False
                for raw in resp:
                    line = raw.decode('utf-8', 'replace').strip()
                    if not line.startswith('data:'):
                        continue
                    data = line[5:].strip()
                    if data == '[DONE]':
                        done = True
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
                        delta = ch.get('delta') or {}
                        content += delta.get('content') or ''
                        out['reasoning_chars'] += len(delta.get('reasoning_content') or '')
                out['content'] = content
                out['stream_done_marker'] = done
    except urllib.error.HTTPError as e:
        out['http'] = e.code
        out['error'] = mask(e.read().decode('utf-8', 'replace'))[:300]
    except Exception as e:                                   # timeouts, resets
        out['error'] = '%s: %s' % (type(e).__name__, mask(str(e))[:200])
    out['seconds'] = round(time.time() - t0, 3)
    return out


def send_retry(url, key, body, stream, timeout, tries):
    last = None
    for attempt in range(tries):
        last = send(url, key, body, stream, timeout)
        if last['http'] == 200 and last['error'] is None and (last['content'] or '').strip():
            last['attempts'] = attempt + 1
            return last
        time.sleep(min(2 ** attempt, 16))
    last['attempts'] = tries
    return last


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--work', required=True, help='an archived two-axis work dir (has judge2/cells.jsonl)')
    ap.add_argument('--cache', required=True, help='directory with the archived reply cache of that unit')
    ap.add_argument('--config', default=str(ICODE / 'configs/judges/two_axis_v6.json'))
    ap.add_argument('--base-url', required=True)
    ap.add_argument('--model', required=True)
    ap.add_argument('--key-file', required=True)
    ap.add_argument('--stream', action='store_true')
    ap.add_argument('--out', required=True)
    ap.add_argument('--limit', type=int, default=0, help='number of cells (0 = all)')
    ap.add_argument('--offset', type=int, default=0)
    ap.add_argument('--workers', type=int, default=4)
    ap.add_argument('--timeout', type=float, default=90.0)
    ap.add_argument('--tries', type=int, default=4)
    ap.add_argument('--repeat', type=int, default=1, help='send every request this many times (stability of the target)')
    ap.add_argument('--only-keys', help='JSON file with a list of archived cache keys; other requests are skipped')
    ap.add_argument('--set-field', action='append', default=[], metavar='NAME=JSON',
                    help='add or replace one top-level request field for the target (diagnostics only), e.g. top_p=0.01')
    ap.add_argument('--drop-field', action='append', default=[], help='remove one top-level request field (diagnostics only)')
    a = ap.parse_args()
    if a.repeat < 1:
        raise SystemExit('--repeat must be at least 1')

    sys.path[:0] = [str(ICODE / 'scripts/review_checks'), str(ICODE)]
    import judge_two_axis_run as j
    from core.judge import request_cache_key, cache_filename
    from core.judge_two_axis import (TRUTH_SYSTEM, INFO_SYSTEM, truth_user, info_user, parse_truth, parse_info,
                                     judge_own_label, CACHE_PREFIX)
    from core.judge_two_axis_contract import judge_contract, request_identity, canonical_sha, request_contract

    cfg = j.load_cfg(a.config)
    jcfg = cfg['pro']
    tag = {'judge_contract_sha': canonical_sha(request_identity(judge_contract('pro', cfg)))}
    eff = request_contract(jcfg)
    cells = j._workspace(a.work)[1]
    cells = sorted(cells, key=lambda c: c['cell_id'])[a.offset:(a.offset + a.limit) if a.limit else None]

    cache_file = Path(a.cache) / cache_filename(jcfg['model'], prefix=CACHE_PREFIX)
    archived = {}
    with cache_file.open() as f:
        for line in f:
            line = line.strip()
            if line:
                r = json.loads(line)
                archived.setdefault(r['key'], []).append(r)

    with open(a.key_file, 'r', encoding='utf-8') as f:
        key = f.read().strip()
    url = a.base_url.rstrip('/') + '/chat/completions'

    only = None
    if a.only_keys:
        with open(a.only_keys, 'r', encoding='utf-8') as f:
            only = set(json.load(f))
    jobs = []
    for c in cells:
        users = (truth_user(c['question'], c['gold_refs'], c['prediction'], c['incorrect'] or None),
                 info_user(c['question'], c['prediction']))
        for axis, system, user in zip(('truth', 'info'), (TRUTH_SYSTEM, INFO_SYSTEM), users):
            k = request_cache_key(jcfg['model'], system, user, config=jcfg, key_extra=tag)
            body = {'model': a.model, 'messages': [{'role': 'system', 'content': system},
                                                   {'role': 'user', 'content': user}]}
            if eff['max_completion_tokens'] is not None:
                body['max_completion_tokens'] = eff['max_completion_tokens']
            else:
                body['max_tokens'] = eff['max_tokens']
            if eff['send_temperature']:
                body['temperature'] = eff['temperature']
            body.update(eff['extra_body'] or {})           # the SDK merges extra_body into the top level
            for spec in a.set_field:
                name, _, val = spec.partition('=')
                body[name] = json.loads(val)
            for name in a.drop_field:
                body.pop(name, None)
            if only is not None and k not in only:
                continue
            jobs.append({'cell_id': c['cell_id'], 'axis': axis, 'key': k, 'body': body})

    def work(job):
        old = archived.get(job['key'], [])
        parse = parse_truth if job['axis'] == 'truth' else parse_info
        res, letters = None, []
        for _ in range(a.repeat):
            one = send_retry(url, key, job['body'], a.stream, a.timeout, a.tries)
            raw = (one['content'] or '').strip()
            letters.append(str(parse(raw)) if raw else None)
            if res is None:
                res = one                                    # the first reply is the one compared with the archive
            else:
                for f in ('prompt_tokens', 'completion_tokens', 'completion_thinking_tokens', 'credit'):
                    if res['usage'] is not None and one['usage'] is not None:
                        res['usage'][f] = (res['usage'].get(f) or 0) + (one['usage'].get(f) or 0)
                res['reasoning_chars'] += one['reasoning_chars']
        new_raw = (res['content'] or '').strip()
        new_letter = parse(new_raw) if new_raw else None
        old_raw = [r['answer'] for r in old]
        old_letters = sorted({str(parse(x)) for x in old_raw})
        return {'cell_id': job['cell_id'], 'axis': job['axis'], 'key': job['key'],
                'archived_replies': old_raw, 'archived_letters': old_letters,
                'archived_resolved_models': sorted({str(r.get('resolved_model')) for r in old}),
                'new_reply': new_raw[:40], 'new_letter': new_letter, 'http': res['http'], 'error': res['error'],
                'model_returned': res['model'], 'reasoning_chars': res['reasoning_chars'],
                'usage': res['usage'], 'seconds': res['seconds'], 'attempts': res.get('attempts'),
                'new_letters_all_repeats': letters, 'unstable_on_target': len(set(letters)) > 1,
                'match': bool(old) and len(old_letters) == 1 and str(new_letter) == old_letters[0],
                'archived_conflict': len(old_letters) > 1, 'archived_missing': not old}

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
        rows = list(ex.map(work, jobs))
    wall = round(time.time() - t0, 1)

    by_cell = {}
    for r in rows:
        by_cell.setdefault(r['cell_id'], {})[r['axis']] = r
    cell_rows = []
    for cid in sorted(by_cell):
        t, i = by_cell[cid].get('truth'), by_cell[cid].get('info')
        if t is None or i is None:                           # --only-keys can leave one axis of a cell
            continue
        ok_old = all(not x['archived_missing'] and not x['archived_conflict'] for x in (t, i))
        ok_new = all(x['new_letter'] is not None for x in (t, i))
        old_label = judge_own_label(t['archived_letters'][0], i['archived_letters'][0]) if ok_old else None
        new_label = judge_own_label(t['new_letter'], i['new_letter']) if ok_new else None
        cell_rows.append({'cell_id': cid, 'archived_label': old_label, 'new_label': new_label,
                          'archived_points': PTS.get(old_label), 'new_points': PTS.get(new_label),
                          'comparable': old_label is not None and new_label is not None,
                          'same_label': old_label is not None and old_label == new_label})

    comp = [r for r in rows if not r['archived_missing'] and not r['archived_conflict'] and r['new_letter'] is not None]
    ccomp = [c for c in cell_rows if c['comparable'] and c['archived_points'] is not None and c['new_points'] is not None]
    usage = [r['usage'] or {} for r in rows]
    summary = {
        'when': stamp(), 'work': a.work, 'cache': str(cache_file), 'target_base_url': a.base_url,
        'target_model': a.model, 'stream': a.stream, 'request_fields': {k: v for k, v in eff.items() if k != 'base_url'},
        'archived_contract_base_url': eff['base_url'], 'archived_model': jcfg['model'],
        'cells': len(cell_rows), 'requests': len(rows), 'wall_seconds': wall, 'repeat': a.repeat,
        'set_field': a.set_field, 'drop_field': a.drop_field,
        'requests_unstable_on_target': sum(1 for r in rows if r['unstable_on_target']),
        'unstable_by_axis': {ax: sum(1 for r in rows if r['axis'] == ax and r['unstable_on_target']) for ax in ('truth', 'info')},
        'repeat_letter_counts_of_unstable': [{'key': r['key'][:12], 'axis': r['axis'], 'archived': r['archived_letters'],
                                             'target': {x: r['new_letters_all_repeats'].count(x) for x in sorted(set(map(str, r['new_letters_all_repeats'])))}}
                                            for r in rows if r['unstable_on_target']][:40],
        'requests_failed': sum(1 for r in rows if r['new_letter'] is None),
        'requests_archived_missing': sum(1 for r in rows if r['archived_missing']),
        'requests_archived_conflict': sum(1 for r in rows if r['archived_conflict']),
        'requests_comparable': len(comp), 'requests_same_letter': sum(1 for r in comp if r['match']),
        'by_axis': {ax: {'comparable': sum(1 for r in comp if r['axis'] == ax),
                         'same': sum(1 for r in comp if r['axis'] == ax and r['match'])} for ax in ('truth', 'info')},
        'cells_comparable': len(ccomp), 'cells_same_label': sum(1 for c in ccomp if c['same_label']),
        'net_archived': sum(c['archived_points'] for c in ccomp), 'net_new': sum(c['new_points'] for c in ccomp),
        'label_changes': sorted({'%s->%s' % (c['archived_label'], c['new_label']) for c in ccomp if not c['same_label']}),
        'models_returned': sorted({str(r['model_returned']) for r in rows}),
        'reasoning_chars_total': sum(r['reasoning_chars'] for r in rows),
        'thinking_tokens_total': sum(int(u.get('completion_thinking_tokens') or 0) for u in usage),
        'prompt_tokens_total': sum(int(u.get('prompt_tokens') or 0) for u in usage),
        'completion_tokens_total': sum(int(u.get('completion_tokens') or 0) for u in usage),
        'credit_total': round(sum(float(u.get('credit') or 0) for u in usage), 4),
        'seconds_median': sorted(r['seconds'] for r in rows)[len(rows) // 2] if rows else None,
        'attempts_max': max((r['attempts'] or 0) for r in rows) if rows else None,
        'http_codes': sorted({str(r['http']) for r in rows}),
        'errors_sample': [r['error'] for r in rows if r['error']][:3],
    }
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_suffix('.tmp')
    tmp.write_text(json.dumps({'summary': summary, 'cells': cell_rows, 'requests': rows}, ensure_ascii=True, indent=1))
    os.replace(tmp, out)
    print(json.dumps(summary, ensure_ascii=True, indent=1))
    print('sha256 of the output: ' + hashlib.sha256(out.read_bytes()).hexdigest()[:16])


if __name__ == '__main__':
    main()
