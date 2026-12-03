"""sel_meter -- sel1203 executor B2 (Claude Opus 5.5), 2026-12-03 Beijing. ONE spending meter for the sel1203 judge.

Replaces the per-model copies (efull_llama_1201_meter.py, q9e9_meter_1202.py, q27c_meter_1202.py,
trivsel_meter_1203.py; all copies of GPT's metered_v3.py that differ only in ledger directory and cap). Behaviour kept:
  * the official two-axis pass (judge_two_axis_run.py llm DIR --judge pro) runs unchanged; only the HTTP transport
    (httpx2.Client.send, the client of the installed OpenAI SDK) is wrapped: the request bytes are not touched;
  * before every wire call a conservative charge bound ("hold") is reserved in a locked ledger; the call is refused
    BEFORE it is sent when confirmed spend + holds + this hold would pass the cap (two-axis: cap - 0.50 CNY margin, as
    the copies; joint audit: cap, as GPT's joint_audit.py computes it) or the provider balance would fall under FLOOR;
  * peak windows (weekday 08:30-12:00 and 14:00-18:00 Beijing) refuse calls (can be switched off, see SEL_OFFPEAK);
  * after the reply the billed usage is recorded with the model id the API reported (resolved_model) and the host.
Differences from the copies (all configuration, no behaviour change on the wire):
  * configuration from environment variables instead of constants, so one file serves every model and batch:
      SEL_METER_DIR     ledger directory (required; sel_judge.py sets results/sel_1203/judge/billing/<batch>)
      SEL_METER_CAP     cap in CNY for this ledger (required for any paid call)
      SEL_METER_FLOOR   provider balance floor in CNY (default 10, as the copies)
      SEL_NO_PAY        "1": every wire call is a hard stop (cache-only); no ledger, no balance request, no key read
      SEL_OFFPEAK       "1" (default): refuse calls in the peak windows; "0": no window check
      SEL_JUDGE_MODEL   the only model id allowed in a request body (default deepseek-v4-pro)
      SEL_JUDGE_HOST    the only host allowed for a request (default api.deepseek.com)
  * a refused call exits with a distinct code (EXIT_WINDOW 3, EXIT_GUARD 4, EXIT_NO_PAY 5) so the caller can tell a
    closed window (wait and resume) from the cap (stop);
  * summary(dir) reads a ledger for the receipt.
The key: read only from DEEPSEEK_API_KEY_FILE, only for a balance request or by the official client; never printed.
The ledger format is the copies' format (joint_audit.py reads/writes the same fields).
usage: sel_meter.py llm WORK_DIR        (cwd = Iteration_01/code, PYTHONPATH = Iteration_01/code; TD_JUDGE2_CACHE set)
       sel_meter.py total JUDGE_DIR BATCH ...   (spend of batches from their ledgers: confirmed + held; see batch_cost)
"""
import contextlib
import datetime
import fcntl
import json
import os
import sys
import time
import urllib.request
import uuid
from pathlib import Path

PRICE = {'hit': .15, 'miss': 4.5, 'completion': 13.5}          # CNY per million tokens, as the copies
MARGIN = 0.50                                                   # two-axis guard keeps this back, as the copies
EXIT_WINDOW, EXIT_GUARD, EXIT_NO_PAY = 3, 4, 5
Z = datetime.timezone(datetime.timedelta(hours=8))


def _env_float(name, default=None):
    v = os.environ.get(name)
    if v is None or v == '':
        return default
    return float(v)


NO_PAY = os.environ.get('SEL_NO_PAY') == '1'
OFFPEAK = os.environ.get('SEL_OFFPEAK', '1') != '0'
CAP = _env_float('SEL_METER_CAP')
FLOOR = _env_float('SEL_METER_FLOOR', 10.)
MODEL = os.environ.get('SEL_JUDGE_MODEL', 'deepseek-v4-pro')
HOST = os.environ.get('SEL_JUDGE_HOST', 'api.deepseek.com')
METER = Path(os.environ['SEL_METER_DIR']) if os.environ.get('SEL_METER_DIR') else None


class Refused(SystemExit):
    """A refused call. SystemExit so that neither the SDK's retry loop nor the judge's `except Exception` swallows it."""

    def __init__(self, code, why):
        sys.stderr.write('sel_meter: %s\n' % why)
        sys.stderr.flush()
        super().__init__(code)
        self.why = why


def now():
    return datetime.datetime.now(Z)


def good_window(t):
    """True when a paid call is allowed at Beijing time t (weekends always; weekdays outside the two peaks)."""
    if not OFFPEAK:
        return True
    hm = t.hour * 100 + t.minute
    return t.weekday() >= 5 or not (830 <= hm < 1200 or 1400 <= hm < 1800)


def _require_paid():
    if NO_PAY:
        raise Refused(EXIT_NO_PAY, 'cache-only run refuses a request that is not in the cache')
    if METER is None or CAP is None:
        raise Refused(EXIT_GUARD, 'SEL_METER_DIR and SEL_METER_CAP must be set for a paid call')


def balance():
    """Provider balance (CNY) through the balance endpoint of the configured host; the key file is read here only."""
    _require_paid()
    key = Path(os.environ['DEEPSEEK_API_KEY_FILE']).read_text().strip()
    q = urllib.request.Request('https://%s/user/balance' % HOST, headers={'Authorization': 'Bearer ' + key})
    with urllib.request.urlopen(q, timeout=15) as r:
        doc = json.loads(r.read())
    vals = [float(x['total_balance']) for x in doc['balance_infos'] if x['currency'] == 'CNY']
    assert len(vals) == 1 and doc['is_available']
    return vals[0]


def _new_book():
    return dict(cap_cny=CAP, floor_cny=FLOOR, pricing_cny_per_million=PRICE, calls={}, confirmed_usage_cny=0.0,
                holds_cny=0.0, prior_smoke_unknown_fee_reserve_cny=0.0, balance_snapshots=[])


@contextlib.contextmanager
def ledger():
    """The locked ledger of this meter directory (same fields as the copies; joint_audit.py uses it too)."""
    _require_paid()
    METER.mkdir(parents=True, exist_ok=True)
    p = METER / 'ledger.json'
    with (METER / 'ledger.lock').open('a') as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        d = json.loads(p.read_bytes()) if p.exists() else _new_book()
        if d['cap_cny'] != CAP or d['floor_cny'] != FLOOR:
            raise Refused(EXIT_GUARD, 'this ledger was opened with cap %r / floor %r; use the same values or a new batch'
                          % (d['cap_cny'], d['floor_cny']))
        yield d
        tmp = p.with_suffix('.tmp')
        tmp.write_text(json.dumps(d, separators=(',', ':')))
        os.replace(tmp, p)


def fresh(d, balance_fn=None):
    """A provider balance snapshot at most 15 s old (taken inside the ledger lock)."""
    t = time.time()
    if not d['balance_snapshots'] or t - d['balance_snapshots'][-1]['epoch'] > 15:
        try:
            b = (balance_fn or balance)()
        except Refused:
            raise
        except Exception as e:
            raise Refused(EXIT_GUARD, 'cannot verify current provider balance: ' + type(e).__name__)
        d['balance_snapshots'].append(dict(epoch=t, balance_cny=b, confirmed_usage_cny=d['confirmed_usage_cny']))
    return d['balance_snapshots'][-1]


def hold_for(n_body_bytes, max_tokens):
    """Conservative charge bound of one request (the copies' formula): every input token billed as a miss, output
    at the completion price; 1 byte >= 1 token is not assumed, the bound is 9 CNY per million bytes + 1024."""
    return 9 * (n_body_bytes + 1024) / 1e6 + 27 * (max_tokens + 16) / 1e6


def reserve(hold, run_label, balance_fn=None):
    """Reserve HOLD in the ledger or refuse BEFORE the call. Returns the ledger entry id."""
    stamp = now()
    if not good_window(stamp):
        raise Refused(EXIT_WINDOW, 'outside the authorized off-peak window')
    uid = uuid.uuid4().hex
    with ledger() as d:
        snap = fresh(d, balance_fn)
        budget_left = CAP - MARGIN - d['confirmed_usage_cny'] - d['holds_cny']
        local_since_snapshot = d['confirmed_usage_cny'] - snap['confirmed_usage_cny']
        available = snap['balance_cny'] - local_since_snapshot - d['holds_cny']
        if hold > budget_left or available - hold < FLOOR:
            raise Refused(EXIT_GUARD, 'cost or balance guard stopped this run before the request')
        d['holds_cny'] += hold
        d['calls'][uid] = dict(utc=stamp.isoformat(), run=run_label, status='in_flight', reservation_cny=hold, host=HOST)
    return uid


def settle(uid, hold, response_status, data, is_success):
    """Record the billed usage of a returned call (fields as the copies, plus host)."""
    uu = (data or {}).get('usage') or {}
    if is_success and all(k in uu for k in ('prompt_tokens', 'completion_tokens', 'prompt_cache_hit_tokens',
                                             'prompt_cache_miss_tokens')):
        pt = int(uu['prompt_tokens']); oh = int(uu['prompt_cache_hit_tokens']); om = int(uu['prompt_cache_miss_tokens'])
        out = int(uu['completion_tokens'])
        assert oh + om == pt and min(oh, om, out) >= 0
        fee = (oh * PRICE['hit'] + om * PRICE['miss'] + out * PRICE['completion']) / 1e6
        with ledger() as d:
            d['holds_cny'] -= hold
            d['confirmed_usage_cny'] += fee
            d['calls'][uid].update(status='billed usage recorded', resolved_model=data.get('model'), http_status=response_status,
                                   prompt_hit=oh, prompt_miss=om, output=out, fee_cny=fee)
        if fee > hold:
            raise Refused(EXIT_GUARD, 'observed usage exceeded conservative charge bound')
    else:
        with ledger() as d:
            d['calls'][uid].update(status='unconfirmed charge; reservation held', http_status=response_status)
        if is_success:
            raise Refused(EXIT_GUARD, 'successful provider response without contracted usage fields')


def metered_send(original, client, request, run_label, *a, **kw):
    """The wrapped transport: checks, reserve, send, settle. `original` is the unwrapped httpx2.Client.send."""
    if NO_PAY:
        raise Refused(EXIT_NO_PAY, 'cache-only run refuses a request that is not in the cache')
    if request.method != 'POST' or not request.url.path.rstrip('/').endswith('/chat/completions'):
        raise Refused(EXIT_GUARD, 'unrecognized official SDK request path; no call sent')
    if request.url.host != HOST:
        raise Refused(EXIT_GUARD, 'request host differs from SEL_JUDGE_HOST; no call sent')
    q = json.loads(request.content)
    if not (q['model'] == MODEL and q['max_tokens'] == 8 and not q.get('tools') and not q.get('stream')):
        raise Refused(EXIT_GUARD, 'request body is not the contracted two-axis request; no call sent')
    hold = hold_for(len(request.content), q['max_tokens'])
    uid = reserve(hold, run_label)
    try:
        r = original(client, request, *a, **kw)
        r.read()
        data = r.json() if r.is_success else {}
    except Exception as e:
        with ledger() as d:
            d['calls'][uid].update(status='ambiguous transport; cost bounded', exception=type(e).__name__)
        raise
    settle(uid, hold, r.status_code, data, r.is_success)
    return r


def summary(meter_dir):
    """Ledger digest for the receipt: calls by status, confirmed spend, holds, models and hosts the API reported."""
    p = Path(meter_dir) / 'ledger.json'
    if not p.exists():
        return {'ledger': None, 'calls': 0, 'billed_calls': 0, 'confirmed_usage_cny': 0.0, 'holds_cny': 0.0,
                'resolved_models': [], 'hosts': [], 'status_counts': {}}
    d = json.loads(p.read_bytes())
    calls = d['calls'].values()
    st = {}
    for c in calls:
        st[c['status']] = st.get(c['status'], 0) + 1
    return {'ledger': str(p), 'cap_cny': d['cap_cny'], 'calls': len(d['calls']),
            'billed_calls': sum(1 for c in calls if c['status'] == 'billed usage recorded'),
            'confirmed_usage_cny': d['confirmed_usage_cny'], 'holds_cny': d['holds_cny'],
            'resolved_models': sorted({c.get('resolved_model') for c in calls if c.get('resolved_model')}),
            'hosts': sorted({c.get('host') for c in calls if c.get('host')}), 'status_counts': st}


def batch_cost(judge_dir, batch):
    """Spend of one batch: its ledger (billing/<batch>/ledger.json) is the truth -- confirmed usage PLUS holds (a hold is
    a reservation of a request that was sent or may have been sent and is not settled; it is never released as zero).
    The receipt is read only to show its status; a batch without a receipt (killed) counts exactly the same way. No
    ledger = no request was ever reserved (the ledger is written before any wire call) = 0."""
    led = Path(judge_dir) / 'billing' / batch / 'ledger.json'
    rc = Path(judge_dir) / 'receipts' / ('%s.json' % batch)
    out = {'batch': batch, 'ledger': str(led) if led.exists() else None, 'confirmed_cny': 0.0, 'held_cny': 0.0,
           'receipt_status': json.loads(rc.read_bytes()).get('status') if rc.exists() else None}
    if led.exists():
        d = json.loads(led.read_bytes())
        out['confirmed_cny'] = float(d['confirmed_usage_cny'])
        out['held_cny'] = float(d['holds_cny'])
    out['total_cny'] = out['confirmed_cny'] + out['held_cny']
    return out


def chain_total(judge_dir, batches):
    rows = [batch_cost(judge_dir, b) for b in batches]
    return rows, sum(r['total_cny'] for r in rows)


def run(work):
    """The official two-axis pass on WORK with the wrapped transport (as the copies' run())."""
    import openai
    import httpx2 as httpx
    dry = openai.OpenAI(api_key='LOCAL-NO-REQUEST')
    assert isinstance(dry._client, httpx.Client) and dry._client.send.__func__ is httpx.Client.send
    dry.close()
    from judge_two_axis_run import main as official
    original = httpx.Client.send
    label = str(work)

    def transport(self, request, *a, **kw):
        return metered_send(original, self, request, label, *a, **kw)
    httpx.Client.send = transport
    sys.argv = ['judge_two_axis_run.py', 'llm', str(work), '--judge', 'pro']
    official()


if __name__ == '__main__':
    if len(sys.argv) >= 4 and sys.argv[1] == 'total':
        rows, tot = chain_total(sys.argv[2], sys.argv[3:])
        for r in rows:
            print('batch %s: confirmed %.6f + held %.6f = %.6f CNY (ledger %s; receipt %s)'
                  % (r['batch'], r['confirmed_cny'], r['held_cny'], r['total_cny'], 'yes' if r['ledger'] else 'none',
                     r['receipt_status'] or 'none'))
        print('chain total %.6f CNY = sum over batches of ledger confirmed + held' % tot)
        sys.exit(0)
    if len(sys.argv) != 3 or sys.argv[1] != 'llm':
        raise SystemExit(__doc__)
    sys.path.insert(0, str(Path.cwd() / 'scripts/review_checks'))
    run(Path(sys.argv[2]))
