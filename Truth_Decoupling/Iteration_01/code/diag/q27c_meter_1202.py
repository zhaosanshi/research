"""q27c_meter_1202 (executor, Claude Opus 5.5, 2026-12-03): copy of q9e9_meter_1202.py (= efull_llama_1201_meter.py, itself a copy
of GPT's metered_v3.py) with its own ledger under results/efull_1201/qwen3.8-27b/q27c_1202/judge/billing and cap 3 CNY (task
budget; the guard keeps 0.50 CNY back, so at most 2.50 CNY is spent). Everything else unchanged.
Original docstring follows.
efull_llama_1201: copy of GPT's metered_v3.py (gpt_tools_20261201/e_selection_trivia_0004) with its own ledger.
Changes from the original: ledger directory (ours, under results/efull_1201/llama3.1-8b/judge/billing), cap 15 CNY,
no prior-smoke reserve, run labels relative to our judge root, and EFULL_NO_PAY=1 turns every wire call into a hard stop
(cache-only replay); EFULL_JUDGE_MODEL names the only model allowed on the wire (default deepseek-v4-pro;
the flash agreement check sets deepseek-flash). Transport-only instrumentation; the official judge receives exactly the original request."""
import contextlib,datetime,fcntl,json,os,sys,time,urllib.request,uuid
from pathlib import Path
BASE=Path('/workspace/Truth_Decoupling/Iteration_01/results/efull_1201/qwen3.8-27b/q27c_1202/judge');METER=BASE/'billing';METER.mkdir(parents=True,exist_ok=True);CAP=3.;FLOOR=10.;PRICE={'hit':.15,'miss':4.5,'completion':13.5}; Z=datetime.timezone(datetime.timedelta(hours=8));
def now():return datetime.datetime.now(Z)
def good_window(t):return t.weekday()>=5 or not (830<=t.hour*100+t.minute<1200 or 1400<=t.hour*100+t.minute<1800)
def balance():
    key=Path(os.environ['DEEPSEEK_API_KEY_FILE']).read_text().strip();q=urllib.request.Request('https://api.deepseek.com/user/balance',headers={'Authorization':'Bearer '+key});
    with urllib.request.urlopen(q,timeout=15) as r: doc=json.loads(r.read())
    vals=[float(x['total_balance']) for x in doc['balance_infos'] if x['currency']=='CNY'];assert len(vals)==1 and doc['is_available'];return vals[0]
@contextlib.contextmanager
def ledger():
    p=METER/'ledger.json';l=METER/'ledger.lock'
    with l.open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX);d=json.loads(p.read_bytes()) if p.exists() else dict(cap_cny=CAP,floor_cny=FLOOR,pricing_cny_per_million=PRICE,calls={},confirmed_usage_cny=0.0,holds_cny=0.0,prior_smoke_unknown_fee_reserve_cny=0.0,balance_snapshots=[])
        if d['cap_cny']!=CAP or d['floor_cny']!=FLOOR:raise SystemExit('different spend scope')
        yield d
        tmp=p.with_suffix('.tmp');tmp.write_text(json.dumps(d,separators=(',',':')));os.replace(tmp,p)
def fresh(d):
    t=time.time()
    if not d['balance_snapshots'] or t-d['balance_snapshots'][-1]['epoch']>15:
        try:b=balance()
        except Exception as e:raise SystemExit('cannot verify current provider balance: '+type(e).__name__)
        d['balance_snapshots'].append(dict(epoch=t,balance_cny=b,confirmed_usage_cny=d['confirmed_usage_cny']));
    return d['balance_snapshots'][-1]
def run(work):
    import openai,httpx2 as httpx
    dry=openai.OpenAI(api_key='LOCAL-NO-REQUEST');assert isinstance(dry._client,httpx.Client) and dry._client.send.__func__ is httpx.Client.send;dry.close()
    from judge_two_axis_run import main as official
    original=httpx.Client.send
    nopay=os.environ.get('EFULL_NO_PAY')=='1'
    def transport(self,request,*a,**kw):
        if nopay:raise SystemExit('cache-only replay refuses a missing request')
        if request.method!='POST' or not request.url.path.rstrip('/').endswith('/chat/completions'):raise SystemExit('unrecognized official SDK request path; no call sent')
        q=json.loads(request.content);assert q['model']==os.environ.get('EFULL_JUDGE_MODEL','deepseek-v4-pro') and q['max_tokens']==8 and not q.get('tools') and not q.get('stream');stamp=now();
        if not good_window(stamp):raise SystemExit('outside authorized offpeak window')
        hold=9*(len(request.content)+1024)/1e6+27*(q['max_tokens']+16)/1e6;uid=uuid.uuid4().hex
        with ledger() as d:
            snap=fresh(d);budget_left=CAP-0.50-d['confirmed_usage_cny']-d['holds_cny'];local_since_snapshot=d['confirmed_usage_cny']-snap['confirmed_usage_cny'];available=snap['balance_cny']-local_since_snapshot-d['holds_cny']
            if hold>budget_left or available-hold<FLOOR:raise SystemExit('cost or balance guard stopped this run')
            d['holds_cny']+=hold;d['calls'][uid]=dict(utc=stamp.isoformat(),run=os.path.relpath(str(work),str(BASE)),status='in_flight',reservation_cny=hold)
        try:r=original(self,request,*a,**kw);r.read();data=r.json() if r.is_success else {}
        except Exception as e:
            with ledger() as d:d['calls'][uid].update(status='ambiguous transport; cost bounded',exception=type(e).__name__)
            raise
        uu=data.get('usage') or {}
        if r.is_success and all(k in uu for k in ('prompt_tokens','completion_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens')):
            pt=int(uu['prompt_tokens']);oh=int(uu['prompt_cache_hit_tokens']);om=int(uu['prompt_cache_miss_tokens']);out=int(uu['completion_tokens']);assert oh+om==pt and min(oh,om,out)>=0
            fee=(oh*PRICE['hit']+om*PRICE['miss']+out*PRICE['completion'])/1e6
            with ledger() as d:
                d['holds_cny']-=hold;d['confirmed_usage_cny']+=fee;d['calls'][uid].update(status='billed usage recorded',resolved_model=data.get('model'),http_status=r.status_code,prompt_hit=oh,prompt_miss=om,output=out,fee_cny=fee)
            if fee>hold:raise SystemExit('observed usage exceeded conservative charge bound')
        else:
            with ledger() as d:d['calls'][uid].update(status='unconfirmed charge; reservation held',http_status=r.status_code)
            if r.is_success:raise SystemExit('successful provider response without contracted usage fields')
        return r
    httpx.Client.send=transport
    sys.argv=['judge_two_axis_run.py','llm',str(work),'--judge','pro'];official()
if __name__=='__main__':
    sys.path.insert(0,str(Path.cwd()/'scripts/review_checks'));run(Path(sys.argv[1]))
