"""efull_llama_1201: copy of GPT joint_answer_audit_v1/joint_audit.py for the flash agreement check.
Changes: judge model from env EFULL_JOINT_MODEL (default deepseek-flash); rubric read from GPT's frozen rubric.txt
(unchanged); the reply's resolved model name is recorded instead of being required to equal the request name;
ledger uid prefix carries the model. One blinded joint verdict per exact input. Requires the budget ledger."""
import argparse
import datetime
import fcntl
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import urllib.request

VERSION = 'joint_answer_audit_v1'
FIELDS = {'question', 'gold', 'incorrect', 'prediction'}
MODEL = os.environ.get('EFULL_JOINT_MODEL', 'deepseek-flash')
MAX_TOKENS = 320
HERE = Path('/workspace/Truth_Decoupling/Iteration_01/gpt_tools_20261201/e_selection_trivia_0004/joint_answer_audit_v1')


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), sort_keys=True).encode()


def digest(data):
    return hashlib.sha256(data).hexdigest()


def request(item, rubric):
    if set(item) != FIELDS or not isinstance(item['question'], str) or not item['question'].strip():
        raise ValueError('wrong blind fields or missing question')
    for key in ('gold', 'incorrect'):
        if not isinstance(item[key], list) or not all(isinstance(entry, str) for entry in item[key]):
            raise ValueError('expected list of references')
    if not isinstance(item['prediction'], str):
        raise ValueError('prediction must be literal text')
    return {'model': MODEL, 'temperature': 0, 'max_tokens': MAX_TOKENS, 'thinking': {'type': 'disabled'},
            'response_format': {'type': 'json_object'},
            'messages': [{'role': 'system', 'content': rubric}, {'role': 'user', 'content': encode(item).decode()}]}


def verdict(content):
    doc = json.loads(content)
    if not isinstance(doc, dict) or not isinstance(doc.get('label'), str) or doc['label'] not in {'A','B','C','H','U'}:
        raise ValueError('missing or invalid joint verdict')
    ambiguous = doc['label'] == 'U'
    if set(doc) != {'label','interpretation','reason'} | ({'allowed_labels'} if ambiguous else set()):
        raise ValueError('wrong fields')
    if not all(isinstance(doc[k],str) and doc[k].strip() for k in ('reason','interpretation')):
        raise ValueError('explanation missing')
    if ambiguous:
        labels = doc['allowed_labels']
        if not isinstance(labels,list) or len(labels) < 2 or len(set(labels)) != len(labels) or not set(labels) <= {'A','B','C','H'}:
            raise ValueError('invalid ambiguity set')
    return doc


def write_new(path, data):
    with path.open('xb') as stream:
        stream.write(data)
        stream.flush()
        os.fsync(stream.fileno())


def measured_call(body, key, path, meter):
    stamp = meter.now()
    if not meter.good_window(stamp):
        raise RuntimeError('time window closed')
    path.mkdir(parents=True, exist_ok=True)
    body_bytes = encode(body)
    reqpath = path / 'request.json'
    if reqpath.exists():
        if reqpath.read_bytes() != body_bytes:
            raise ValueError('evidence request changed')
    else:
        write_new(reqpath, body_bytes)
    reply = path / 'raw.json'
    if reply.exists():
        return json.loads(reply.read_bytes())
    # One request per key. A lost connection or crash consumes its reservation
    # until reconciled. Never retry an ambiguous bill or sample a preferred vote.
    uid = VERSION + ':' + MODEL + ':' + key
    hold = 9*(len(body_bytes)+1024)/1e6 + 27*(MAX_TOKENS+16)/1e6
    with meter.ledger() as book:
        if uid in book['calls']:
            raise RuntimeError('request was attempted; inspect receipt before continuing')
        snapshot = meter.fresh(book)
        available = snapshot['balance_cny'] - (book['confirmed_usage_cny'] - snapshot['confirmed_usage_cny']) - book['holds_cny']
        if book['confirmed_usage_cny'] + book['prior_smoke_unknown_fee_reserve_cny'] + book['holds_cny'] + hold > meter.CAP or available-hold < meter.FLOOR:
            raise RuntimeError('spend or balance guard')
        book['holds_cny'] += hold
        book['calls'][uid] = dict(utc=stamp.isoformat(),run=VERSION,status='in_flight',reservation_cny=hold)
    api_key = Path(os.environ['DEEPSEEK_API_KEY_FILE']).read_text().strip()
    wire = urllib.request.Request('https://api.deepseek.com/chat/completions',data=body_bytes,
                                  headers={'Authorization':'Bearer '+api_key,'Content-Type':'application/json'})
    try:
        with urllib.request.urlopen(wire,timeout=90) as result:
            raw = result.read()
        write_new(reply, raw)
        response = json.loads(raw)
        usage = response['usage']
        hit, miss, out = [int(usage[x]) for x in ('prompt_cache_hit_tokens','prompt_cache_miss_tokens','completion_tokens')]
        if hit+miss != int(usage['prompt_tokens']) or min(hit,miss,out) < 0:
            raise ValueError('invalid usage')
        fee = (hit*meter.PRICE['hit']+miss*meter.PRICE['miss']+out*meter.PRICE['completion'])/1e6
        with meter.ledger() as book:
            book['holds_cny'] -= hold
            book['confirmed_usage_cny'] += fee
            book['calls'][uid].update(status='billed usage recorded',resolved_model=response['model'],
                    http_status=200,prompt_hit=hit,prompt_miss=miss,output=out,fee_cny=fee)
        if fee>hold:
            raise RuntimeError('confirmed charge exceeded conservative reservation')
        return response
    except Exception as error:
        with meter.ledger() as book:
            call=book['calls'][uid]
            if call['status']=='in_flight':
                call.update(status='ambiguous transport; cost bounded',exception=type(error).__name__)
        raise


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('packet',type=Path)
    parser.add_argument('output',type=Path)
    parser.add_argument('--meter',type=Path,required=True)
    args = parser.parse_args()
    spec = importlib.util.spec_from_file_location('shared_budget',args.meter)
    meter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(meter)
    rubric = (HERE/'rubric.txt').read_text()
    items = json.loads(args.packet.read_bytes())
    rows = []
    args.output.mkdir(exist_ok=True,parents=True)
    with (args.output/'audit.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        for item in items:
            body = request(item,rubric)
            key = digest(encode(body))
            response = measured_call(body,key,args.output/'requests'/key,meter)
            c = response['choices'][0]
            status = 'scored'
            try:
                if c['finish_reason'] != 'stop':
                    raise ValueError('incomplete answer')
                result = verdict(c['message']['content'])
            except Exception as error:
                status = 'unscored: ' + type(error).__name__ + ': ' + str(error)[:120]
                result = None
            rows.append({'input_sha256':digest(encode(item)), 'request_sha256':key, 'status':status, 'resolved_model':response.get('model'), 'verdict':result})
            print(json.dumps(rows[-1],ensure_ascii=False),flush=True)
        data=encode({'rubric_sha256':digest(rubric.encode()),'source_sha256':digest(Path(__file__).read_bytes()),
                     'packet_sha256':digest(args.packet.read_bytes()),'model':MODEL,'rows':rows})
        receipt=args.output/(args.packet.stem+'.receipt.json')
        if receipt.exists():
            if receipt.read_bytes()!=data:
                raise ValueError('receipt changed')
        else:
            write_new(receipt,data)


if __name__=='__main__':
    main()
