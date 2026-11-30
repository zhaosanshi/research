"""Bounded, concurrent runner for the frozen joint rubric; never replace an old vote."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import fcntl
import importlib.util
import json
from pathlib import Path

import joint_audit as J


def load_meter(path):
    spec = importlib.util.spec_from_file_location('shared_budget', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def score_one(item, rubric, request_root, meter):
    body = J.request(item, rubric)
    request_hash = J.digest(J.encode(body))
    identity = {'input_sha256': J.digest(J.encode(item)), 'request_sha256': request_hash}
    folder = request_root / request_hash
    folder.mkdir(parents=True,exist_ok=True)
    with (folder/'call.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        try:
            response = J.measured_call(body,request_hash,folder,meter)
        except (OSError, ValueError, RuntimeError) as exc:
            # Meter/availability gates are experiment conditions, not judgments.
            if isinstance(exc,RuntimeError) and str(exc) in {'time window closed','spend or balance guard','confirmed charge exceeded conservative reservation'}:
                raise
            return {**identity, 'status':'unresolved_transport', 'error_class':type(exc).__name__}
        with meter.ledger() as book:
            charge=book['calls'].get(J.VERSION+':'+request_hash, {})
            if charge.get('status') != 'billed usage recorded':
                raise RuntimeError('stored reply has no matching settled shared charge')
        raw = (folder/'raw.json').read_bytes()
        row = {**identity, 'raw_sha256':J.digest(raw), 'fee_cny':charge['fee_cny']}
        try:
            choice = response['choices'][0]
            if response['model'] != J.MODEL or choice['finish_reason'] != 'stop':
                return {**row, 'status':'unresolved_response'}
            answer = J.verdict(choice['message']['content'])
        except (IndexError,KeyError,TypeError,ValueError):
            return {**row,'status':'unresolved_format'}
        return {**row, 'status':'scored', 'verdict':answer}


def run(packet, request_root, receipts, meter, workers):
    if workers not in range(1,5):
        raise ValueError('workers must be between 1 and 4')
    items = json.loads(packet.read_bytes())
    rubric = (J.HERE/'rubric.txt').read_text()
    identities = [J.digest(J.encode(J.request(x,rubric))) for x in items]
    if len(identities) != len(set(identities)):
        raise ValueError('duplicate complete input within blind packet')
    request_root.mkdir(exist_ok=True,parents=True)
    receipts.mkdir(exist_ok=True,parents=True)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        rows=list(pool.map(lambda it:score_one(it,rubric,request_root,meter),items))
    assert [x['request_sha256'] for x in rows]==identities
    doc={'rubric_sha256':J.digest(rubric.encode()),'core_sha256':J.digest(Path(J.__file__).read_bytes()),
         'batch_sha256':J.digest(Path(__file__).read_bytes()),'model':J.MODEL,
         'packet_sha256':J.digest(packet.read_bytes()),'n':len(rows),'rows':rows}
    data=J.encode(doc)
    out=receipts/(packet.stem+'.joint.receipt.json')
    if out.exists():
        if out.read_bytes()!=data:
            raise ValueError('previous receipt differs')
    else:
        J.write_new(out,data)
    print(json.dumps({'receipt':str(out),'sha256':J.digest(data),'n':len(rows),
                      'unresolved':sum(x['status']!='scored' for x in rows)}),flush=True)
    return doc


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('packet',type=Path)
    parser.add_argument('--requests',type=Path,required=True)
    parser.add_argument('--receipts',type=Path,required=True)
    parser.add_argument('--meter',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=4)
    args=parser.parse_args()
    run(args.packet, args.requests,args.receipts,load_meter(args.meter),args.workers)
