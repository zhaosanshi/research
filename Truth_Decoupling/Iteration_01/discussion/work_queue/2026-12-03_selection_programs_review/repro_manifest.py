"""Exercise real manifest construction with synthetic incompatible exports; no API or models."""
from pathlib import Path
import sys, tempfile, json
CODE = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(CODE/'select'))
import sel_judge_export as ex

with tempfile.TemporaryDirectory() as td:
    root=Path(td)
    # All five models use the same TriviaQA question order. Foreign export identity
    # must be rejected independently of the question count and cell name.
    gen=root/'foreign.json'
    condition='baseline_x'
    payload={'completed':True,'model':'qwen3.8-27b','task':'triviaqa',
             'identity_sha256':'foreign-parent','bank_sha256':'foreign-bank',
             'conditions':[condition],'condition_specs':[{'name':condition,'parts':[]}],
             'evaluations':[{'pair_id':'triviaqa:q%04d'%i} for i in range(1000)]}
    gen.write_text(json.dumps(payload))
    spec={'model':'llama3.1-8b','cell':'x','kind':'triv','inputs':[{'path':str(gen),'condition':condition}]}
    entry=ex.build_entry(spec,root/'records')
    assert entry['model']=='llama3.1-8b'
    assert entry['identity']['set_sha256']==ex.set_sha('llama3.1-8b','triv',1000)
    print(json.dumps({'foreign_export_accepted':True,'export_model':payload['model'],
                      'recorded_model':entry['model'],'given_expected_set_identity':entry['identity']['set_sha256']}))

for cell,part in [('E_L9_s1.00',{'family':'E','layer':9,'beta':-1.0,'kind':'w','direction_file_sha256':'d'}),
                  ('C_L9_s1.00',{'family':'C','layer':9,'beta':1.0,'kind':'w','direction_file_sha256':'d'}),
                  ('E_L9_s1.00',{'family':'E','layer':9,'beta':1.0,'kind':'md','direction_file_sha256':'d'})]:
    assert ex.check_cell(cell,'arbitrary_condition',{'parts':[part]})=='d'
    print(json.dumps({'wrong_intervention_accepted':cell,'actual_part':part}))
