"""Synthetic CPU tensor check of the actual ShiftHook class; no model weights or generation."""
import ast, contextlib, hashlib, json, types
from pathlib import Path
import torch
p=Path(__file__).resolve().parents[3] / 'code/core/qa_factorial_das.py'
node=next(n for n in ast.parse(p.read_text()).body if isinstance(n,ast.ClassDef) and n.name=='ShiftHook')
ns={'torch':torch,'pd':types.SimpleNamespace(unit=lambda x: torch.as_tensor(x).float()/torch.as_tensor(x).float().norm())}
exec(compile(ast.Module(body=[node],type_ignores=[]),str(p),'exec'),ns)
Hook=ns['ShiftHook']
class Layer(torch.nn.Module):
    def __init__(self,tu):super().__init__();self.tu=tu
    def forward(self,h):return (h,'same auxiliary') if self.tu else h
checks=[]
for dtype in (torch.float32,torch.bfloat16):
 for width in (1,4):
  for tu in (False,True):
   for ae,ac in ((2.,-1.5),(0.,-1.5),(2.,0.)):
    layer=Layer(tu)
    hidden=(torch.arange(2*width*4).reshape(2,width,4).float()/7+1).to(dtype)
    mask=torch.ones(2,width,dtype=torch.bool)
    if width>1:mask[0,:2]=False;mask[1,:1]=False
    ve=torch.tensor([1.,2.,0.,1.]);vc=torch.tensor([-1.,0.,2.,1.])
    e=Hook(ve,amounts=[ae,ae],mask=mask,decode_all=False)
    c=Hook(vc,amounts=[ac,ac],mask=mask,decode_all=False)
    he=layer.register_forward_hook(e);hc=layer.register_forward_hook(c)
    try:
     out=layer(hidden);h=out[0] if tu else out
     eh=torch.where(mask[...,None],(hidden.float()+ae*(ve/ve.norm())).to(dtype),hidden)
     want=torch.where(mask[...,None],(eh.float()+ac*(vc/vc.norm())).to(dtype),eh)
     assert torch.equal(h,want)
     assert torch.equal(h[~mask],hidden[~mask])
     if tu:assert out[1]=='same auxiliary'
     for _ in range(2):
      dec=hidden[:,:1,:].clone();got=layer(dec);got=got[0] if tu else got
      assert torch.equal(got,dec)
     assert e.calls==c.calls==3 and e.applied==c.applied==1
     assert e.stats().get('decode_steps',0)==c.stats().get('decode_steps',0)==0
    finally:hc.remove();he.remove()
    assert not layer._forward_hooks
    checks.append({'dtype':str(dtype),'prompt_width':width,'tuple_output':tu,'E':ae,'C':ac,'passed':True})
print(json.dumps({'source_sha256':hashlib.sha256(p.read_bytes()).hexdigest(),'synthetic_cases':len(checks),'passed':all(x['passed'] for x in checks),'coverage':['two stored additions E then C','bf16 rounding','masked prompt positions only','one-token prefill','two decode steps untouched','zero-part controls','tuple auxiliary retained','hooks removed']},indent=2))
