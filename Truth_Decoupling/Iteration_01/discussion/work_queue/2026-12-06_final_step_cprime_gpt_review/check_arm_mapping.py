"""CPU synthetic shellvars/arm mapping; does not claim Bash-4 launcher execution."""
import contextlib, io, json, os, pathlib, sys
from unittest.mock import patch
S=(pathlib.Path(__file__).resolve().parents[3] / 'code' / 'select');sys.path.insert(0,str(S))
import test_sel_final_adopt as T
F=T.F;b=T.Base();b.setUp()
try:
    cfg=T.SA.load_config(b.f.root);cfg['models'][T.M]['n_layers']=32
    fc=F.load_final_config(b.f.root);out=[]
    for fake,expected in [('15:2 15:1.5 0.25','x:E15.w.p2+C15.w.m1.5'),('16:2 14:1.5 0.25','x:C14.w.m1.5+E16.w.p2'),('14:2 16:1.5','x:E14.w.p2+C16.w.m1.5')]:
      with patch.dict(os.environ,{'SEL_REPLAY':'1','SEL_FINAL_FAKE':fake}):
        for which in ['tqtest','fq600']:
          sink=io.StringIO()
          with contextlib.redirect_stdout(sink):F.cmd_shellvars(b.f.root,cfg,fc,T.M,which)
          v=dict(x.split('=',1) for x in sink.getvalue().splitlines());assert v['ARM_P']==expected
          assert (v['CPRIME_SAME']=='0')==('ARM_Cp' in v)
          if v['CPRIME_SAME']=='0':assert v['ARM_Cp'].endswith('.w.m0.25')
          assert '/final_replay/' in v['OUT_E'] and '/final_replay/' in v['OUT_P']
          out.append({'fake':fake,'set':which,**{k:v[k] for k in ['SAME_LAYER','CPRIME_SAME','ARM_E','ARM_C','ARM_P','OUT_P']},'ARM_Cp':v.get('ARM_Cp')})
    print(json.dumps(out,indent=2))
finally:b.tearDown()
