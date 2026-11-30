"""Minimal read-only examples of the current selection helpers. Repository-root execution, CPU only."""
import ast
import math
from pathlib import Path
import runpy

root = Path("Truth_Decoupling/Iteration_01")
tree = ast.parse((root/"code/diag/depth_scan.py").read_text())
namespace = {}
for name in ("counts", "common_qs"):
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name==name)
    exec(compile(ast.Module(body=[node],type_ignores=[]),str(root/"code/diag/depth_scan.py"),"exec"), namespace)
actual = namespace["counts"](["R","W"],[False,True])
assert actual == (1,1,1,0)
correct = sum((s=="R")-(s=="W") for s,a in zip(["R","W"],[False,True]) if a)
assert correct == -1
print("Scored-but-unsubmitted R: helper net",actual[-1],"submission-only net",correct)
states = {("q1","baseline_x"):"R",("q2","baseline_x"):"W",("q1","A"):"R",("q2","A"):"W",("q1","B"):"R"}
before=namespace["common_qs"](states,["A"],["q1","q2"])
after=namespace["common_qs"](states,["A","B"],["q1","q2"])
assert before==["q1","q2"] and after==["q1"]
print("Partial candidate changes compared roster:",before,"->",after)
alias=runpy.run_path(str(root/"code/scripts/newsets/alias_match.py"))
v=alias["verdict"]("It is not Paris.",["Paris"],True)
assert v=="R"
print("Substring alias grader accepts explicit negation:",v)
p,q=.51,.49
kl=p*math.log(p/q)+(1-p)*math.log((1-p)/(1-q))
assert kl<.001
print("Two-action KL =",round(kl,7),"despite reversed greedy answer. This is a constructed distribution, not a measured model.")
