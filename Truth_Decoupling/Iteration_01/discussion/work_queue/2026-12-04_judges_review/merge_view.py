"""One-off (2026-12-04, main session): a records view for the ledger = the live records of MODEL with the rehearsed
two-judge score records in place of the live single-judge ones. Relative symlinks only, under
results/sel_1203/dev_main/two_reh/merged; nothing live is written.
usage (host): merge_view.py MODEL [REHEARSAL_DIR_NAME]   (default two_reh)"""
import os
import shutil
import sys

I = "/data/sanshizhao/Truth_Decoupling/Iteration_01"
model = sys.argv[1]
live = I + "/results/sel_1203/records/" + model
RD = sys.argv[2] if len(sys.argv) > 2 else "two_reh"
assert RD.replace("_", "").isalnum()
reh = I + "/results/sel_1203/dev_main/" + RD + "/records/" + model
root = I + "/results/sel_1203/dev_main/" + RD + "/merged"
dst = root + "/" + model
assert os.path.isdir(live) and os.path.isdir(reh)
if os.path.isdir(dst):
    shutil.rmtree(dst)
os.makedirs(dst)
n_live = n_reh = 0
live_scores = []
for cell in sorted(os.listdir(live)):
    src = os.path.join(live, cell)
    if not os.path.isdir(src):
        os.symlink(os.path.relpath(src, dst), os.path.join(dst, cell))
        n_live += 1
        continue
    d = os.path.join(dst, cell)
    os.makedirs(d)
    for f in sorted(os.listdir(src)):
        target = os.path.join(src, f)
        r = os.path.join(reh, cell, f)
        if f.endswith("_scores.json") and os.path.isfile(r):
            target = r
            n_reh += 1
        else:
            n_live += 1
            if f.endswith("_scores.json"):
                live_scores.append(cell + "/" + f)
        os.symlink(os.path.relpath(target, d), os.path.join(d, f))
print("merged view %s: %d links to live files, %d to rehearsed score records; score records still live: %d %s" % (
    os.path.relpath(dst, I), n_live, n_reh, len(live_scores), live_scores[:6]))
