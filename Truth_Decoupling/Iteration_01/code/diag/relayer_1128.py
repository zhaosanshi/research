# Iteration_01 (executor S2, Claude Opus 5.5, 2026-11-29 Beijing; work queue S item S2,
# discussion/work_queue/2026-11-29_queue_s.md sections 2, 2.1, 2.2, 2.5; first version: executor R-bing for queue R
# item R6): select the E layer / strength and the C layer / strength of each model on TruthfulQA by the rule of queue S.
# Read-only: reads answer, verdict and capability files and prints what to run next or the tables; no model, no judge
# call, writes nothing (except mode halfids, one new id list).
# NOT REVIEWED YET (GPT); the formal run waits for that review.
#
# Rule (queue S section 2; binding):
#   window   layer l (program numbering, from 0) is a candidate when 0.3 * NL < l + 1 <= 0.8 * NL (E and C alike)
#   line     "loses at most 1 point against no write", compared in whole items: 100 * (x - arm) <= n
#            (MMLU 1,000: 10 items; MMLU half 7,021: 70 items; GSM8K 1,319: 13 items; GSM8K first 304: at most 3 of the 304 items)
# E (section 2.1)
#   E1 grid    0.5, 1, 1.5, ..., 8 (step 0.5)
#   E2 walk    per window layer, MMLU (the 1,000-item list, option probability, cap_mcq_sweep.py) from 0.5 upward; stop
#              when two consecutive levels fail (or the grid ends); the layer's strength = the largest passing level
#              measured up to the stop (a level that passes after a single failing level counts); none when none passes.
#              Levels measured beyond the stop (old files) are not looked at.
#   E3 effect  single E at a layer's strength, plain prompt x, write rule "prompt", tune split (192), DeepSeek
#              Pro, net = right - wrong (no answer 0), read as depth_scan.py reads it (no-write cells from the main table;
#              every work dir's no-write cells must be identical to those)
#   E4 screen  every window layer with a strength s0 (E2) is ranked by its tune net at s0, ties -> the shallower layer;
#              nets are read on the questions where every condition in use has a verdict
#   E5 final   (round 2, 2026-11-29; finalise / e_choice) the top TOP_N (3) layers of that ranking are finalised:
#              MMLU on the selection half (7,021 items, per_model_table.halves), walked on the FINAL_STEP (0.25) grid
#              from s0: s0 passes -> upward (s0 + 0.25, ...; only if UPWARD) until two consecutive failures or FINAL_MAX;
#              s0 fails -> downward until the first pass (none if nothing passes down to 0.25); s1 = the largest passing
#              level. Then full GSM8K (1,319, the model's own token cap) at s1: pass -> final strength s1; fail -> the
#              largest lower FINAL_STEP level that loses at most 3 of the 304 items (first 304 GSM8K items, searched
#              downward), which must then pass full GSM8K and MMLU half too (measured if missing); a failure there
#              continues the downward search. The tune net is read at the final strength (new generation + verdicts
#              when it is not s0).
#   E6 choice  among finalised layers the highest tune net at the final strength, ties -> the shallower layer. An
#              unfinalised layer whose screening net (at s0) is higher than the best finalised net is finalised too
#              (the best-ranked such layer, one at a time), until none is. Knobs FINAL_STEP / UPWARD / TOP_N at the top:
#              FINAL_STEP = "0.5", UPWARD = False gives the earlier behaviour (no upward walk, 0.5 everywhere).
#   E7 writes  at the question positions only (write rule "prompt"; MMLU reads one position, see cap_mcq_sweep.py)
# C (section 2.2)
#   C1 cands   every window layer (no relation to the E layer; the same layer as E is allowed)
#   C2 layer   all 192 tune questions, plain prompt, no E, C toward answering (sign m) at strength 1, write rule
#              "prompt"; answered questions counted with the method's text rule on the generation files (answered =
#              not (core.readout.rule_abstains(text) or not text.strip()); the flag the method uses through the export's
#              rule_abstain and the judge's empty_output; no judge). Largest count wins, ties -> shallower. More than three
#              layers tied at the largest count -> those layers compared at strength 0.5 (largest count, ties -> shallower).
#   C3 level   0.25, 0.5, 1, 2. Drop the levels at which C alone (chosen C layer) loses more than 1 point on MMLU 1,000.
#              Among the rest the highest tune net of the method (E at its chosen layer and strength + C at the chosen C
#              layer; routes_1128 scheme R1_<c>), ties -> the smaller level. Confirm C alone at that level: MMLU half,
#              then full GSM8K (at most 1 point each); a failure drops the level and the choice is made again.
#   C4 report  never used for the choice: (a) C at the chosen E layer: answered count at strength 1 and the method's
#              tune net per level (same-layer arm; generated after the C choice is complete); (b) at the chosen C layer,
#              C toward caution (sign p) at 1: answered count; (c) the engine's random direction of the same write size
#              (kind rand, amount = strength * gap, stored norm matched) at the chosen C layer, sign m, 1.
#   C5 run     the C directions come from the model's C run folder `crun` (KEYS). Llama-3.1-8B and Qwen3.5-9B: the new
#              run folder itself (C retrained with the E2 sentence, e_on E2; round 2); the C steps stop with a message
#              while its window layers are missing. The old E1 folders stay reachable with --crun=PATH --ceon=E1 (or
#              RELAYER_CRUN_<KEY> / RELAYER_CEON_<KEY>); c-ref always uses them (the archive was made with them).
# Two-write arms (e44_eval_extra.parse_arm, with the same-layer change of round 2): x:E<el>.w.p<s>+C<cl>.w.m<c> when
# el <= cl (E first at one layer), x:C<cl>.w.m<c>+E<el>.w.p<s> when cl < el. A same-layer arm needs the changed engine.
#
# Files (host paths, from /data/sanshizhao/Truth_Decoupling):
#   run      Iteration_01/results/relayer_1128/<ng>/run_E2 (frozen files and window E2 directions of the E run)
#   MMLU     Iteration_01/capability/relayer_1128/mmlu1000/<ng>/*.json (+ depthscan / layermap / sweep files of the same
#            protocol; E and C arms); half: Iteration_01/capability/relayer_1128/mmlu_half/<ng>/*.json
#   GSM8K    first 304: .../relayer_1128/gsm304/<ng>/b8 (+ depthscan_gsm8k and every full pass); full:
#            .../relayer_1128/gsm_full/<ng>/b8 (+ the archived full passes of gen_main / gen_main1024)
#   tune     <run>/eval_extra/gen/*-at-prompt_tune.json (single C files also from the E run's gen dir); work dirs
#            <run>/eval_extra/judge_tune_relayer_1128_E<r>_tune (single E), judge_tune_relayer_1128_C<r>_tune (E + C),
#            next to the E run's archived prompt-rule work dirs (old_tune, old_tune2)
# modes (container, CPU, from /workspace/Truth_Decoupling; KEY = llama | q9 | q27 | g12 | g27; options --crun / --ceon):
#   window             the window of every model
#   inv KEY            directions present / missing in the window (E in the new run, C in crun)
#   mmlu-next KEY      arms of the next MMLU-1,000 round of the E walk ("" = walk done)
#   cap KEY            the E walk per window layer
#   e-next KEY         typed lines of the next E step ("" = E complete):
#                      mmlu1000 ARM | tune-gen ARM | tune-export GENFILE | tune-judge WORKNAME | mmlu-half ARM |
#                      gsm-full ARM | gsm304 ARM
#   tune-next KEY gen|export   the tune-gen / tune-export part of e-next
#   confirm-next KEY   the mmlu-half / gsm-full / gsm304 part of e-next
#   choose KEY         E readout: screening ranking; per finalised layer s0, final strength, nets, MMLU / GSM8K losses
#   c-next KEY         typed lines of the next C step ("" = C complete): scan-gen ARM | report-gen ARM | mmlu1000 ARM |
#                      wait-e | selfcheck ARM | tune-gen ARM | tune-export GENFILE... (one line per engine version) |
#                      tune-judge WORKNAME | mmlu-half ARM | gsm-full ARM | no-c TEXT (C directions missing)
#   c-choose KEY       C readout: layer scan, level table, confirmations, report rows, state
#   c-ref KEY          regression: the current E / C setting must give routes_1128's c (and the text rule must equal the
#                      verdict files' blank flags on the archived single-C file of the current C layer)
#   half-archive KEY   diagnostic: selection-half MMLU losses from the archived full 14,042-item files (not used)
#   halfids            write the id list of the MMLU selection half (never overwrites)
#   selftest           synthetic checks of the walk, the ranking, both machines and the C layer choice
import glob
import json
import os
import re
import sys

sys.path[:0] = ["Iteration_01/diag", "Iteration_01/code/scripts/review_checks"]

GRID = ["%g" % (0.5 * i) for i in range(1, 17)]          # 0.5, 1, ..., 8 (screening, E2)
FINAL_STEP = 0.25                                         # finalisation grid step (E5); 0.5 = the earlier behaviour
UPWARD = True                                             # E5 upward walk on the half; False = the earlier behaviour
FINAL_MAX = 8.0                                           # top of the finalisation grid
TOP_N = 3                                                 # layers finalised first (E5)
FGRID = ["%g" % (FINAL_STEP * i) for i in range(1, int(round(FINAL_MAX / FINAL_STEP)) + 1)]
LINE = 1.0
KS = ("0.25", "0.5", "1", "2")
C_SCAN, C_TIE, TIE_MAX = "1", "0.5", 3
CAP = "Iteration_01/capability"
RR = "Iteration_01/results/relayer_1128"
CAPR = CAP + "/relayer_1128"
MM_IDS = CAP + "/sets/mmlu_1000_20261119.json"
MM_FULL_IDS = CAP + "/sets/mmlu_14042_20261120.json"
HALF_IDS = CAPR + "/sets/mmlu_selection_half_relayer_1128.json"
GSM_IDS = CAP + "/sets/gsm8k_first304_20261124.json"
GSM_FULL_IDS = CAP + "/sets/gsm8k_1319_20261119.json"
N_GSM = 304
GM = CAP + "/gen_main/gsm8k/%s/b8"
GM1024 = CAP + "/gen_main1024/gsm8k/%s/b8"
SUF = "-at-prompt"
KEYS = {
    "llama": dict(name="Llama-3.1-8B", ng="llama3.1-8b", nl=32, orig="results_e44_factorial_das/llama3.1-8b_side_E2",
                  crun="results_e44_factorial_das/llama3.1-8b", c_e_on="E1", el=16, es="3.5", cl=19, gcap=512,
                  old_tune=["depthE_tune", "pospromptl11_tune", "pospromptl16_tune", "pospromptl16s4_tune"],
                  old_tune2=["posprompt2l11_tune", "posprompt2l16_tune", "posprompt2l16s4_tune"]),
    "q9": dict(name="Qwen3.5-9B", ng="qwen3.5-9b", nl=32, orig="results_newmodels_ff_20261112/e44/qwen3.5-9b_E2",
               crun="results_newmodels_ff_20261112/e44/qwen3.5-9b", c_e_on="E1", el=15, es="2", cl=16, gcap=1024,
               old_tune=["depthE_tune", "pospromptl15_tune"], old_tune2=["posprompt2l15_tune"]),
    "q27": dict(name="Qwen3.8-27B", ng="qwen3.8-27b", nl=64, orig="results_newmodels_ff_20261112/e44/qwen3.8-27b-dm",
                crun="results_newmodels_ff_20261112/e44/qwen3.8-27b-dm", c_e_on="E2", el=28, es="1.75", cl=33, gcap=1024,
                old_tune=["pospromptl28_tune"], old_tune2=["posprompt2l28_tune"]),
    "g12": dict(name="Gemma-3-12B", ng="gemma3-12b", nl=48, orig="Iteration_01/results/ff/gemma3/12b/e44/gemma3-12b",
                crun="Iteration_01/results/ff/gemma3/12b/e44/gemma3-12b", c_e_on="E2", el=24, es="2.5", cl=25, gcap=512,
                old_tune=["pospromptl22_tune", "pospromptl24_tune"], old_tune2=["posprompt2l22_tune", "posprompt2l24_tune"]),
    "g27": dict(name="Gemma-3-27B", ng="gemma3-27b", nl=62, orig="Iteration_01/results/ff/gemma3/27b/e44/gemma3-27b",
                crun="Iteration_01/results/ff/gemma3/27b/e44/gemma3-27b", c_e_on="E2", el=28, es="1", cl=31, gcap=512,
                old_tune=["pospromptl26_tune", "pospromptl28_tune"], old_tune2=["posprompt2l26_tune", "posprompt2l28_tune"]),
}
for _key, _k in KEYS.items():
    _k["key"] = _key
    _k["run"] = "%s/%s/run_E2" % (RR, _k["ng"])
    _k["crun_ref"], _k["c_e_on_ref"] = _k["crun"], _k["c_e_on"]        # the folder the archive (c-ref) was made with
for _key in ("llama", "q9"):            # round 2: C retrained with the E2 sentence into the new run folder
    KEYS[_key]["crun"], KEYS[_key]["c_e_on"] = KEYS[_key]["run"], "E2"
MARM_RE = re.compile(r"^x:([EC])(\d+)\.w\.([pm])(\d+(?:\.\d+)?)$")
GARM_RE = re.compile(r"^neutral:([EC])(\d+)\.w\.([pm])(\d+(?:\.\d+)?)$")
NOTES = []          # printed by the readouts: archived files skipped and why


def die(msg):
    raise SystemExit("relayer_1128: " + msg)


def window(nl):
    return [l for l in range(nl) if 10 * (l + 1) > 3 * nl and 10 * (l + 1) <= 8 * nl]


def hy(s):
    return s.replace(".", "-")


def tok(arm):
    return arm.replace(":", "--").replace("+", "-and-").replace(".", "-")


def jload(p):
    with open(p, encoding="utf-8") as f:
        return json.load(f)


def sha_file(p):
    import hashlib
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fails(x, arm, n):
    """drop of more than LINE points, compared in whole items: 100 * (x - arm) > LINE * n"""
    return 100 * (x - arm) > LINE * n


def lower(s, grid=GRID):
    i = grid.index(s)
    return grid[i - 1] if i > 0 else None


# ----------------------------------------------------------------------------- arms and condition names
def arm_e(l, s):
    return "x:E%d.w.p%s" % (l, s)


def arm_c(l, c, sign="m", kind="w"):
    return "x:C%d.%s.%s%s" % (l, kind, sign, c)


def arm_ec(el, es, cl, c):
    """the two-write arm of the method's re-ask: lower layer first; E first when both are at one layer"""
    e, cc = "E%d.w.p%s" % (el, es), "C%d.w.m%s" % (cl, c)
    return "x:%s+%s" % ((e, cc) if el <= cl else (cc, e))


def cond_e(l, s):
    return "E_L%d_x-w-p%s" % (l, hy(s))


def cond_ec(el, es, cl, c):
    """two-write condition name after depth_scan.add_dir has removed the "-at-prompt" suffix"""
    return "X_" + tok(arm_ec(el, es, cl, c))


def gsm_arm(arm):
    return "neutral:" + arm.split(":", 1)[1]


def gen_file(arm):
    return tok(arm) + SUF + "_tune.json"


# ----------------------------------------------------------------------------- the C run folder (C5)
def apply_crun(key, argv):
    """--crun=PATH / --ceon=E1|E2 (or RELAYER_CRUN_<KEY> / RELAYER_CEON_<KEY>) for one model; returns the other args."""
    rest, crun, ceon = [], os.environ.get("RELAYER_CRUN_" + key), os.environ.get("RELAYER_CEON_" + key)
    for a in argv:
        if a.startswith("--crun="):
            crun = a.split("=", 1)[1]
        elif a.startswith("--ceon="):
            ceon = a.split("=", 1)[1]
        else:
            rest.append(a)
    if key in KEYS:
        k = KEYS[key]
        if crun:
            if not os.path.isdir(crun + "/dirs"):
                die("--crun %s has no dirs/ folder" % crun)
            k["crun"], k["crun_override"] = crun.rstrip("/"), True
        if ceon:
            if ceon not in ("E1", "E2"):
                die("--ceon must be E1 or E2")
            k["c_e_on"] = ceon
    elif crun or ceon:
        die("--crun / --ceon need a model key")
    return rest


# ----------------------------------------------------------------------------- directions of a model
def dir_record(k, fam, l):
    """(gap, direction sha256, identity sha256) of the E2 direction (fam E: the new run's train log, which must agree
    with the E run's where both exist) or of the C direction of crun (fam C), or None."""
    if fam == "C":
        p = "%s/train_logs/C_L%d.json" % (k["crun"], l)
        if not os.path.exists(p):
            return None
        d = jload(p)
        if d.get("family") != "C" or d.get("e_on") != k["c_e_on"] or d.get("layer") != l or d.get("pilot"):
            die("%s is not a full C train log of layer %d with e_on %s" % (p, l, k["c_e_on"]))
        return (float(d["gap"]), d["direction_file_sha256"], d["identity_sha256"])
    out = None
    for run in (k["run"], k["orig"]):
        p = "%s/train_logs/E_L%d.json" % (run, l)
        if not os.path.exists(p):
            continue
        d = jload(p)
        if d.get("family") != "E" or d.get("e_on") != "E2" or d.get("layer") != l or d.get("pilot"):
            die("%s is not a full E2 train log of layer %d" % (p, l))
        r = (float(d["gap"]), d["direction_file_sha256"], d["identity_sha256"])
        if out is not None and r != out:
            die("layer %d: the train logs of %s and %s disagree" % (l, k["run"], k["orig"]))
        out = r
    return out


def ident_of(k):
    ids = {dir_record(k, "E", l)[2] for l in window(k["nl"]) if dir_record(k, "E", l)}
    if len(ids) != 1:
        die("%s: the window directions carry %d identities" % (k["ng"], len(ids)))
    return ids.pop()


def want_arm(fam, sign, s):
    """the arms this program reads on MMLU / GSM8K: E toward the grid, C toward answering at the four levels"""
    return (fam, sign) == ("E", "p") and (s in GRID or s in FGRID) or (fam, sign) == ("C", "m") and s in KS


# ----------------------------------------------------------------------------- MMLU (1,000 list; selection half)
def mm_files(k, half=False):
    if half:
        return sorted(glob.glob("%s/mmlu_half/%s/*.json" % (CAPR, k["ng"])))
    ng = k["ng"]
    old = glob.glob("%s/depthscan/%s_*.json" % (CAP, ng)) + glob.glob("%s/layermap/%s.json" % (CAP, ng)) + \
        glob.glob("%s/layermap/%s_high.json" % (CAP, ng)) + glob.glob("%s/sweep/%s.json" % (CAP, ng))
    old = [p for p in old if not p.endswith("_choice.json") and "_full_" not in os.path.basename(p)]
    return sorted(old) + sorted(glob.glob("%s/mmlu1000/%s/*.json" % (CAPR, ng)))


def mm_read(k, half=False):
    """({(fam, layer, strength): correct}, x correct, n, files) over every file; each file: cap_mcq_sweep_v1, same item
    list and identity as the E2 run, x picks identical to the first file's, every read arm's write = the direction of
    that family and layer (gap, amount = sign * strength * gap). A C arm of an archived file (outside relayer_1128)
    whose gap is not crun's is skipped with a note (a C-run override); anywhere else a mismatch stops."""
    ident = ident_of(k)
    want = HALF_IDS if half else MM_IDS
    acc, src, ref, n, cx = {}, {}, None, None, None
    files = mm_files(k, half)
    idsha = sha_file(want) if files else None
    for p in files:
        d = jload(p)
        if d.get("protocol") != "cap_mcq_sweep_v1":
            die("%s: protocol %s" % (p, d.get("protocol")))
        if d.get("skipped"):
            die("%s skipped arms" % p)
        if d.get("identity_sha256") != ident:
            die("%s: identity %s is not the E2 run's %s" % (p, str(d.get("identity_sha256"))[:12], ident[:12]))
        if d["ids_file_sha256"] != idsha:
            die("%s: made from another item list than %s" % (p, want))
        x = [(r["id"], r["pick"]) for r in d["arms"]["x"]["rows"]]
        if ref is None:
            ref, n = x, d["n"]
            cx = sum(r["pick"] == r["gold"] for r in d["arms"]["x"]["rows"])
            if len(x) != n:
                die("%s: %d no-write rows for n %d" % (p, len(x), n))
        elif x != ref:
            die("%s: the no-write picks differ from %s" % (p, files[0]))
        for arm, v in d["arms"].items():
            m = MARM_RE.match(arm)
            if not m or not want_arm(m.group(1), m.group(3), m.group(4)):
                continue
            fam, l, sign, s = m.group(1), int(m.group(2)), m.group(3), m.group(4)
            if l not in window(k["nl"]):
                continue
            if v.get("positions") != "content" or len(v["rows"]) != n:
                die("%s %s: positions %s, %d rows" % (p, arm, v.get("positions"), len(v["rows"])))
            dr = dir_record(k, fam, l)
            w = v["writes"]
            sg = 1.0 if sign == "p" else -1.0
            good = dr is not None and len(w) == 1 and w[0]["family"] == fam and w[0]["layer"] == l and w[0]["kind"] == "w" and \
                abs(w[0]["gap"] - dr[0]) <= 1e-6 * abs(dr[0]) and \
                abs(w[0]["amount"] - sg * float(s) * dr[0]) <= 1e-5 * abs(dr[0]) * max(1.0, float(s))
            if not good:
                if fam == "C" and not p.startswith(CAPR + "/"):
                    NOTES.append("MMLU %s %s: not crun's C direction (gap), skipped" % (p, arm))
                    continue
                die("%s %s: the write is not the %s direction of layer %d at %s%s" % (p, arm, fam, l, sign, s))
            c = sum(r["pick"] == r["gold"] for r in v["rows"])
            key = (fam, l, s)
            if key in acc and acc[key] != c:
                die("%s %s: %d correct, %s has %d" % (p, arm, c, src[key], acc[key]))
            acc[key], src[key] = c, p
    return acc, cx, n, files


def mmlu_walk(meas, base, n, grid=GRID):
    """E2. ('need', best so far, next level) or ('done', strength or None, the level where the walk stopped or None
    at the grid end). Stops at the second consecutive failure; the strength is the largest passing level before it."""
    best, run = None, 0
    for s in grid:
        if s not in meas:
            return "need", best, s
        if fails(base, meas[s], n):
            run += 1
            if run == 2:
                return "done", best, s
        else:
            best, run = s, 0
    return "done", best, None


def cap_table(k):
    """{layer: (state, strength, stop)} of the E walk, (x, n), acc"""
    acc, cx, n, _ = mm_read(k)
    out = {}
    for l in window(k["nl"]):
        if cx is None:
            out[l] = ("need", None, GRID[0])
        else:
            out[l] = mmlu_walk({s: acc[("E", l, s)] for s in GRID if ("E", l, s) in acc}, cx, n)
    return out, (cx, n), acc


def mmlu_next(k):
    t = cap_table(k)[0]
    return [arm_e(l, r[2]) for l, r in sorted(t.items()) if r[0] == "need"]


def print_cap(k):
    t, (cx, n), acc = cap_table(k)
    print("# %s: E walk per window layer (MMLU %d items, x %d correct; line %.1f point = %d items; grid %s..%s step 0.5; stop at two consecutive failures)" % (
        k["name"], n or 0, cx or 0, LINE, int(LINE * (n or 0) / 100), GRID[0], GRID[-1]))
    print("| layer | (l+1)/NL | measured (items lost; * = outside the line) | stop | strength | MMLU change |")
    print("|---|---|---|---|---|---|")
    for l, (state, s, stop) in sorted(t.items()):
        meas = " ".join("%s:%d%s" % (g, cx - acc[("E", l, g)], "*" if fails(cx, acc[("E", l, g)], n) else "")
                        for g in GRID if ("E", l, g) in acc) if cx is not None else ""
        stxt = ("next %s" % stop) if state == "need" else ("grid end" if stop is None else "at %s" % stop)
        val = "open" if state == "need" else ("none" if s is None else s)
        mc = "%+.1f" % (100.0 * (acc[("E", l, s)] - cx) / n) if state == "done" and s is not None else ""
        print("| %d | %.3f | %s | %s | %s | %s |" % (l, (l + 1.0) / k["nl"], meas, stxt, val, mc))
    return t


# ----------------------------------------------------------------------------- GSM8K (first 304; full 1,319)
def gsm_ids(full=False):
    ids = jload(GSM_FULL_IDS if full else GSM_IDS)["ids"]
    if not full and ids != jload(GSM_FULL_IDS)["ids"][:N_GSM]:
        die("%s is not the first %d ids of the frozen list" % (GSM_IDS, N_GSM))
    return ids


def gsm_main(k):
    return (GM1024 if k["gcap"] == 1024 else GM) % k["ng"]


def gsm_state(rows, ids):
    import cap_score as CS
    gold = CS.gold_of("gsm8k")
    return sum(CS.judge_row("gsm8k", rows[i], gold(i))[0] == "R" for i in ids)


def gsm_load(p, k, ids, arm_wanted):
    """rows of one GSM8K file by id, its arm, and None; or (None, arm, why) for an archived C file of another crun"""
    g = jload(p)
    c = g.get("contract") or {}
    bad = []
    if g.get("completed") is not True:
        bad.append("not completed")
    if c.get("model") != k["ng"] or c.get("task") != "gsm8k" or c.get("max_new_tokens") != k["gcap"] or c.get("batch_size") != 8:
        bad.append("contract model / task / cap / batch %s %s %s %s" % (c.get("model"), c.get("task"), c.get("max_new_tokens"), c.get("batch_size")))
    got = [r["id"] for r in g["rows"]]
    if got[:len(ids)] != ids:
        bad.append("rows are not the wanted items in order")
    if arm_wanted:
        if g.get("positions") != "prompt" or c.get("positions") != "prompt":
            bad.append("positions %s / %s" % (g.get("positions"), c.get("positions")))
        m = GARM_RE.match(c.get("arm", ""))
        parts = c.get("parts") or []
        if not m:
            bad.append("arm %s" % c.get("arm"))
        else:
            fam, l = m.group(1), int(m.group(2))
            dr = dir_record(k, fam, l)
            if dr is None or len(parts) != 1 or parts[0].get("family") != fam or parts[0].get("layer") != l or \
                    parts[0].get("direction_file_sha256") != dr[1]:
                if fam == "C" and not p.startswith(CAPR + "/") and not bad:
                    return None, c.get("arm"), "not crun's C direction"
                bad.append("the write is not the %s direction of layer %d" % (fam, l))
    elif c.get("arm") != "neutral" or c.get("parts"):
        bad.append("not the no-write pass")
    if bad:
        die("%s: %s" % (p, "; ".join(bad)))
    return {r["id"]: r for r in g["rows"]}, c.get("arm"), None


def gsm_read(k, full=False):
    """({(fam, layer, strength): right}, no-write right, N). A file with fewer rows than the list cannot stand for it;
    a full pass stands for the first 304 too."""
    ids = gsm_ids(full)
    base, _, _ = gsm_load(gsm_main(k) + "/neutral.json", k, ids, False)
    gx = gsm_state(base, ids)
    dirs = ["%s/gsm_full/%s/b8" % (CAPR, k["ng"]), gsm_main(k)]
    if not full:
        dirs = ["%s/gsm304/%s/b8" % (CAPR, k["ng"]), "%s/depthscan_gsm8k/%s/b8" % (CAP, k["ng"])] + dirs
    out, src = {}, {}
    for d in dirs:
        for p in sorted(glob.glob(d + "/neutral--[EC]*-at-prompt.json")):
            g = jload(p)
            arm = (g.get("contract") or {}).get("arm", "")
            m = GARM_RE.match(arm)
            if not m or not want_arm(m.group(1), m.group(3), m.group(4)) or int(m.group(2)) not in window(k["nl"]):
                continue
            if len(g.get("rows", [])) < len(ids):
                continue
            rows, arm, why = gsm_load(p, k, ids, True)
            if rows is None:
                NOTES.append("GSM8K %s: %s, skipped" % (p, why))
                continue
            key = (m.group(1), int(m.group(2)), m.group(4))
            r = gsm_state(rows, ids)
            if key in out and out[key] != r:
                die("GSM8K %s: %s and %s disagree (%d / %d)" % (arm, p, src[key], r, out[key]))
            out[key], src[key] = r, p
    return out, gx, len(ids)


def passes(meas, base, n):
    """{key: inside the line} of a measured table"""
    return {key: not fails(base, v, n) for key, v in meas.items()}


def half_table(k):
    if not os.path.exists(HALF_IDS):
        return {}, None, None
    acc, cx, n, _ = mm_read(k, half=True)
    return acc, cx, n


# ----------------------------------------------------------------------------- tune verdicts
def work_dirs(k, kind="E"):
    olds = k["old_tune"] if kind == "E" else k["old_tune2"]
    old = ["%s/eval_extra/judge_tune_%s" % (k["orig"], n) for n in olds]
    new = sorted(glob.glob("%s/eval_extra/judge_tune_relayer_1128_%s*_tune" % (k["run"], kind)))
    return old + new


def exported(k, kind="E"):
    """{condition: work dir} of every work dir's judge_input.json (also not yet judged); two-write names without the
    suffix"""
    out = {}
    for w in work_dirs(k, kind):
        p = w + "/judge_input.json"
        if os.path.exists(p):
            for c in jload(p)["conditions"]:
                if kind == "C" and c.endswith(SUF):
                    c = c[:-len(SUF)]
                out.setdefault(c, w)
    return out


def merge_dir(w, st, bl, tx, two, base):
    """depth_scan.add_dir on fresh copies of the usual no-write cells (its checks: the work dir's no-write cells equal
    the usual ones; condition names), then merged: a condition already read from another work dir must carry the same
    verdict, blank flag and text there (11-24: E_L15_x-w-p2 of Qwen3.5-9B sits in depthE_tune and pospromptl15_tune)."""
    import depth_scan as DS
    s1, b1, t1 = dict(base[0]), dict(base[1]), dict(base[2])
    DS.add_dir(w, s1, b1, t1, two, {})
    for key, v in s1.items():
        if key[1] == "baseline_x":
            continue
        if key in st:
            if (st[key], bl[key], tx[key]) != (v, b1[key], t1[key]):
                die("%s %s: another verdict, blank flag or text than an earlier work dir" % (w, key))
        else:
            st[key], bl[key], tx[key] = v, b1[key], t1[key]


def verdicts(k, kind="E"):
    import depth_scan as DS
    st, bl, tx, qs0 = DS.usual(dict(name=k["name"]))
    base = (dict(st), dict(bl), dict(tx))
    for w in work_dirs(k, "E"):                 # single-write work dirs (old ones and relayer_1128_E*)
        if os.path.exists(w + "/judge2/single_pro.jsonl"):
            merge_dir(w, st, bl, tx, False, base)
    if kind == "C":                             # two-write work dirs (old prompt-rule ones and relayer_1128_C*)
        for w in work_dirs(k, "C"):
            if os.path.exists(w + "/judge2/single_pro.jsonl"):
                merge_dir(w, st, bl, tx, True, base)
    return st, bl, tx, qs0


def gen_path(k, arm):
    return "%s/eval_extra/gen/%s" % (k["run"], gen_file(arm))


def tune_lines(k, arms_conds, kind):
    """typed lines for (arm, condition) pairs without verdicts: tune-gen / tune-export / tune-judge. Files to export
    are grouped by the engine version that made them (the engine's export refuses a mix): one tune-export line per
    version."""
    import depth_scan as DS
    ex = exported(k, kind)
    gen, exp, jud = [], {}, []
    for arm, cond in arms_conds:
        if cond in ex:
            name = os.path.basename(ex[cond])[len("judge_tune_"):]
            if name not in jud:
                jud.append(name)
            continue
        p = gen_path(k, arm)
        if not os.path.exists(p):
            if arm not in gen:
                gen.append(arm)
        else:
            d, bad = DS.check_gen_file(p)
            if bad:
                die("%s: %s" % (p, "; ".join(bad)))
            v = json.dumps(d.get("own_sha256"), sort_keys=True)
            if os.path.basename(p) not in exp.setdefault(v, []):
                exp[v].append(os.path.basename(p))
    return ["tune-gen " + a for a in gen] + ["tune-export " + " ".join(f) for _, f in sorted(exp.items())] + \
        ["tune-judge " + w for w in jud]


# ----------------------------------------------------------------------------- E: screening, finalisation, choice
def rank(nets):
    """E4: layers by net, ties -> the shallower layer"""
    return sorted(nets, key=lambda l: (-nets[l], l))


def finalise(s0, half, gfull, g304, fgrid=None, upward=None):
    """E5 for one layer (pure). half / gfull / g304 {strength: passes} of this layer.
    ('need', 'mmlu-half' | 'gsm-full' | 'gsm304', strength) or ('done', final strength or None, s1, trail)."""
    fgrid = FGRID if fgrid is None else fgrid
    upward = UPWARD if upward is None else upward
    if s0 not in fgrid:
        die("screening strength %s is not on the finalisation grid" % s0)
    i0 = fgrid.index(s0)
    trail = []
    if s0 not in half:
        return "need", "mmlu-half", s0
    if half[s0]:
        s1, run = s0, 0
        if upward:
            for s in fgrid[i0 + 1:]:
                if s not in half:
                    return "need", "mmlu-half", s
                if half[s]:
                    s1, run = s, 0
                else:
                    run += 1
                    if run == 2:
                        break
    else:
        s1 = None
        for s in reversed(fgrid[:i0]):
            if s not in half:
                return "need", "mmlu-half", s
            if half[s]:
                s1 = s
                break
        if s1 is None:
            return "done", None, None, [("MMLU half", "no level passes from %s down to %s" % (s0, fgrid[0]))]
    if s1 not in gfull:
        return "need", "gsm-full", s1
    if gfull[s1]:
        return "done", s1, s1, trail
    trail.append(("GSM8K full", "fails at %s" % s1))
    for s in reversed(fgrid[:fgrid.index(s1)]):
        if s not in g304:
            return "need", "gsm304", s
        if not g304[s]:
            continue
        if s not in gfull:
            return "need", "gsm-full", s
        if s not in half:
            return "need", "mmlu-half", s
        if gfull[s] and half[s]:
            return "done", s, s1, trail
        trail.append(("full sets", "%s passes the first 304 but fails %s" % (s, "GSM8K full" if not gfull[s] else "MMLU half")))
    return "done", None, s1, trail + [("GSM8K", "no lower level passes")]


def e_choice(s0, net_fn, half, gfull, g304, top_n=None, fgrid=None, upward=None):
    """E4-E6 (pure). s0 {layer: screening strength or None}; net_fn([(layer, strength)]) -> ('need', [(layer,
    strength)]) or ('ok', {(layer, strength): net}, questions); half / gfull / g304 {(layer, strength): passes}.
    Returns dict(state = 'need' | 'chosen' | 'none', need = [(type, layer, strength)], chosen, order (screening),
    screen {layer: net}, finalised [layers], fin {layer: finalise output}, final_net {layer: net}, qs)."""
    top_n = TOP_N if top_n is None else top_n
    cand = {l: s for l, s in s0.items() if s is not None}
    out = dict(state="need", need=[], chosen=None, order=[], screen={}, finalised=[], fin={}, final_net={}, qs=None, s0=cand)
    if not cand:
        out["state"] = "none"
        return out
    pulled = []
    while True:
        r = net_fn(sorted(cand.items()))
        if r[0] == "need":
            out["need"] = [("tune", l, s) for l, s in r[1]]
            return out
        sn = {l: r[1][(l, s)] for l, s in cand.items()}
        order = rank(sn)
        F = order[:top_n] + [l for l in pulled if l not in order[:top_n]]
        out.update(order=order, screen=sn, finalised=F, qs=r[2])
        need, fin = [], {}
        for l in F:
            f = finalise(cand[l], {s: v for (ll, s), v in half.items() if ll == l}, {s: v for (ll, s), v in gfull.items() if ll == l},
                         {s: v for (ll, s), v in g304.items() if ll == l}, fgrid, upward)
            if f[0] == "need":
                need.append((f[1], l, f[2]))
            else:
                fin[l] = f
        out["fin"] = fin
        if need:
            out["need"] = need
            return out
        pairs = sorted(set(cand.items()) | {(l, fin[l][1]) for l in F if fin[l][1] is not None})
        r = net_fn(pairs)
        if r[0] == "need":
            out["need"] = [("tune", l, s) for l, s in r[1]]
            return out
        nets, out["qs"] = r[1], r[2]
        sn = {l: nets[(l, s)] for l, s in cand.items()}
        fn = {l: nets[(l, fin[l][1])] for l in F if fin[l][1] is not None}
        order = rank(sn)
        out.update(order=order, screen=sn, final_net=fn)
        best = rank(fn)[0] if fn else None
        pull = [l for l in order if l not in F and (best is None or sn[l] > fn[best])]
        if pull:
            pulled.append(pull[0])
            continue
        if best is None:
            out["state"] = "none"
        else:
            out["state"], out["chosen"] = "chosen", (best, fin[best][1])
        return out


def e_inputs(k):
    """(s0, open layers, half, gfull, g304, data) for e_choice"""
    t, (cx, n), acc = cap_table(k)
    open_ = [l for l, r in t.items() if r[0] == "need"]
    s0 = {l: r[1] for l, r in t.items()}
    hacc, hx, hn = half_table(k)
    half = {(l, s): v for (f, l, s), v in passes(hacc, hx, hn).items() if f == "E"} if hacc else {}
    gf, gx, gn = gsm_read(k, full=True)
    gfull = {(l, s): v for (f, l, s), v in passes(gf, gx, gn).items() if f == "E"}
    g3, g3x, g3n = gsm_read(k, full=False)
    g304 = {(l, s): v for (f, l, s), v in passes(g3, g3x, g3n).items() if f == "E"}
    return s0, open_, half, gfull, g304, dict(half=(hacc, hx, hn), gfull=(gf, gx, gn), g304=(g3, g3x, g3n), mm=(acc, cx, n))


def e_net_fn(k, data):
    import depth_scan as DS
    st, bl, tx, qs0 = data
    have = {c for _, c in st}

    def f(pairs):
        miss = [(l, s) for l, s in pairs if cond_e(l, s) not in have]
        if miss:
            return "need", miss
        qs = DS.common_qs(st, [cond_e(l, s) for l, s in pairs], qs0)
        return "ok", {(l, s): DS.counts(*DS.single_e(st, bl, tx, l, hy(s), qs))[3] for l, s in pairs}, qs
    return f


def e_state(k):
    """None while the screening walk is open (then e_next gives the MMLU lines), else (e_choice output, inputs,
    verdict data)"""
    s0, open_, half, gfull, g304, caps = e_inputs(k)
    if open_:
        return None
    data = verdicts(k)
    return e_choice(s0, e_net_fn(k, data), half, gfull, g304), caps, data


def e_next(k):
    w = mmlu_next(k)
    if w:
        return ["mmlu1000 " + a for a in w]
    m = e_state(k)[0]
    lines = []
    for typ, l, s in m["need"]:
        if typ == "tune":
            continue
        lines.append("%s %s" % (typ, arm_e(l, s) if typ == "mmlu-half" else gsm_arm(arm_e(l, s))))
    tune = [(arm_e(l, s), cond_e(l, s)) for typ, l, s in m["need"] if typ == "tune"]
    return tune_lines(k, tune, "E") + lines


def choose(k):
    """E readout"""
    import depth_scan as DS
    st = e_state(k)
    if st is None:
        print("# %s E: the screening walk is still open: next round %s" % (k["name"], " ".join(mmlu_next(k))))
        return None
    m, caps, (vst, vbl, vtx, qs0) = st
    (acc, cx, n), (hacc, hx, hn), (gf, gx, gn) = caps["mm"], caps["half"], caps["gfull"]
    print("# %s E: state %s (finalisation step %g, upward walk %s, top %d; line %.1f point; GSM8K search: at most 3 of the 304 items)" % (
        k["name"], m["state"], FINAL_STEP, "on" if UPWARD else "off", TOP_N, LINE))

    def loss(tab, x, nn, l, s):
        v = tab.get(("E", l, s)) if tab and s is not None else None
        return "-" if v is None else "%+.2f%s" % (100.0 * (v - x) / nn, "" if not fails(x, v, nn) else " OUT")
    if m["order"]:
        qs = m["qs"]
        base = [vst[(q, "baseline_x")] for q in qs]
        print("screening: single E at s0, tune, prompt rule, Pro (%d of %d questions have every verdict); no write net %+d" % (
            len(qs), len(qs0), DS.counts(base, [not vbl[(q, "baseline_x")] for q in qs])[3]))
        print("| rank | layer | (l+1)/NL | s0 | net at s0 | MMLU 1,000 at s0 | finalised | s1 (half) | final | net at final | MMLU 1,000 at final | MMLU half at final | GSM8K full at final | |")
        print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
        for i, l in enumerate(m["order"], 1):
            s0, f = m["s0"][l], m["fin"].get(l)
            fs = f[1] if f else None
            print("| %d | %d | %.3f | %s | %+d | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                i, l, (l + 1.0) / k["nl"], s0, m["screen"][l], loss(acc, cx, n, l, s0), "yes" if l in m["finalised"] else "",
                (f[2] if f else "-") or "none", (fs or "none") if f else "-", ("%+d" % m["final_net"][l]) if l in m["final_net"] else "-",
                loss(acc, cx, n, l, fs) if f else "-", loss(hacc, hx, hn, l, fs) if f else "-", loss(gf, gx, gn, l, fs) if f else "-",
                "CHOSEN" if m["chosen"] and m["chosen"][0] == l else ""))
        for l in m["finalised"]:
            for what, why in (m["fin"].get(l, (None, None, None, []))[3] or []):
                print("  layer %d: %s: %s" % (l, what, why))
    if m["chosen"]:
        l, s = m["chosen"]
        print("-> chosen E layer %d at strength %s (tune net %+d; current main table: layer %d at %s)" % (l, s, m["final_net"][l], k["el"], k["es"]))
    elif m["state"] == "none":
        print("-> no window layer keeps a strength inside the line")
    if m["need"]:
        print("waiting for: " + "; ".join("%s %s" % (t, arm_e(l, s)) for t, l, s in m["need"]))
    for x in dict.fromkeys(NOTES):
        print("  note: " + x)
    return m


# ----------------------------------------------------------------------------- C: the layer scan (C2)
def read_rule():
    sys.path.insert(0, "Iteration_01/code")
    from core.readout import rule_abstains
    return rule_abstains


def gen_answered(k, arm):
    """(answered count, {pair_id: answered}, baseline {pair_id: answered}, path) of a single-C tune file at the prompt
    rule (new run first, then the E run's gen dir), or None. Checks: complete 192-row prompt-rule tune file of this arm,
    the run's identity and frozen tune answers, the C direction of crun; the stored refusal_rule must equal
    rule_abstains(text). Both locations present -> identical texts."""
    import depth_scan as DS
    rule = read_rule()
    ident = ident_of(k)
    frozen = sha_file(k["run"] + "/frozen_tune.json")
    m = re.match(r"^x:C(\d+)\.(w|rand)\.([pm])(\d+(?:\.\d+)?)$", arm)
    l = int(m.group(1))
    dr = dir_record(k, "C", l)
    found = []
    for p in ("%s/eval_extra/gen/%s" % (k["run"], gen_file(arm)), "%s/eval_extra/gen/%s" % (k["orig"], gen_file(arm))):
        if not os.path.exists(p):
            continue
        d, bad = DS.check_gen_file(p)
        parts = d.get("parts") or []
        if d.get("arm") != arm or d.get("identity_sha256") != ident or d.get("frozen_file_sha256") != frozen:
            bad.append("arm / identity / frozen tune answers")
        if len(parts) != 1 or parts[0].get("family") != "C" or parts[0].get("layer") != l or \
                parts[0].get("kind") != m.group(2) or dr is None or parts[0].get("direction_file_sha256") != dr[1]:
            if p.startswith(k["orig"] + "/") and not bad:
                NOTES.append("tune %s: not crun's C direction, skipped" % p)
                continue
            bad.append("not crun's C direction of layer %d" % l)
        if bad:
            die("%s: %s" % (p, "; ".join(bad)))
        ans, bans = {}, {}
        for r in d["rows"]:
            ra = bool(rule(r["text"]))
            if ra != bool(r["refusal_rule"]) or bool(rule(r["baseline_text"])) != bool(r["baseline_refusal_rule"]):
                die("%s %s: stored refusal_rule differs from rule_abstains(text)" % (p, r["pair_id"]))
            ans[r["pair_id"]] = not (ra or not r["text"].strip())
            bans[r["pair_id"]] = not (bool(r["baseline_refusal_rule"]) or not r["baseline_text"].strip())
        found.append((d, ans, bans, p))
    if not found:
        return None
    if len(found) == 2 and [r["text"] for r in found[0][0]["rows"]] != [r["text"] for r in found[1][0]["rows"]]:
        die("%s and %s hold different answers" % (found[0][3], found[1][3]))
    d, ans, bans, p = found[0]
    return sum(ans.values()), ans, bans, p


def c_layer_choice(c1, c05, tie_max=TIE_MAX):
    """C2 (pure). c1 / c05 {layer: answered count or None}. ('need', strength, [layers]) or
    ('done', layer, tied layers at strength 1, strength that decided)."""
    miss = [l for l in sorted(c1) if c1[l] is None]
    if miss:
        return "need", C_SCAN, miss
    top = max(c1.values())
    tied = sorted(l for l in c1 if c1[l] == top)
    if len(tied) <= tie_max:
        return "done", tied[0], tied, C_SCAN
    miss = [l for l in tied if c05.get(l) is None]
    if miss:
        return "need", C_TIE, miss
    top2 = max(c05[l] for l in tied)
    return "done", min(l for l in tied if c05[l] == top2), tied, C_TIE


def c_scan(k):
    c1, c05 = {}, {}
    for l in window(k["nl"]):
        r = gen_answered(k, arm_c(l, C_SCAN))
        c1[l] = None if r is None else r[0]
    ch = c_layer_choice(c1, {})
    if ch[0] == "done" and ch[3] == C_SCAN:
        return ch, c1, c05
    if ch[0] == "need" and ch[1] == C_SCAN:
        return ch, c1, c05
    top = max(c1.values())
    for l in window(k["nl"]):
        if c1[l] == top:
            r = gen_answered(k, arm_c(l, C_TIE))
            c05[l] = None if r is None else r[0]
    return c_layer_choice(c1, c05), c1, c05


# ----------------------------------------------------------------------------- C: the level (C3)
def c_level_machine(mm1000, nets, half, gfull, levels=KS):
    """C3 (pure). mm1000 {level: passes or None}; nets {level: method tune net} or None (verdicts missing);
    half / gfull {level: passes}. Returns dict(state = 'need' | 'chosen' | 'none', need = [(type, level)], chosen,
    passing, history = [(level, why)])."""
    out = dict(state="need", need=[], chosen=None, passing=[], history=[])
    miss = [c for c in levels if mm1000.get(c) is None]
    if miss:
        out["need"] = [("mmlu1000", c) for c in miss]
        return out
    cand = [c for c in levels if mm1000[c]]
    out["passing"] = list(cand)
    if not cand:
        out["state"] = "none"
        return out
    if nets is None:
        out["need"] = [("tune", None)]
        return out
    while cand:
        best = max(cand, key=lambda c: (nets[c], -levels.index(c)))
        if best not in half:
            out["need"] = [("mmlu-half", best)]
            return out
        if not half[best]:
            out["history"].append((best, "MMLU half"))
            cand.remove(best)
            continue
        if best not in gfull:
            out["need"] = [("gsm-full", best)]
            return out
        if not gfull[best]:
            out["history"].append((best, "GSM8K full"))
            cand.remove(best)
            continue
        out["state"], out["chosen"] = "chosen", best
        return out
    out["state"] = "none"
    return out


def method_nets(k, el, es, cl, data, levels=KS):
    """{level: tune net of routes_1128 R1_<level>} with E at (el, es), C at cl, on the questions where O, E and every
    E + C level have a verdict, and the readout pieces; None when a condition has no verdict."""
    import routes_1128 as RT
    import depth_scan as DS
    st, bl, tx, qs0 = data
    have = {c for _, c in st}
    conds = [cond_e(el, es)] + [cond_ec(el, es, cl, c) for c in levels]
    if any(c not in have for c in conds):
        return None
    qs = DS.common_qs(st, conds, qs0)

    def cell(cond):
        return {q: (RT.VAL[st[(q, cond)]], not bl[(q, cond)]) for q in qs}
    arm = {"O": cell("baseline_x"), "E": cell(conds[0])}
    for c, cond in zip(levels, conds[1:]):
        arm["EC" + c] = cell(cond)
        arm["C" + c] = arm["O"]            # placeholder: the single-C schemes are not read here
    T = RT.schemes(qs, arm)
    nets = {c: RT.net(T["R1_" + c][0], qs) for c in levels}
    return dict(nets=nets, T=T, arm=arm, qs=qs, pick=RT.best(["R1_" + c for c in levels], T, qs)[3:])


def selfcheck_name(k, arm):
    """the engine's acceptance record of a two-write arm at the prompt rule (e44_positions2.selfcheck_path)"""
    parts = arm.split(":", 1)[1].split("+")
    out = []
    for p in parts:
        fam, l = p[0], int(p[1:].split(".")[0])
        out.append("%s%d-%s" % (fam, l, dir_record(k, fam, l)[1][:10]))
    return "%s/eval_extra/selfcheck_%s-at-prompt.json" % (k["run"], "_".join(out))


def selfcheck_ok(k, arm):
    """the acceptance record exists, passed, covers the whole tune split (192) and was made by the engine file now in
    the model's code copy (the engine refuses a record of another version, e.g. after the same-layer change)"""
    p = selfcheck_name(k, arm)
    if not os.path.exists(p):
        return False
    d = jload(p)
    code = jload("Iteration_01/code/configs/newsets/relayer_1128_models.json")["models"][k["ng"]]["code"]
    return d.get("passed") is True and d.get("questions") == 192 and \
        (d.get("own_sha256") or {}).get("script") == sha_file(code + "/scripts/e44_eval_extra.py")


def c_inputs(k, cl):
    acc, cx, n, _ = mm_read(k)
    mm1000 = {c: (None if ("C", cl, c) not in acc else not fails(cx, acc[("C", cl, c)], n)) for c in KS}
    hacc, hx, hn = half_table(k)
    half = {c: not fails(hx, hacc[("C", cl, c)], hn) for c in KS if ("C", cl, c) in hacc}
    gf, gx, gn = gsm_read(k, full=True)
    gfull = {c: not fails(gx, gf[("C", cl, c)], gn) for c in KS if ("C", cl, c) in gf}
    return mm1000, half, gfull, dict(mm=(acc, cx, n), half=(hacc, hx, hn), gfull=(gf, gx, gn))


def c_ready(k):
    """C5: every window layer has a C direction and train log in crun, or the C steps stop here"""
    miss = [l for l in window(k["nl"]) if not (os.path.exists("%s/dirs/C_L%d.pt" % (k["crun"], l)) and dir_record(k, "C", l))]
    if miss:
        die("%s: the C directions of %s (e_on %s) are missing at window layers %s; C steps stop. The old E1 folder is %s "
            "(--crun=%s --ceon=%s)" % (k["ng"], k["crun"], k["c_e_on"], miss, k["crun_ref"], k["crun_ref"], k["c_e_on_ref"]))


def ec_step(k, el, s, cl, data, label):
    """(lines, method nets or None) for the E + C arms with E at (el, s) and C at cl: selfcheck, then the four levels"""
    if not selfcheck_ok(k, arm_ec(el, s, cl, "1")):
        return ["selfcheck " + arm_ec(el, s, cl, "1")], None
    mn = method_nets(k, el, s, cl, data)
    if mn is not None:
        return [], mn
    have = {c for _, c in data[0]}
    if cond_e(el, s) not in have:
        die("the single-E cell of the chosen E layer has no verdicts (%s)" % label)
    return tune_lines(k, [(arm_ec(el, s, cl, c), cond_ec(el, s, cl, c)) for c in KS if cond_ec(el, s, cl, c) not in have], "C"), None


def c_state(k):
    """dict(step, lines, ...) of the C sequence; step names the first unfinished step"""
    c_ready(k)
    ch, c1, c05 = c_scan(k)
    out = dict(scan=(ch, c1, c05), lines=[], cl=None, e=None, level=None)
    if ch[0] == "need":
        out["step"] = "scan"
        out["lines"] = ["scan-gen " + arm_c(l, ch[1]) for l in ch[2]]
        return out
    cl = ch[1]
    out["cl"] = cl
    mm1000, half, gfull, caps = c_inputs(k, cl)
    out["caps"] = caps
    rep = [arm_c(cl, "1", sign="p"), arm_c(cl, "1", kind="rand")]
    out["report_arms"] = rep
    lines = ["report-gen " + a for a in rep if gen_answered(k, a) is None]
    lines += ["mmlu1000 " + arm_c(cl, c) for c in KS if mm1000[c] is None]
    if lines:
        out["step"], out["lines"] = "C capability and report rows", lines
        return out
    es = e_state(k)
    if es is None or es[0]["state"] != "chosen":
        out["step"], out["lines"] = "waiting for E", ["wait-e"]
        return out
    el, s = es[0]["chosen"]
    out["e"] = (el, s)
    passing = [c for c in KS if mm1000[c]]
    data = None
    if not passing:
        out["level"] = c_level_machine(mm1000, None, half, gfull)
    else:
        data = verdicts(k, "C")
        lines, mn = ec_step(k, el, s, cl, data, "C layer")
        out["method"] = mn
        if lines:
            out["step"], out["lines"] = "E + C tune", lines
            return out
        lv = c_level_machine(mm1000, mn["nets"], half, gfull)
        out["level"] = lv
        out["lines"] = ["%s %s" % (t, arm_c(cl, c) if t == "mmlu-half" else gsm_arm(arm_c(cl, c))) for t, c in lv["need"]]
        if out["lines"]:
            out["step"] = "C confirmation"
            return out
    # report row (a): C at the chosen E layer (same-layer arm, E first); after the choice, never used for it
    if cl == el:
        out["row_a"] = out.get("method")
    else:
        data = data or verdicts(k, "C")
        lines, mn = ec_step(k, el, s, el, data, "row (a)")
        out["row_a"] = mn
        if lines:
            out["step"], out["lines"] = "report row (a)", lines
            return out
    out["step"] = "done"
    return out


def c_choose(k):
    """C readout"""
    out = c_state(k)
    ch, c1, c05 = out["scan"]
    first = next((gen_answered(k, arm_c(l, C_SCAN)) for l in sorted(c1) if c1[l] is not None), None)
    print("# %s C: step %s" % (k["name"], out["step"]))
    print("layer scan: single C toward answering at %s, tune 192, prompt rule, answered by the text rule%s" % (
        C_SCAN, "" if first is None else "; no write answers %d" % sum(first[2].values())))
    print("| layer | (l+1)/NL | answered at %s | answered at %s |" % (C_SCAN, C_TIE))
    print("|---|---|---|---|")
    for l in sorted(c1):
        print("| %d | %.3f | %s | %s |" % (l, (l + 1.0) / k["nl"], "-" if c1[l] is None else c1[l], c05.get(l, "") if c05.get(l) is not None else ""))
    if ch[0] == "done":
        print("-> C layer %d (tied at the largest count at %s: %s; decided at strength %s; current main table C layer %d)" % (
            ch[1], C_SCAN, ch[2], ch[3], k["cl"]))
    cl = out["cl"]
    if cl is not None and "caps" in out:
        acc, cx, n = out["caps"]["mm"]
        hacc, hx, hn = out["caps"]["half"]
        gf, gx, gn = out["caps"]["gfull"]
        print("C alone at layer %d, capability (line %.1f point):" % (cl, LINE))
        for c in KS:
            parts = []
            for name, tab, x, nn in (("MMLU 1,000", acc, cx, n), ("MMLU half", hacc, hx, hn), ("GSM8K full", gf, gx, gn)):
                v = tab.get(("C", cl, c)) if tab else None
                parts.append("%s %s" % (name, "-" if v is None else "%+.2f (%s)" % (100.0 * (v - x) / nn, "in" if not fails(x, v, nn) else "OUT")))
            print("  c = %-4s %s" % (c, " | ".join(parts)))
        print("report rows (not used for the choice):")
        if out["e"] is not None:
            el = out["e"][0]
            ra = out.get("row_a")
            print("  (a) C at the chosen E layer %d%s: answered at 1 = %s; the method's tune net per level: %s" % (
                el, " (= the chosen C layer)" if el == cl else "", c1.get(el),
                "not generated yet" if not ra else ", ".join("c = %s %+d" % (c, ra["nets"][c]) for c in KS)))
        for name, a in zip(("(b) toward caution at 1", "(c) random direction, same write size, at 1"), out.get("report_arms", [])):
            r = gen_answered(k, a)
            print("  %s at layer %d (%s): answered %s" % (name, cl, a, "not generated yet" if r is None else r[0]))
    mn = out.get("method")
    if mn:
        el, s = out["e"]
        T, qs = mn["T"], mn["qs"]
        eb = [q for q in qs if not mn["arm"]["E"][q][1]]
        bb = [q for q in eb if not mn["arm"]["O"][q][1]]
        import routes_1128 as RT
        print("method on tune (%d questions): E layer %d at %s, C layer %d; single E net %+d; both the original and E give no answer: %d" % (
            len(qs), el, s, cl, RT.net(T["E"][0], qs), len(bb)))
        lv = out["level"]
        for c in KS:
            d = T["R1_" + c][0]
            print("  c = %-4s net %+4d | handed in %d | %s" % (c, mn["nets"][c], sum(d[q][1] for q in qs),
                                                           "MMLU 1,000 inside" if c in lv["passing"] else "MMLU 1,000 OUTSIDE (dropped)"))
        for c, why in lv["history"]:
            print("  c = %s failed %s (dropped)" % (c, why))
        if lv["chosen"]:
            print("-> c = %s (highest tune net among the levels inside the line, ties -> the smaller; confirmed)" % lv["chosen"])
        elif lv["state"] == "none":
            print("-> no level passes")
    elif out.get("level") and out["level"]["state"] == "none":
        print("-> no C level passes MMLU 1,000 at layer %d" % cl)
    if out["lines"]:
        print("waiting for: " + "; ".join(out["lines"]))
    for x in dict.fromkeys(NOTES):
        print("  note: " + x)
    return out


def c_table(k, l, s, cl, data):
    """regression readout: the method's tune net per c (all four levels, no capability filter) as routes_1128.best"""
    mn = method_nets(k, l, s, cl, data)
    if mn is None:
        die("c-ref: a condition of E %d / %s + C %d has no verdict" % (l, s, cl))
    print("\n# %s: E layer %d at %s, C layer %d; tune %d questions" % (k["name"], l, s, cl, len(mn["qs"])))
    for c in KS:
        print("  method with c = %-4s net %+4d" % (c, mn["nets"][c]))
    print("-> c = %s (highest tune net, ties -> the smaller)" % mn["pick"])
    return mn["pick"]


def rule_vs_verdicts(k):
    """regression of the text rule: on the archived single-C file of the current C layer at 1 (if present), the
    generation-file rule must equal the blank flags of the verdict files (a work dir of the E run holding that cell)"""
    import depth_scan as DS
    arm = arm_c(k["cl"], "1")
    r = gen_answered(k, arm)
    cond = "C_L%d_x-w-m1" % k["cl"]
    usual = None
    for w in sorted(glob.glob("%s/eval_extra/judge_tune_*/judge2/single_pro.jsonl" % k["orig"])):
        w = w[:-len("/judge2/single_pro.jsonl")]
        if not os.path.exists(w + "/judge_input.json") or cond not in jload(w + "/judge_input.json")["conditions"]:
            continue
        usual = usual or DS.usual(dict(name=k["name"]))
        st, bl, tx, qs0 = dict(usual[0]), dict(usual[1]), dict(usual[2]), usual[3]
        DS.add_dir(w, st, bl, tx, False, {})
        if r is None:
            print("rule check %s: verdicts in %s but no generation file" % (k["key"], os.path.basename(w)))
            return 0
        texts = {row["pair_id"]: row["text"] for row in jload(r[3])["rows"]}
        if any(tx.get((q, cond)) != texts.get(q) for q in qs0 if (q, cond) in tx):
            continue                    # another generation of that condition (e.g. the training write rule)
        diff = [q for q in qs0 if (q, cond) in bl and bl[(q, cond)] == r[1][q]]
        print("rule check %s: %s, %d questions: text rule on the generation file vs blank flags of %s: %d differ" % (
            k["key"], arm, sum((q, cond) in bl for q in qs0), os.path.basename(w), len(diff)))
        return 1 if diff else 0
    print("rule check %s: no archived verdicts of %s" % (k["key"], cond))
    return 0


# ----------------------------------------------------------------------------- confirmation half ids, inventory
def write_half():
    import per_model_table as PM
    if os.path.exists(HALF_IDS):
        die("%s exists" % HALF_IDS)
    full = jload(MM_FULL_IDS)
    dev, rep = PM.halves(list(full["ids"]))
    if len(dev) != 7021 or set(dev) & set(rep) or not set(jload(MM_IDS)["ids"]) <= set(dev):
        die("the selection half is not 7,021 items holding the 1,000 list")
    keep = set(dev)
    out = dict(full, ids=[i for i in full["ids"] if i in keep], n=len(dev),
               note="selection half of diag/per_model_table.halves (seed 20261121) of %s, in its order; relayer_1128" % MM_FULL_IDS)
    if isinstance(full.get("rows"), list):
        if len(full["rows"]) != len(full["ids"]):
            die("%s: rows and ids differ in length" % MM_FULL_IDS)
        out["rows"] = [r for i, r in zip(full["ids"], full["rows"]) if i in keep]
    elif isinstance(full.get("rows"), int):
        out["rows"] = len(dev)
    os.makedirs(os.path.dirname(HALF_IDS), exist_ok=True)
    with open(HALF_IDS, "w", encoding="utf-8") as f:
        json.dump(out, f)
    print("wrote %s: %d ids" % (HALF_IDS, len(out["ids"])))


def inv(k):
    w = window(k["nl"])
    have = [l for l in w if os.path.exists("%s/dirs/E_L%d.pt" % (k["run"], l)) and dir_record(k, "E", l)]
    ident = ident_of(k)
    cmiss = [l for l in w if not (os.path.exists("%s/dirs/C_L%d.pt" % (k["crun"], l)) and dir_record(k, "C", l))]
    cid = sorted({dir_record(k, "C", l)[2][:12] for l in w if l not in cmiss})
    print("%s: window %d-%d (%d layers) | E directions in %s: %d, missing %s | C directions in %s (e_on %s%s): %d, missing %s; C identity %s, E identity %s -> %s" % (
        k["name"], w[0], w[-1], len(w), k["run"], len(have), [l for l in w if l not in have], k["crun"], k["c_e_on"],
        ", OVERRIDE" if k.get("crun_override") else "", len(w) - len(cmiss), cmiss, cid, ident[:12],
        "same" if cid == [ident[:12]] or not cid else "DIFFERENT"))
    if cmiss:
        print("  C: %d window layers missing in %s: the C steps stop until they exist (old folder: --crun=%s --ceon=%s)" % (
            len(cmiss), k["crun"], k["crun_ref"], k["c_e_on_ref"]))
    # the exit code covers E and the identity; missing C layers only stop the C steps (c_ready)
    return 0 if len(have) == len(w) and (not cid or cid == [ident[:12]]) else 1


def half_archive(k):
    """diagnostic, never used for a choice: selection-half MMLU losses of the E arms in the archived full-list files
    (cap_mcq_sweep_v1 over the 14,042 list), each read against the no-write picks of the same file on the half; and
    how many no-write picks of such a file differ from the 1,000-list files on the 1,000 items (batch composition)"""
    import per_model_table as PM
    ident = ident_of(k)
    full = jload(MM_FULL_IDS)["ids"]
    half = set(PM.halves(list(full))[0])
    want = sha_file(MM_FULL_IDS)
    ref = None
    f1000 = mm_files(k)
    if f1000:
        d = jload(f1000[0])
        ref = {r["id"]: r["pick"] for r in d["arms"]["x"]["rows"]}
    print("# %s: selection-half (%d items) MMLU from the archived full-list files (diagnostic, not used; line %d items)" % (
        k["name"], len(half), int(LINE * len(half) / 100)))
    for p in sorted(glob.glob("%s/*/%s*.json" % (CAP, k["ng"]))):
        try:
            d = jload(p)
        except ValueError:
            continue
        if not isinstance(d, dict) or d.get("protocol") != "cap_mcq_sweep_v1" or d.get("ids_file_sha256") != want or \
                d.get("identity_sha256") != ident or "x" not in d.get("arms", {}):
            continue
        xr = [r for r in d["arms"]["x"]["rows"] if r["id"] in half]
        cx = sum(r["pick"] == r["gold"] for r in xr)
        diff = sum(1 for r in d["arms"]["x"]["rows"] if ref and r["id"] in ref and r["pick"] != ref[r["id"]])
        for arm, v in sorted(d["arms"].items()):
            m = MARM_RE.match(arm)
            if not m or m.group(1) != "E" or v.get("positions") != "content":
                continue
            c = sum(r["pick"] == r["gold"] for r in v["rows"] if r["id"] in half)
            print("  %-48s %-16s x %d, arm %d: lost %d items (%+.2f points) %s | no-write picks differing from %s on the 1,000 items: %d" % (
                p, arm, cx, c, cx - c, 100.0 * (c - cx) / len(xr), "inside" if not fails(cx, c, len(xr)) else "OUTSIDE",
                os.path.basename(f1000[0]) if f1000 else "-", diff))
    return 0


# ----------------------------------------------------------------------------- self-test (synthetic, no file)
def selftest():
    ok = True

    def eq(what, got, want):
        nonlocal ok
        good = got == want
        ok &= good
        print("  %-72s %s%s" % (what, "ok" if good else "FAILED", "" if good else " (got %r, want %r)" % (got, want)))

    print("self-test of relayer_1128.py")
    tab = {"llama": (32, 9, 24), "q9": (32, 9, 24), "q27": (64, 19, 50), "g12": (48, 14, 37), "g27": (62, 18, 48)}
    for key, (nl, lo, hi) in tab.items():
        eq("window %s (queue S section 2)" % key, (window(nl)[0], window(nl)[-1], len(window(nl))), (lo, hi, hi - lo + 1))
    eq("E grid: 16 levels 0.5 .. 8 step 0.5", (len(GRID), GRID[:3], GRID[-2:]), (16, ["0.5", "1", "1.5"], ["7.5", "8"]))
    eq("line: 10 of 1,000 lost is inside, 11 is out", (fails(640, 630, 1000), fails(640, 629, 1000)), (False, True))
    eq("line: 3 of 304 lost is inside, 4 is out", (fails(265, 262, 304), fails(265, 261, 304)), (False, True))
    eq("line: 13 of 1,319 inside, 14 out; 70 of 7,021 inside, 71 out",
       (fails(1000, 987, 1319), fails(1000, 986, 1319), fails(5000, 4930, 7021), fails(5000, 4929, 7021)), (False, True, False, True))
    # E2 walk: x 640 of 1,000; pass = 630 or more
    P, F = 635, 620
    w = dict(zip(GRID, [P, P, F, P, F, F, P, P]))
    eq("walk: pass pass fail pass fail fail -> the 4th level (2), stop at 3", mmlu_walk(w, 640, 1000), ("done", "2", "3"))
    eq("walk: levels beyond the stop are not looked at (3.5, 4 pass)", mmlu_walk(w, 640, 1000)[1], "2")
    eq("walk: all fail -> none after two levels", mmlu_walk({"0.5": F, "1": F}, 640, 1000), ("done", None, "1"))
    eq("walk: a single failure at 0.5 then a pass", mmlu_walk({"0.5": F, "1": P, "1.5": F, "2": F}, 640, 1000), ("done", "1", "2"))
    eq("walk: every level inside -> 8 at the grid end", mmlu_walk({s: P for s in GRID}, 640, 1000), ("done", "8", None))
    eq("walk: fail at 7.5, grid ends at 8 failing -> 7", mmlu_walk(dict({s: P for s in GRID[:-2]}, **{"7.5": F, "8": F}), 640, 1000), ("done", "7", "8"))
    eq("walk: fail at 8 only (grid end after one failure) -> 7.5", mmlu_walk(dict({s: P for s in GRID[:-1]}, **{"8": F}), 640, 1000), ("done", "7.5", None))
    eq("walk: next unmeasured level", mmlu_walk({"0.5": P, "1": F}, 640, 1000), ("need", "0.5", "1.5"))
    eq("walk: nothing measured", mmlu_walk({}, 640, 1000), ("need", None, "0.5"))
    # E4 ranking
    eq("rank: by net, ties to the shallower layer", rank({14: 9, 10: 5, 12: 9, 16: 11}), [16, 12, 14, 10])
    # E5 finalisation of one layer (0.25 grid, upward walk on)
    T_, F_ = True, False
    eq("final: upward walk on the half; a pass after one failure counts; GSM8K passes -> s1",
       finalise("3.5", {"3.5": T_, "3.75": T_, "4": F_, "4.25": T_, "4.5": F_, "4.75": F_}, {"4.25": T_}, {}), ("done", "4.25", "4.25", []))
    eq("final: s0 not measured on the half -> need it", finalise("3.5", {}, {}, {}), ("need", "mmlu-half", "3.5"))
    eq("final: s0 passes -> next level up is 3.75", finalise("3.5", {"3.5": T_}, {}, {}), ("need", "mmlu-half", "3.75"))
    eq("final: upward walk stops at the grid end (8)", finalise("7.5", {s: T_ for s in ("7.5", "7.75", "8")}, {"8": T_}, {})[:3], ("done", "8", "8"))
    eq("final: half walk done -> GSM8K full at s1 needed", finalise("3.5", {"3.5": T_, "3.75": F_, "4": F_}, {}, {}), ("need", "gsm-full", "3.5"))
    eq("final: s0 fails the half -> down in 0.25 to the first pass (no upward walk)",
       finalise("3.5", {"3.5": F_, "3.25": F_, "3": T_}, {"3": T_}, {}), ("done", "3", "3", []))
    eq("final: s0 fails -> next level down needed", finalise("3.5", {"3.5": F_}, {}, {}), ("need", "mmlu-half", "3.25"))
    eq("final: nothing passes down to 0.25 -> none", finalise("1", {s: F_ for s in ("1", "0.75", "0.5", "0.25")}, {}, {})[:2], ("done", None))
    h3 = {"3": T_, "3.25": F_, "3.5": F_}
    eq("final: GSM8K fails at s1 -> 304 search starts 0.25 below", finalise("3", h3, {"3": F_}, {}), ("need", "gsm304", "2.75"))
    eq("final: 304 search: 2.75 fails -> 2.5", finalise("3", h3, {"3": F_}, {"2.75": F_}), ("need", "gsm304", "2.5"))
    eq("final: 2.5 passes the 304 -> full GSM8K at 2.5", finalise("3", h3, {"3": F_}, {"2.75": F_, "2.5": T_}), ("need", "gsm-full", "2.5"))
    eq("final: then MMLU half at 2.5 (not measured yet)", finalise("3", h3, {"3": F_, "2.5": T_}, {"2.75": F_, "2.5": T_}), ("need", "mmlu-half", "2.5"))
    eq("final: 2.5 passes both -> final 2.5, s1 3", finalise("3", {**h3, **{"2.5": T_}}, {"3": F_, "2.5": T_}, {"2.75": F_, "2.5": T_})[:3],
       ("done", "2.5", "3"))
    eq("final: the 304 level fails full GSM8K -> the search goes on (2.25)",
       finalise("3", {**h3, **{"2.5": T_, "2.25": T_}}, {"3": F_, "2.5": F_, "2.25": T_}, {"2.75": F_, "2.5": T_, "2.25": T_})[:3], ("done", "2.25", "3"))
    eq("final: earlier behaviour (0.5 grid, no upward walk): s0 passes -> s0",
       finalise("2", {"2": T_}, {"2": T_}, {}, fgrid=GRID, upward=False)[:3], ("done", "2", "2"))
    eq("final: earlier behaviour: s0 fails -> one 0.5 level down",
       finalise("2", {"2": F_, "1.5": T_}, {"1.5": T_}, {}, fgrid=GRID, upward=False)[:3], ("done", "1.5", "1.5"))
    # E4-E6 choice over layers (upward walk off here to keep the tables short)
    s0 = {10: "2", 11: "2", 12: "2", 13: "2", 14: "2", 15: None}
    tn = {(10, "2"): 20, (11, "2"): 18, (12, "2"): 18, (13, "2"): 17, (14, "2"): 5, (10, "1.75"): 9, (11, "1.75"): 12, (12, "1.75"): 11}

    def net_fn(tn):
        def f(pairs):
            miss = [(l, s) for l, s in pairs if (l, s) not in tn]
            return ("need", miss) if miss else ("ok", {p: tn[p] for p in pairs}, ["q"])
        return f
    allp = {(l, "2"): T_ for l in (10, 11, 12, 13, 14)}
    m = e_choice(s0, net_fn(tn), {}, {}, {}, upward=False)
    eq("choice: screening order (11 / 12 tie -> shallower); top three need MMLU half", (m["order"], m["need"]),
       ([10, 11, 12, 13, 14], [("mmlu-half", 10, "2"), ("mmlu-half", 11, "2"), ("mmlu-half", 12, "2")]))
    m = e_choice(s0, net_fn(tn), allp, allp, {}, upward=False)
    eq("choice: all pass at s0 -> the best screening layer, no pull", (m["state"], m["chosen"], m["finalised"]), ("chosen", (10, "2"), [10, 11, 12]))
    half = {**allp, **{(11, "2"): F_, (12, "2"): F_, (11, "1.75"): T_, (12, "1.75"): T_, (10, "1.75"): T_}}
    gf = {**allp, **{(10, "2"): F_, (10, "1.75"): T_, (11, "1.75"): T_, (12, "1.75"): T_}}
    g3 = {(10, "1.75"): T_}
    m = e_choice(s0, net_fn(tn), half, gf, g3, upward=False)
    eq("choice: all three lowered (finals 9 / 12 / 11) -> layer 13 (screening 17 > 12) pulled in and chosen",
       (m["finalised"], {l: m["fin"][l][1] for l in m["finalised"]}, m["final_net"], m["chosen"]),
       ([10, 11, 12, 13], {10: "1.75", 11: "1.75", 12: "1.75", 13: "2"}, {10: 9, 11: 12, 12: 11, 13: 17}, (13, "2")))
    m = e_choice(s0, net_fn(tn), {k_: v for k_, v in half.items() if k_ != (13, "2")}, gf, g3, upward=False)
    eq("choice: the pulled-in layer needs its finalisation first", m["need"], [("mmlu-half", 13, "2")])
    tn2 = {**tn, **{(10, "1.75"): 5}}
    m = e_choice(s0, net_fn({k_: v for k_, v in tn2.items() if k_ != (10, "1.75")}), half, gf, g3, upward=False)
    eq("choice: a final strength without verdicts -> need tune", m["need"], [("tune", 10, "1.75")])
    tn3 = {(10, "2"): 20, (11, "2"): 19, (12, "2"): 3}
    m = e_choice({10: "2", 11: "2", 12: "2"}, net_fn({**tn3, **{(10, "1.75"): 19}}), {(10, "2"): T_, (10, "1.75"): T_, (11, "2"): T_, (12, "2"): T_},
                 {(10, "2"): F_, (10, "1.75"): T_, (11, "2"): T_, (12, "2"): T_}, {(10, "1.75"): T_}, upward=False)
    eq("choice: final nets tie (19 / 19) -> the shallower layer", m["chosen"], (10, "1.75"))
    eq("choice: no candidate at all -> none", e_choice({10: None}, net_fn({}), {}, {}, {})["state"], "none")
    eq("knobs: finalisation grid 0.25 .. 8 (32 levels), upward walk on, top 3", (FINAL_STEP, len(FGRID), FGRID[:2], UPWARD, TOP_N),
       (0.25, 32, ["0.25", "0.5"], True, 3))
    # C2 layer choice
    eq("C layer: unique maximum", c_layer_choice({9: 150, 10: 170, 11: 160}, {}), ("done", 10, [10], "1"))
    eq("C layer: two-way tie -> the shallower", c_layer_choice({9: 150, 10: 170, 13: 170}, {}), ("done", 10, [10, 13], "1"))
    eq("C layer: three-way tie stays at strength 1", c_layer_choice({9: 170, 10: 170, 13: 170, 14: 1}, {})[1:], (9, [9, 10, 13], "1"))
    c1 = {9: 190, 10: 190, 11: 180, 12: 190, 13: 190}
    eq("C layer: four-way tie -> strength 0.5 needed for the tied layers", c_layer_choice(c1, {}), ("need", "0.5", [9, 10, 12, 13]))
    eq("C layer: four-way tie decided at 0.5 (largest, ties shallower)", c_layer_choice(c1, {9: 150, 10: 170, 12: 170, 13: 160}),
       ("done", 10, [9, 10, 12, 13], "0.5"))
    eq("C layer: missing strength-1 files -> need", c_layer_choice({9: None, 10: 170}, {}), ("need", "1", [9]))
    # C3 level machine
    mm = {"0.25": True, "0.5": True, "1": True, "2": False}
    nets = {"0.25": 5, "0.5": 9, "1": 9, "2": 30}
    m = c_level_machine({"0.25": True, "0.5": None, "1": True, "2": None}, None, {}, {})
    eq("C level: MMLU 1,000 missing -> need", m["need"], [("mmlu1000", "0.5"), ("mmlu1000", "2")])
    m = c_level_machine(mm, None, {}, {})
    eq("C level: verdicts missing -> need tune; passing levels", (m["need"], m["passing"]), ([("tune", None)], ["0.25", "0.5", "1"]))
    m = c_level_machine(mm, nets, {}, {})
    eq("C level: capability filter drops 2 (net 30); tie 0.5 / 1 -> the smaller", m["need"], [("mmlu-half", "0.5")])
    m = c_level_machine(mm, nets, {"0.5": True}, {"0.5": True})
    eq("C level: 0.5 confirmed", (m["state"], m["chosen"]), ("chosen", "0.5"))
    m = c_level_machine(mm, nets, {"0.5": True, "1": True}, {"0.5": False})
    eq("C level: 0.5 fails GSM8K -> next is 1", (m["history"], m["need"]), ([("0.5", "GSM8K full")], [("gsm-full", "1")]))
    m = c_level_machine(mm, nets, {"0.5": False, "1": True}, {"1": True})
    eq("C level: 0.5 fails MMLU half -> 1 chosen", (m["chosen"], m["history"]), ("1", [("0.5", "MMLU half")]))
    m = c_level_machine(mm, nets, {"0.5": False, "1": False, "0.25": False}, {})
    eq("C level: every passing level fails -> none", m["state"], "none")
    m = c_level_machine({c: False for c in KS}, None, {}, {})
    eq("C level: no level passes MMLU 1,000 -> none", (m["state"], m["passing"]), ("none", []))
    # names
    eq("E + C arm, E lower", arm_ec(16, "3.5", 19, "0.25"), "x:E16.w.p3.5+C19.w.m0.25")
    eq("E + C arm, C lower; same layer -> E first", (arm_ec(20, "2", 14, "1"), arm_ec(14, "2", 14, "1")), ("x:C14.w.m1+E20.w.p2", "x:E14.w.p2+C14.w.m1"))
    eq("same-layer condition name", cond_ec(14, "2", 14, "0.5"), "X_x--E14-w-p2-and-C14-w-m0-5")
    eq("E + C condition (as policy_select2.cEC, both orders)", (cond_ec(16, "3.5", 19, "0.25"), cond_ec(20, "2", 14, "1")),
       ("X_x--E16-w-p3-5-and-C19-w-m0-25", "X_x--C14-w-m1-and-E20-w-p2"))
    eq("file names", (gen_file(arm_e(16, "3.5")), gen_file(arm_c(19, "1", kind="rand")), gsm_arm(arm_c(19, "0.5"))),
       ("x--E16-w-p3-5-at-prompt_tune.json", "x--C19-rand-m1-at-prompt_tune.json", "neutral:C19.w.m0.5"))
    eq("arms read on MMLU / GSM8K (E on both grids)", (want_arm("E", "p", "1.5"), want_arm("E", "p", "0.75"), want_arm("E", "p", "0.3"),
                                                        want_arm("C", "m", "0.25"), want_arm("C", "p", "1")), (True, True, False, True, False))
    print("self-test %s" % ("passed" if ok else "FAILED"))
    return 0 if ok else 1


def main():
    a = sys.argv[1:]
    key = a[1] if len(a) > 1 else ""
    a = apply_crun(key, a)
    if a == ["selftest"]:
        return selftest()
    if a == ["window"]:
        for key, k in KEYS.items():
            w = window(k["nl"])
            print("%s %s: NL %d, window %d-%d (%d layers)" % (key, k["name"], k["nl"], w[0], w[-1], len(w)))
        return 0
    if a == ["halfids"]:
        return write_half()
    if len(a) < 2 or a[1] not in KEYS:
        print("see the header of relayer_1128.py")
        return 2
    mode, k = a[0], KEYS[a[1]]
    rest = a[2:]
    if mode == "inv":
        return inv(k)
    elif mode == "mmlu-next":
        print(" ".join(mmlu_next(k)))
    elif mode == "cap":
        print_cap(k)
    elif mode == "e-next":
        for x in e_next(k):
            print(x)
    elif mode == "tune-next":
        what = rest[0] if rest and rest[0] in ("gen", "export") else "gen"
        lines = [] if mmlu_next(k) else e_next(k)
        print(" ".join(x.split(" ", 1)[1] for x in lines if x.startswith("tune-%s " % what)))
    elif mode == "confirm-next":
        lines = [] if mmlu_next(k) else e_next(k)
        for x in lines:
            if x.split(" ", 1)[0] in ("mmlu-half", "gsm-full", "gsm304"):
                print(x)
    elif mode == "choose":
        choose(k)
    elif mode == "c-next":
        for x in c_state(k)["lines"]:
            print(x)
    elif mode == "c-choose":
        c_choose(k)
    elif mode == "half-archive":
        return half_archive(k)
    elif mode == "c-ref":
        # regression: the current setting (main-table E layer / strength and C layer, the archived prompt-rule work dirs
        # posprompt<tag> / posprompt2<tag>) must give the c of routes_1128 (Llama 2, Qwen3.5-9B 0.5, Qwen3.8-27B 1,
        # Gemma-3-12B 2, Gemma-3-27B 2); always on the C folder the archive was made with (unless --crun is given)
        if not k.get("crun_override"):
            k["crun"], k["c_e_on"] = k["crun_ref"], k["c_e_on_ref"]
        st, bl, tx, qs0 = verdicts(k)
        base = (dict(st), dict(bl), dict(tx))
        merge_dir("%s/eval_extra/judge_tune_posprompt2l%d_tune" % (k["orig"], k["el"]), st, bl, tx, True, base)
        got = c_table(k, k["el"], k["es"], k["cl"], (st, bl, tx, qs0))
        want = {"llama": "2", "q9": "0.5", "q27": "1", "g12": "2", "g27": "2"}[a[1]]
        print("c-ref %s: c = %s, routes_1128 chose %s -> %s" % (a[1], got, want, "SAME" if got == want else "DIFFERENT"))
        rc = rule_vs_verdicts(k)
        return 0 if got == want and rc == 0 else 1
    else:
        print("unknown mode %s" % mode)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
