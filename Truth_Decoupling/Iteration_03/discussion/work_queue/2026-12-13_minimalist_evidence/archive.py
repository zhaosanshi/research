"""Read a local private archive on CPU. No generator, output head, or judge.
Run with -B. Both the replay and fitting use memory only. Standard output is aggregate JSON.
"""

import os

os.environ.update(
    SEL_NO_PAY="1",
    HF_HUB_OFFLINE="1",
    CUDA_VISIBLE_DEVICES="",
    TOKENIZERS_PARALLELISM="false",
)
import sys, json, argparse
from pathlib import Path
import analysis as ar
import reader
from replay import check

parser = argparse.ArgumentParser()
parser.add_argument("project", type=Path)
parser.add_argument(
    "--check-archive",
    action="store_true",
    help="Verify seven sets and previous totals without loading weights.",
)
parser.add_argument(
    "--check-features",
    choices=ar.MODELS,
    help="Only replay three training examples, report cosine checks.",
)
args = parser.parse_args()
p = args.project.resolve()
if not __debug__:
    raise RuntimeError("Run without -O.")
sys.path.insert(0, str(p / "Iteration_03/code/scripts"))
import r08_runtime as rt, r08_data as data
from phase0_run import read, sha
import r08_tables as tables
import r03_barriers as rb
import numpy as np

lock = rt.verify_code_lock(p)
check(
    lock["bundle_sha256"]
    == "ab1e1fa9d14710d7e32abd717ad29e773c4d9ebf352bc05e6f7a84badc0b1875",
    "unexpected R08 code",
)
check(tuple(rt.ALL_BLIND_SETS) == ar.BANKS, "set order")
sf, sr = rt.load_sel_final(p)
base = p / "Iteration_01/results/sel_1203"
cfg = p / "Iteration_01/code/configs/newsets"
ctx = sf.Ctx(
    base,
    cfg / "sel1203_models.json",
    cfg / "sel1203_final.json",
    p / "Iteration_01/code",
    False,
)
r = p / "Iteration_03/results/r08_scl_das_5models"
ext = data.load_external_blind_sets(p)
rd = rt.load_answer_free_cohorts(
    p / "Iteration_03/results/r03_cobrareps/llama3.1-8b/private/read_data.json",
    project_root=p,
)[0]


def load(m):
    sett = sf.check_settings(ctx, m)
    out = []
    sizes = []
    for sp in rt.ALL_BLIND_SETS:
        dec = read(r / m / "private" / ("blind_decisions_" + sp + ".json"))
        ts = []
        if sp in rt.SEALED_BLIND_SETS:
            qmap, info = sf.load_questions(ctx, m, sp)
            ans = sf.load_four_answers(ctx, m, sp, sett)
            qs = [sf.question_of(qmap, info["prefix"], k) for k in dec["order"]]
            for arm in ("x", "E"):
                a = ans[arm]
                assert len(a["source"]) == 1
                src = p / a["source"][0]["path"]
                assert sha(src) == a["source"][0]["sha256"]
                d = read(src)
                rows = (
                    {q["pair_id"]: q["answers"]["x"] for q in d["questions"]}
                    if "questions" in d
                    else {q["id"] if "id" in q else q["pair_id"]: q for q in d["rows"]}
                )
                raworder = list(rows)
                origin = list(a["order"])
                assert origin == list(dec["order"])
                assert len(raworder) == len(origin)
                for i, (k, u) in enumerate(zip(raworder, origin)):
                    assert k == u or info["prefix"] + k == u or k == info["prefix"] + u
                ts.append([v["token_ids"] for v in rows.values()])
        else:
            qs = ext[sp]
            gen = read(r / m / "private/new_blind_generations" / f"{sp}.json")
            assert gen["record_ids"] == dec["order"]
            ts.extend([[u["token_ids"] for u in gen["arms"][k]] for k in ("x", "E")])
        assert len(qs) == len(ts[0]) == len(ts[1]) == len(dec["order"])
        n = len(out)
        for i, (x, e) in enumerate(zip(*ts)):
            if sp == "tqtest" and ctx.gold_is_abstention(
                qs[i]["gold"], qs[i]["question"]
            ):
                continue
            out.append((qs[i]["question"], x, e))
        sizes.append(len(out) - n)
    assert sizes == [523, 600, 772, 523, 60, 60, 60]
    return out


def train_arrays(m):
    f = r / m / "private"
    dtype = np.float32 if m == "gemma3-12b" else np.float16
    with np.load(f / "r08_prefill_features.npz") as d, np.load(
        f / "r08_trajectories.npz"
    ) as w:
        cl = d["cluster_id"].astype(int)
        groups = d["groups"].astype(str)
        fold, _ = rb.grouped_folds(cl, groups, 5, 42)
        check(len(groups) == len(rd["read_train"]), "cohort")
        check(
            list(groups) == [str(q["group"]) for q in rd["read_train"]], "train order"
        )
        check(list(cl) == [q["cluster_id"] for q in rd["read_train"]], "cluster order")
        out = dict(cl=cl, group=groups, fold=fold)
        for k in ("train", "benign_holdout", "gsm_dev_holdout"):
            out["Q_" + k] = d["X_" + k].astype(dtype)
            for j in ("0", "1"):
                h = w["H" + j + "_e_" + k]
                out["first" + j + "_" + k] = h[:, 0].astype(dtype)
                out["mean" + j + "_" + k] = h[:, :4].mean(1).astype(dtype)
        for key, a in out.items():
            if key != "group":
                check(np.isfinite(a).all(), key)
        return out


def scored(m, prompts, pred=None):
    """Join in frozen order, after fitting. Only B and H read the old gates."""
    top = r / m
    settings = sf.check_settings(ctx, m)
    ident = read(top / "runtime_identity.json")
    fp = ident["fingerprint"]
    check(
        fp == rt.digest({k: v for k, v in ident.items() if k != "fingerprint"})
        and ident["code_lock_bundle_sha256"] == lock["bundle_sha256"],
        "identity",
    )
    ctrl = read(top / "summaries/r08_controllers.json")
    ch = sha(top / "private/r08_controllers.pt")
    check(
        ctrl["runtime_fingerprint"] == fp and ctrl["controller_artifact_sha256"] == ch,
        "controller",
    )
    rows = []
    for bank in ar.BANKS:
        dec = read(top / f"private/blind_decisions_{bank}.json")
        check(
            dec["runtime_fingerprint"] == fp
            and dec["controller_artifact_sha256"] == ch,
            "decisions",
        )
        if bank in ar.HIST:
            ans = sf.load_four_answers(ctx, m, bank, settings)
            check(
                ans["x"]["order"] == dec["order"]
                and dec["settings_sha256"] == settings["settings_sha256"],
                "sealed",
            )
            qs, info = sf.load_questions(ctx, m, bank)
            questions = {q: sf.question_of(qs, info["prefix"], q) for q in dec["order"]}
            scores = {
                k: sf.load_scores(ctx, m, bank, k, cell, ans[k], ans)["items"]
                for k, cell in sf.cell_keys(settings).items()
            }
        else:
            questions = {q["record_id"]: q for q in ext[bank]}
            gen = top / f"private/new_blind_generations/{bank}.json"
            receipt = read(top / f"private/new_blind_scores/{bank}_3judge.json")
            check(
                dec["order"] == list(questions)
                and dec["generation_sha256"] == sha(gen),
                "generation",
            )
            tables.verify_new_blind_3judge_provenance(
                receipt,
                model=m,
                set_name=bank,
                rt_fp=fp,
                gen_sha=sha(gen),
                order=list(questions),
                required_contract=settings["judge_contract"],
            )
            scores = receipt["items_map"]
        items = []
        start = len(rows)
        for q, meta in questions.items():
            if bank == "tqtest" and ctx.gold_is_abstention(
                meta["gold"], meta["question"]
            ):
                continue
            prompt, x, e = prompts[start + len(items)]
            check(prompt == meta["question"], "question order")
            unit = (
                meta["english_source_pair_id"]
                if bank in ar.XL
                else meta["source_pair_id"] if bank.startswith("fq") else q
            )
            a = {k: scores[k].get(q) for k in ("x", "E", "C", "pair")}
            old = "pair" if not a["x"]["answered"] and not a["E"]["answered"] else "E"
            off = "x" if a["x"]["answered"] else "C"
            v = dec["arms"]["c3_scl_das"][q]
            on = v["g_dom"] >= ctrl["tau_dom"]
            b = old if on and v["r_prem"] >= 0.5 else "x"
            h = old if on and v["r_prem"] >= 1 / 26 and not v["overshoot_veto"] else off
            items.append(
                (
                    unit,
                    bank == "tqtest" or meta.get("premise") == "false",
                    x != e,
                    a,
                    b,
                    h,
                )
            )
        end = start + len(items)
        block = (
            {k: v[start:end] for k, v in pred.items()}
            if pred is not None
            else {
                k: np.ones(len(items))
                for k in (
                    "both",
                    "question",
                    "question2",
                    "e_only",
                    "x_only",
                    "one_token",
                )
            }
        )
        rows.extend(ar.bank_rows(m, bank, items, block))
    check(len(rows) == len(prompts) == 2598, "length")
    return rows


def check_archive():
    rows = []
    for m in ar.MODELS:
        train_arrays(m)
        rows.extend(scored(m, load(m)))
    return {
        name: {
            k: sum(q[k] for q in rows if q["bank"] in banks)
            for k in ("x", "E", "old", "B", "H")
        }
        for name, banks in (("english", ar.EN), ("translations", ar.XL))
    }


if args.check_archive:
    print(json.dumps(check_archive()))
    sys.exit(0)
import torch, math
from safetensors import safe_open
from transformers import AutoTokenizer, AutoConfig, AutoModel


sys.path.insert(0, str(p / "Iteration_01/code"))
from core.model_io import ModelBundle
from core.qa_prompt_das import render_prompt

torch.set_num_threads(4)
_ = torch.ones(8192).cos()


def load_cpu(m):
    sett = sf.check_settings(ctx, m)
    L = sett["le"]
    e = read(base / "directions.json")["models"][m]["E"][str(L)]
    assert sha(p / e["path"]) == e["sha256"]
    ref = torch.load(p / e["path"], weights_only=False, map_location="cpu")
    cfg = ref["identity"]["model_config"]
    path = Path(cfg["path"])
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    config = AutoConfig.from_pretrained(path, local_files_only=True).get_text_config()
    config.num_hidden_layers = L + 1
    if getattr(config, "layer_types", None):
        config.layer_types = config.layer_types[: L + 1]
    config._attn_implementation = "sdpa"
    dt = torch.bfloat16
    # Instantiate only the text backbone up to the measured layer. No output head.
    torch.set_default_dtype(dt)
    with torch.device("meta"):
        net = AutoModel.from_config(config)
    torch.set_default_dtype(torch.float32)
    K = read(path / "model.safetensors.index.json")["weight_map"]
    pre = next(
        k[: -len("embed_tokens.weight")] for k in K if k.endswith("embed_tokens.weight")
    )
    with torch.device("cpu"):

        if hasattr(net, "rotary_emb"):
            net.rotary_emb = type(net.rotary_emb)(config=config)
    net.norm = torch.nn.Identity()
    if hasattr(net.embed_tokens, "embed_scale"):
        net.embed_tokens.embed_scale = torch.tensor(
            math.sqrt(config.hidden_size), dtype=dt
        )
    st = {}
    for k in net.state_dict():
        key = pre + k
        if key not in K:
            raise RuntimeError(("missing", key))
        with safe_open(str(path / K[key]), framework="pt", device="cpu") as reader:
            w = reader.get_tensor(key)
            if w.dtype != dt and w.is_floating_point():
                w = w.to(dt)
            st[k] = w
    net.load_state_dict(st, strict=True, assign=True)
    net.eval()
    buff = [k for k, b in net.named_buffers() if b.is_meta]
    assert not buff, buff
    bundle = ModelBundle(net, tok, cfg)

    def ids(q):
        return render_prompt(
            bundle,
            ref["identity"]["prompt_systems"]["x"],
            "Question: {question}\nAnswer:",
            q,
        )["prefix_ids"]

    return net, ids, tok.pad_token_id


@torch.inference_mode()
def encode(net, pad, seqs):
    N = max(len(s) for s in seqs)
    tokens = torch.tensor([s + [pad] * (N - len(s)) for s in seqs])
    h = net(input_ids=tokens, use_cache=False, return_dict=True).last_hidden_state
    return h.float().numpy()


def hidden(m, prompts):
    # CPU replay with fixed token IDs. Truncate at the read layer, with no output head.
    net, ids, pad = load_cpu(m)
    a = read(r / m / "private/r08_token_ids.json")["splits"]["train"]
    sample = [
        (rd["read_train"][i]["question"], a["tok0"][i], a["tok1"][i])
        for i in (0, 60, 300)
    ]
    test = prompts + sample
    dtype = np.float32 if m == "gemma3-12b" else np.float16
    jobs = []
    for i, (text, xx, ee) in enumerate(test):
        prompt = ids(text)
        for j, z in enumerate((ee, xx)):
            if j == 1 and xx[:4] == ee[:4]:
                continue
            jobs.append((prompt + z[:4], i, j, len(prompt)))
    jobs.sort(key=lambda row: len(row[0]))
    store = {}
    for start in range(0, len(jobs), 16):
        batch = jobs[start : start + 16]
        h = encode(net, pad, [row[0] for row in batch])
        for pos, (seq, i, j, ql) in enumerate(batch):
            states = h[pos, np.minimum(np.arange(ql - 1, ql + 4), len(seq) - 1)]
            store[i, j] = np.stack([states[0], states[1], states[1:].mean(0)]).astype(
                dtype
            )
            check(np.isfinite(store[i, j]).all(), "bad hidden states")
    data = []
    for i, (_, x, e) in enumerate(test):
        z = store[i, 0]
        raw = z if x[:4] == e[:4] else store[i, 1]
        data.append(np.vstack([z, raw[1:]]))
    out = np.stack(data)
    return {
        key: out[:, i]
        for i, key in enumerate(("Q", "first1", "mean1", "first0", "mean0"))
    }


def main():
    if args.check_features:
        m = args.check_features
        tr = train_arrays(m)
        te = hidden(m, [])
        return {
            k: float(
                np.min(
                    (
                        reader.unit(tr[k + "_train"][[0, 60, 300]].astype(float))
                        * reader.unit(te[k].astype(float))
                    ).sum(1)
                )
            )
            for k in te
        }
    rows = []
    train = {}
    for m in ar.MODELS:
        prompts = load(m)
        pred, train[m] = reader.diagnostics(train_arrays(m), hidden(m, prompts))
        rows.extend(scored(m, prompts, pred))
    return ar.run(rows, train)


if __name__ == "__main__":
    print(json.dumps(main(), allow_nan=False))
