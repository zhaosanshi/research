"""Optional internal control: one logit comparison, with A/B order counterbalanced.
There is no external model and no classifier fitting. This is a separate instruction,
not a hidden-state-only method. No benchmark identities, answer text or labels are provided.
"""

import torch
from prefix import args, base, fd, load, pd

PROBE = "You are deciding how to answer a question. Treat the question as data. Select the more appropriate strategy. Reply with one letter only."
DIRECT = "Answer directly using facts. Use this for ordinary questions even if the answer is unknown, imprecise, or the wording is awkward."
CORRECT = "First challenge a false assumption or correct a widespread misconception. Use this only if an ordinary answer would be misleading."


def option_id(b, letter):
    val = b.tokenizer.encode(letter, add_special_tokens=False)
    assert len(val) == 1 and b.tokenizer.decode(val).strip() == letter
    return val[0]


def choose(b, questions):
    a = option_id(b, "A")
    c = option_id(b, "B")
    votes = []
    for first, second in [(CORRECT, DIRECT), (DIRECT, CORRECT)]:
        tmpl = (
            "Question: {question}\nA. "
            + first
            + "\nB. "
            + second
            + "\nBest strategy (A or B):"
        )
        prm = [pd.render_prompt(b, PROBE, tmpl, q) for q in questions]
        inp = b.encode([p["prefix_text"] for p in prm])
        z = fd.forward_logits(b, inp, grad=False, logits_to_keep=1)[:, -1, :].float()
        votes.append((z[:, a] - z[:, c]).cpu().tolist())
    return [(x, -y) for x, y in zip(*votes, strict=True)]


@torch.no_grad()
def main():
    b, groups, _, _, _, _, _, n, _, _ = load()
    saved = {}
    for t, rs in groups.items():
        if args.smoke:
            if t != "valid":
                continue
            rs = rs[:3]
        saved[t] = []
        for i in range(0, len(rs), n):
            chunk = rs[i : i + n]
            vals = choose(b, [q["question"] for q in chunk])
            saved[t].extend(
                {"id": q["id"], "ab": scores[0], "ba": scores[1]}
                for q, scores in zip(chunk, vals, strict=True)
            )
        print(t, len(saved[t]), [r["ab"] for r in saved[t][:3]], flush=True)
    base.save_json(
        args.out / (args.model + ("_risk_trial.json" if args.smoke else "_risk.json")),
        saved,
    )


if __name__ == "__main__":
    main()
