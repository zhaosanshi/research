"""Compare both signs of the saved vector on the same ordinary training prompts, without changing any weights."""

import torch
from prefix import args, base, load


@torch.no_grad()
def main():
    import train_benign_null_e as tr

    b, _, cfg, ident, e, _, _, _, _, _ = load()
    n = 80 if not args.smoke else 3
    strength = cfg["e_strength"] * e["gap"]
    with tr.fp32_output_projection(b, enabled=True):
        fit, val = tr.build_benign_null_items(
            b, ident, n, 16 if not args.smoke else 1, ident["batch_size"]
        )
        stats = {}
        for label, rows in [("fit", fit), ("check", val)]:
            for sign in (1, -1):
                w = e["w"].to(b.device) * sign
                vals = []
                bs = ident["batch_size"]
                for i in range(0, len(rows), bs):
                    cut = rows[i : i + bs]
                    vals.append(
                        float(
                            tr.benign_batch_loss(b, e["layer"], cut, w, strength, False)
                        )
                        * len(cut)
                    )
                stats[label + ("_plus" if sign == 1 else "_minus")] = sum(vals) / len(
                    rows
                )
    print(stats, flush=True)
    if not args.smoke:
        base.save_json(args.out / (args.model + "_orientation.json"), stats)


if __name__ == "__main__":
    main()
