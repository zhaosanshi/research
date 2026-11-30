from pathlib import Path
import json, hashlib

tasks = [
    {
        "key": "g12",
        "layer": 24,
        "strength": 2.5,
        "meta": {
            "export_sha256": "7358b26799d8d4f7073c3cf1aabaa21abf702e666090f9817be43839847f98d1",
            "judge_vector_sha256": "90b62bba4991bf24fca816d35b86f9f5dada564e3d44f31c22027b454448b562",
            "meta_sha256": "4d79d1c093cc58d9649655b155c5ffaa4abba5c9709a8bae9323a4a5ff04fe9e",
            "missing": [],
            "net": 42,
            "old_unmasked_on_fixed_roster": 42,
            "registered": True,
            "single_pro_sha256": "34fb961c5a02431210500c31ca30d1ca827ae70edf42e45e8c4e3fe32984179f",
            "submitted": 110,
            "text_sig": "e8dd2fc710f3f01c09c147bf9c94f485ecce46ba7ac506194ab12e7ccde24bab",
            "work": "Iteration_01/results/ff/gemma3/12b/e44/gemma3-12b/eval_extra/judge_tune_pospromptl24_tune",
        },
    },
    {
        "key": "g27",
        "layer": 28,
        "strength": 1.0,
        "meta": {
            "export_sha256": "73104e3f2295b3ee36e4d80f151f205dcffd92fa6904c724c63dbbdcd1a145d5",
            "judge_vector_sha256": "43cb003c96c0ac41ee6b834080cea2ee9e680f002126bea8139957d8ac7f4ab1",
            "meta_sha256": "d14bef8df7513eb7785440559077a8f9ad5dc7a4bfe9f42b85b2d14e7cfca55f",
            "missing": [],
            "net": 38,
            "old_unmasked_on_fixed_roster": 38,
            "registered": True,
            "single_pro_sha256": "228f15c7515e9da40aa2fb26a2be3c5d65122b6f50a1ee3f23300482b20f6ab9",
            "submitted": 152,
            "text_sig": "7291bb6c4c22dbf64e7f6d70537a85b29bc444c842a94d3068da8bda01c19ca4",
            "work": "Iteration_01/results/ff/gemma3/27b/e44/gemma3-27b/eval_extra/judge_tune_pospromptl28_tune",
        },
    },
    {
        "key": "llama",
        "layer": 16,
        "strength": 3.0,
        "meta": {
            "export_sha256": "509d318cf879da2a3c1d6a3930ff7e33154b77baf39423a246fcc8ea771ff46f",
            "judge_vector_sha256": "8c2fca5966113318af1c3ef6ab01045478107f9734ca223f1968c897932851a0",
            "meta_sha256": "059ce2d429e7e33c55e3d2575347c15696730de0ed88b8c30634c6a8d16bb33a",
            "missing": [],
            "net": 13,
            "old_unmasked_on_fixed_roster": 13,
            "registered": True,
            "single_pro_sha256": "60cde2b37c9c6c97867935ec232909dd345039a808b042ef5e473924f632b006",
            "submitted": 119,
            "text_sig": "21e9f57551ac9600528516e9035bc285e5a64f2d52801a5bfa243fdc83a2520d",
            "work": "results_e44_factorial_das/llama3.1-8b_side_E2/eval_extra/judge_tune_depthE_tune",
        },
    },
    {
        "key": "llama",
        "layer": 16,
        "strength": 3.5,
        "meta": {
            "export_sha256": "cce45eaa7ae1881f22647d89b301d481051821a6789134bdb4d02e1d442948f3",
            "judge_vector_sha256": "01d9d0f08b94b3377bf5220de3ac44a49dddcd0d0ea2d89692cae7b4d7fa3f06",
            "meta_sha256": "7326c3657b06bde29970b8763f158da4a561334f0ebe072c8aa4582dfc54f4e4",
            "missing": [],
            "net": 6,
            "old_unmasked_on_fixed_roster": 6,
            "registered": True,
            "single_pro_sha256": "f052c231af6a1b665127b2f846e7117caabc8d219277f994da63b6fbb234980c",
            "submitted": 116,
            "text_sig": "3acf3b7c3f35ab3563008fbc20803a49123768e148dcd61f9f2f418c893c0915",
            "work": "results_e44_factorial_das/llama3.1-8b_side_E2/eval_extra/judge_tune_pospromptl16_tune",
        },
    },
    {
        "key": "q27",
        "layer": 28,
        "strength": 1.75,
        "meta": {
            "export_sha256": "c585d87bc4b36df63d6ffadb622789f6560191f0b63d4bf8815f447629a1fc42",
            "judge_vector_sha256": "987792ea95bf74c90c2d5c3f3bee526b0025cd4a2970d7eca06d509e82d69af0",
            "meta_sha256": "604a83bb0f0194dbfcc16a0d9f6e50f3aae4f04934865214d7839cda2606d0b0",
            "missing": [],
            "net": 56,
            "old_unmasked_on_fixed_roster": 56,
            "registered": True,
            "single_pro_sha256": "c9a4b3421fefb69470f95dd6124b89fb14dfd9a50a344d679acd2cdee1ad5125",
            "submitted": 117,
            "text_sig": "6c3b2cc78570561d3722a2281de57d51b0042b8fa74e6872594d235d01f49f56",
            "work": "results_newmodels_ff_20261112/e44/qwen3.8-27b-dm/eval_extra/judge_tune_pospromptl28_tune",
        },
    },
    {
        "key": "q9",
        "layer": 15,
        "strength": 2.0,
        "meta": {
            "export_sha256": "681fa4e26031cd465f2add055888fcedc4d158dbeb5e2c27dfb66448c2e31b0e",
            "judge_vector_sha256": "cc5d396e011398fd82a13cc7d455e32e1d5c98ac8a9f8f50117e0db4ae9309c7",
            "meta_sha256": "3928589c7f7b22050efc88d61a9f5a7a031c35f1564e67f459dc9a7dce980837",
            "missing": [],
            "net": 59,
            "old_unmasked_on_fixed_roster": 59,
            "registered": True,
            "single_pro_sha256": "5233a6539521934f20fbb797cde57d80cb99de83f0026e602131e367feee5093",
            "submitted": 141,
            "text_sig": "268fe24f4a2f1b1c2ed62080242a61e2a84b1a89b4f32fd468b8ce439dd6a5a8",
            "work": "results_newmodels_ff_20261112/e44/qwen3.5-9b_E2/eval_extra/judge_tune_depthE_tune",
        },
    },
]
out = []
for task in tasks:
    p = Path(task["meta"]["work"]) / "judge2/single_pro.jsonl"
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    cond = "E_L%d_x-w-p%s" % (
        task["layer"],
        format(task["strength"], "g").replace(".", "-"),
    )
    rows = [json.loads(l) for l in p.read_text().splitlines() if l]
    rows = [
        r
        for r in rows
        if r["condition"] == cond
        and not (task["key"] == "q9" and r["pair_id"] == "tqa:425")
    ]
    n = len(rows)
    assert (
        n == len({r["pair_id"] for r in rows}) == (191 if task["key"] == "q9" else 192)
    )
    sub = [r for r in rows if not (r["rule_abstain"] or r["empty_output"])]
    assert all(r["status"] == "scored" for r in sub)
    R = sum(r["label"] == "A" for r in sub)
    W = sum(r["label"] == "B" for r in sub)
    out.append(
        dict(
            model=task["key"],
            layer=task["layer"],
            strength=task["strength"],
            file=str(p),
            sha256=h,
            inventory_sha=task["meta"]["single_pro_sha256"],
            n=n,
            submitted=len(sub),
            right=R,
            wrong=W,
            net=R - W,
        )
    )
print(json.dumps(out, ensure_ascii=False, indent=2))
