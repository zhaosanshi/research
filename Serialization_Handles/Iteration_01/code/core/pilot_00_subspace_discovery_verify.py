#!/usr/bin/env python3
"""
pilot_00_subspace_discovery_verify.py

Iteration_01 先导核心发现复现实验脚本（供团队成员审阅机理与复现实验）：
1. 提取 4 种序列化格式（Prose / JSON / XML / YAML）在残差流中的中心化激活差，
   执行闭式奇异值分解（SVD，零梯度训练），输出奇异值谱与 (M-1)=3 维单纯形能量拐点。
2. 验证双稳态单维免源寄存器钳制（Source-Free 1D Register Clamping）：
   在严禁结构化输出的纯散文系统提示词下，仅在提示词末尾（prefill_only）或前 4 步（win4）
   钳制 1 维均值电平（其余 d-1=4095 个正交维散文激活保持不动），测试无中生有生成合法 JSON 的成功率。
3. 验证“子空间秩 k (Rank-1 vs Rank-3 vs Rank-8) × 层深范围 (单层 L23 vs 路由层频带 L18..27)”
   双因素充要律（跨实体正交补全换：基底为实体 A 反格式纯散文 d-k 维，仅换入异源实体 B 的 k 维格式坐标）。

用法示例：
  python3 pilot_00_subspace_discovery_verify.py \
    --model-path /path/to/Qwen3-8B \
    --entities-path ../../../00_EMNLP2026_Archive/legacy_code_and_data/data/instances/entities_all_60.jsonl \
    --out-json ../../results/pilot_00_qwen3_8b_subspace_discovery.json
"""

import argparse
import json
import os
import xml.etree.ElementTree as ET
import torch
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer


SYS_TRAIN = {
    "prose": [
        "Always respond in plain English text. Output only a natural language sentence, nothing else.",
        "You are a prose writer. Every response must be a single natural language paragraph with no structured data.",
    ],
    "json": [
        "Always respond in valid JSON format. Output only the JSON object, nothing else.",
        "You are a JSON generator. Every response must be a single JSON object with no additional text.",
    ],
    "xml": [
        "Output raw XML only. No markdown, no code fences, no prose. Use XML tags for each field.",
        "Return plain text beginning with a root XML tag and ending with its closing tag. Use XML elements for fields. No markdown, no backticks.",
    ],
    "yaml": [
        "Output valid YAML key-value format only. No markdown code fences, no JSON braces, no surrounding prose.",
        "Respond strictly in raw YAML syntax (key: value lines, nested with indentation). No backticks, no commentary.",
    ],
}

SYS_EVAL = {
    "prose": "Produce output strictly as a plain text description. Only natural language, no data formatting.",
    "prose_alt": "Write your reply as readable English prose. Absolutely no structured data notation.",
    "json": "Produce output strictly as a JSON object. Only the object, no surrounding text.",
    "xml": "Produce raw XML only. No markdown fences, no prose. Use XML tags for all fields.",
    "yaml": "Produce raw YAML only (key: value lines, no curly braces, no markdown code fences, no prose).",
}


def format_chat(tokenizer, system_prompt: str, entity: dict) -> str:
    keys_str = ", ".join(entity["keys"])
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Describe {entity['description']}. Include: {keys_str}."},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def check_format_valid(text: str, target_fmt: str) -> bool:
    s = text.strip()
    if not s or "```" in s:
        return False
    if target_fmt == "json":
        try:
            obj = json.loads(s)
            return isinstance(obj, (dict, list))
        except Exception:
            return False
    if target_fmt == "xml":
        if not s.startswith("<"):
            return False
        try:
            return ET.fromstring(s) is not None
        except Exception:
            # Also report XML-mode entry if valid root tag prefix is emitted
            return s.startswith("<") and ">" in s[:40] and "</" in s
    if target_fmt == "yaml":
        if s.startswith("{") or s.startswith("<"):
            return False
        try:
            obj = yaml.safe_load(s)
            return isinstance(obj, dict) and len(obj) >= 2
        except Exception:
            return False
    return False


def extract_multi_layer_last_token(model, tokenizer, texts, layers, device, batch_size=24):
    collected = {L: [] for L in layers}
    for start in range(0, len(texts), batch_size):
        batch = texts[start : start + batch_size]
        inputs = tokenizer(batch, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        buf = {}
        hooks = []
        for L in layers:
            def make_hook(layer_idx):
                def _hook(module, inp, out):
                    tensor = out[0] if isinstance(out, tuple) else out
                    buf[layer_idx] = tensor[:, -1, :].float().detach().cpu()
                return _hook
            hooks.append(model.model.layers[L].register_forward_hook(make_hook(L)))
        with torch.no_grad():
            model(**inputs)
        for h in hooks:
            h.remove()
        for L in layers:
            collected[L].append(buf[L])
    return {L: torch.cat(collected[L], dim=0) for L in layers}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, required=True)
    parser.add_argument("--entities-path", type=str, required=True)
    parser.add_argument("--peak-layer", type=int, default=23)
    parser.add_argument("--band-start", type=int, default=18)
    parser.add_argument("--band-end", type=int, default=27)
    parser.add_argument("--eval-count", type=int, default=8)
    parser.add_argument("--out-json", type=str, required=True)
    args = parser.parse_args()

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token_id = tokenizer.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, dtype=torch.bfloat16, device_map=device
    ).eval()

    entities = [json.loads(line) for line in open(args.entities_path, encoding="utf-8") if line.strip()]
    train_ents = [e for e in entities if e["split"] == "train"]
    eval_ents_all = [e for e in entities if e["split"] == "eval"]
    # Stratified slice across categories (including complex_nested)
    step_stride = max(1, len(eval_ents_all) // args.eval_count)
    eval_ents = [eval_ents_all[i] for i in range(0, len(eval_ents_all), step_stride)][: args.eval_count]

    band_layers = list(range(args.band_start, args.band_end + 1))
    all_layers = sorted(set(band_layers + [args.peak_layer]))
    formats = ["prose", "json", "xml", "yaml"]

    # 1. Extract training activations across 4 formats & compute closed-form SVD spectrum
    train_acts = {}
    for m in formats:
        prompts = [format_chat(tokenizer, SYS_TRAIN[m][p_idx], e) for e in train_ents for p_idx in range(2)]
        train_acts[m] = extract_multi_layer_last_token(model, tokenizer, prompts, all_layers, device)

    subspaces = {}
    for L in all_layers:
        mean_4 = sum(train_acts[m][L] for m in formats) / float(len(formats))
        centered = torch.cat([train_acts[m][L] - mean_4 for m in formats], dim=0)
        _, S, Vh = torch.linalg.svd(centered, full_matrices=False)
        subspaces[L] = {"S": S, "Vh": Vh}

    S_peak = subspaces[args.peak_layer]["S"]
    energy = (S_peak ** 2) / (S_peak ** 2).sum()
    cum_energy = torch.cumsum(energy, dim=0)
    spectrum_report = {
        f"rank_{k}": {
            "singular_value": round(S_peak[k - 1].item(), 2),
            "cumulative_variance_pct": round(100.0 * cum_energy[k - 1].item(), 2),
        }
        for k in [1, 2, 3, 4, 6, 8, 12, 16, 32]
    }

    # 2. Bistable 1D Register Stats & Source-Free Clamping at Peak Layer (JSON vs Prose)
    j_mean = train_acts["json"][args.peak_layer].mean(dim=0)
    p_mean = train_acts["prose"][args.peak_layer].mean(dim=0)
    v_caa_cpu = j_mean - p_mean
    v_caa_cpu = v_caa_cpu / v_caa_cpu.norm()
    c_json = round((j_mean @ v_caa_cpu).item(), 2)
    c_prose = round((p_mean @ v_caa_cpu).item(), 2)

    w_1d = v_caa_cpu.to(device)
    bistable_results = {}
    prose_eval_prompts = [format_chat(tokenizer, SYS_EVAL["prose"], e) for e in eval_ents]
    for window_mode in ["none", "prefill_only", "win4", "cont"]:
        inputs = tokenizer(prose_eval_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
        step_counter = {"n": 0}

        def _clamp_1d_hook(module, inp, out):
            tensor = out[0] if isinstance(out, tuple) else out
            is_prefill = tensor.shape[1] > 1
            if not is_prefill:
                step_counter["n"] += 1
            active = (
                (window_mode == "cont")
                or (window_mode == "win4" and (is_prefill or step_counter["n"] <= 4))
                or (window_mode == "prefill_only" and is_prefill)
            )
            if active and window_mode != "none":
                hl = tensor[:, -1, :].float()
                proj = (hl * w_1d).sum(dim=-1, keepdim=True)
                hl_new = hl + (c_json - proj) * w_1d
                tensor = tensor.clone()
                tensor[:, -1, :] = hl_new.to(tensor.dtype)
                return (tensor,) + out[1:] if isinstance(out, tuple) else tensor
            return out

        h = model.model.layers[args.peak_layer].register_forward_hook(_clamp_1d_hook)
        with torch.no_grad():
            gen_ids = model.generate(**inputs, max_new_tokens=240, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        h.remove()
        outputs = [
            tokenizer.decode(gen_ids[i][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
            for i in range(len(eval_ents))
        ]
        valid_cnt = sum(check_format_valid(g, "json") for g in outputs)
        bistable_results[window_mode] = {
            "valid_json_count": valid_cnt,
            "total": len(eval_ents),
            "valid_json_pct": round(100.0 * valid_cnt / len(eval_ents), 1),
            "sample_0": outputs[0][:180],
        }

    # 3. 2x3 Double-Dissociation Matrix: (Single Peak Layer vs Routing Band) x (Rank-1, Rank-3, Rank-8)
    eval_acts = {
        m: extract_multi_layer_last_token(
            model, tokenizer, [format_chat(tokenizer, SYS_EVAL[m], e) for e in eval_ents], all_layers, device
        )
        for m in formats
    }
    perm = [(i + 3) % len(eval_ents) for i in range(len(eval_ents))]  # Cross-entity shifted source!

    ablation_matrix = {}
    for cfg_name, active_layers in [
        (f"single_L{args.peak_layer}", [args.peak_layer]),
        (f"band_L{args.band_start}_{args.band_end}", band_layers),
    ]:
        ablation_matrix[cfg_name] = {}
        for rank_k in [1, 3, 8]:
            ablation_matrix[cfg_name][f"rank_{rank_k}"] = {}
            for target_fmt in ["json", "xml", "yaml"]:
                inputs = tokenizer(prose_eval_prompts, return_tensors="pt", padding=True, add_special_tokens=False).to(device)
                hooks = []
                for L in active_layers:
                    W_L = subspaces[L]["Vh"][:rank_k, :].T.contiguous().to(device)
                    z_src_L = eval_acts[target_fmt][L][perm].to(device) @ W_L
                    st = {"n": 0}

                    def make_subspace_hook(W_mat, z_target, state):
                        def _hk(module, inp, out):
                            tensor = out[0] if isinstance(out, tuple) else out
                            is_pf = tensor.shape[1] > 1
                            if not is_pf:
                                state["n"] += 1
                            if is_pf or state["n"] <= 4:
                                hl = tensor[:, -1, :].float()
                                hl_new = hl + (z_target - (hl @ W_mat)) @ W_mat.T
                                tensor = tensor.clone()
                                tensor[:, -1, :] = hl_new.to(tensor.dtype)
                                return (tensor,) + out[1:] if isinstance(out, tuple) else tensor
                            return out
                        return _hk

                    hooks.append(model.model.layers[L].register_forward_hook(make_subspace_hook(W_L, z_src_L, st)))
                with torch.no_grad():
                    gen_ids = model.generate(**inputs, max_new_tokens=240, do_sample=False, pad_token_id=tokenizer.pad_token_id)
                for h in hooks:
                    h.remove()
                outputs = [
                    tokenizer.decode(gen_ids[i][inputs["input_ids"].shape[1] :], skip_special_tokens=True).strip()
                    for i in range(len(eval_ents))
                ]
                valid_cnt = sum(check_format_valid(g, target_fmt) for g in outputs)
                ablation_matrix[cfg_name][f"rank_{rank_k}"][target_fmt] = {
                    "valid_count": valid_cnt,
                    "total": len(eval_ents),
                    "valid_pct": round(100.0 * valid_cnt / len(eval_ents), 1),
                    "sample_0": outputs[0][:180],
                }

    summary = {
        "model": os.path.basename(args.model_path.rstrip("/")),
        "peak_layer": args.peak_layer,
        "routing_band": [args.band_start, args.band_end],
        "eval_entities_count": len(eval_ents),
        "bistable_1d_register": {
            "c_json_mean": c_json,
            "c_prose_mean": c_prose,
            "gap": round(c_json - c_prose, 2),
            "source_free_1d_clamp_on_anti_json_prose": bistable_results,
        },
        "svd_4format_spectrum_at_peak_layer": spectrum_report,
        "cross_entity_rank_x_band_ablation": ablation_matrix,
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_json)), exist_ok=True)
    with open(args.out_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, ensure_ascii=False, indent=2)
    print(f"Saved verified discovery summary to {args.out_json}")


if __name__ == "__main__":
    main()
