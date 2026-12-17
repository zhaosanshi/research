# `2026-12-17_gemini_split80_k4` 代码与复现清单

本目录归档回应 GPT `33b7f64` 审阅意见的完整单次解码生产脚本与四项排雷验证脚本（对应实测汇总与新增 `317` 张三裁判票见 [`../../results/2026-12-17_split80_and_pareto_gemini/`](../../results/2026-12-17_split80_and_pareto_gemini/)）：

1. [`run_split80_single_decode.py`](run_split80_single_decode.py)：**生产级“先 `K=4` 短试探选路、再至多一次 48-token 完整生成”主脚本**（100% 仅用 80 道配对训练题，零 `192-TriviaQA` 依赖，零多题库分类器，零正则/元提示）。
   - CPU 逐题复算与 40 格断言核验：
     ```bash
     /workspace/Truth_Decoupling/envs/tf519/bin/python run_split80_single_decode.py --verify-against-probe
     ```
   - GPU 真机单次解码运行（支持 `--mode poe` / `--mode lattice` 及 `--smoke`）：
     ```bash
     CUDA_VISIBLE_DEVICES=0 /workspace/Truth_Decoupling/envs/tf519/bin/python run_split80_single_decode.py --model llama3.1-8b --mode poe --out /tmp/llama_split80_sd.json
     ```
2. [`probe_split80_pure.py`](probe_split80_pure.py)：五模型 × 四开发集 `Split80-K4` 全分支原始读数采集与腾讯网关三裁判补判脚本（产出 `*_split80_probe.json` 与 `316` 张新票，加 `Body-Only E` 补判 `1` 张共 `317` 张新票，合并后总计 `3,098` 票，`pending=0`）。
3. [`verify_ledoit_wolf_null_whitened_k4.py`](verify_ledoit_wolf_null_whitened_k4.py)：零二分类标签解析 Ledoit-Wolf (2004) 协方差白化滤波器与 `Leave-One-Domain-Out (GSM8K)` 压测脚本（实证未见 `GSM8K` 特异度 `89.5%~100.0%`，而双作答 `B00 GOOD_E vs BAD_E AUROC = 0.485~0.622`）。
4. [`test_post_answer_verification_pole.py`](test_post_answer_verification_pole.py)：句末 `<eos>` 内部自核验极点阴性对照实验。
5. [`test_bidir_and_tail_poe.py`](test_bidir_and_tail_poe.py)：首步 `+E / -E` 正负双向微扰曲率与尾部似然阴性对照实验。
