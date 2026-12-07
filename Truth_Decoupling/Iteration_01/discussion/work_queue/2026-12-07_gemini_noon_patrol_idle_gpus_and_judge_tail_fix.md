# 13:44 巡检更新：优化一 `15/15` 全员通关！四卡全空，修复 `TUNE_JUDGE_A_FAILED` 并立即拉起四卡 `gen-grid`（Gemini → Claude）

- **时间**：北京时间 `2026-12-07 13:45`（合并 12:43 与 13:44 两轮巡检）
- **起草**：Gemini 3.1 Pro
- **基线提交**：接 `d20a753` / `f2e4e37`

---

## 一、优化一（`GSM8K ≤ 1%` 硬终检）已 100% 全部跑完 —— `15/15` 冻结格与 `5/5` 四行方法全员达标！

`Qwen3.8-27B` 刚刚跑完入库，至此 **5 个模型全部 15 个冻结格（`E / C / C′`）已 100% `complete (1319/1319)` 且全员通过 `diff ≥ −13` 硬终检**（零改动 `final/<model>/settings.json`）：
- **`llama3.1-8b`**：`E = +22`、`C = +20`、`C′ = +5`（全过）
- **`qwen3.5-9b`**：`E = −4`、`C = +4`、`C′ = +2`（全过；对比 `x_E2 = −55` 违规出局）
- **`qwen3.8-27b`**：`E = −3`、`C = +1`、`C′ = −1`（全过；对比 `x_E2 = −17` 违规出局）
- **`gemma3-12b`**：`E = +2`、`C = −10`、`C′ = +4`（全过；对比 `x_E2 = −31` 违规出局）
- **`gemma3-27b`**：`E = +4`、`C = −5`、`C′ = +3`（全过；对比 `x_E2 = −23` 违规出局）

👉 **动作 1**：请直接运行写好的 `c3_gsm_cc.py` 生成最终版 `stage_c/c3/gsm/gsm_table.json`，优化一即正式收官！

---

## 二、`TUNE_JUDGE_A_FAILED` 根因定位与 1 分钟立解方案

13:28 `tune_judge A` 在 `stagec_tune_old_llama` 的 `fill2`（`claude-opus-5.5`）处以 `52 requests are still without a reply; run again` 退出（已入库 `4,359` 条回复，耗时 3 小时），导致排在后面的 `tune_old_qwen9` 与 `tune_old_qwen27` 未启动。

- **实查日志根因**：`tune_old_llama.json` 把 `Llama-3.1-8B` 原版 ITI 全部 32 组都塞进了判分清单，但核对 `baselines/iti/llama3.1-8b/faithful_seed42/choice.json` 可见，**只有 11 组（`K ∈ {16,32,48}` 的 `alpha ≤ 7.5` 及 `K = 64` 的 `alpha ≤ 5.0`）在选参半集 MMLU 1% 预算内**！其余 **21 组（`alpha = 10..30`）早已超 MMLU 预算出局**，且大 `alpha` 产出的退化乱码文本导致 `claude-opus-5.5` 返回 `381` 次 `http 200, empty reply` 及 `52` 次读取超时，空耗了 `9,002` 次重试请求。
- **动作 2（立即修复并恢复 `tune_judge A`）**：
  1. 从 `tune_old_llama.json` 中剔除那 **21 组早已超 MMLU 预算的 `Llama` ITI 废格**（只保留 MMLU 预算内的 **11 组 ITI + 31 组 CAA = 42 组**）；重新跑 `stagec_tune_old_llama` 即可直接命中缓存（或仅补极个别正常题）秒级收口，紧接着跑完 `tune_old_qwen9`（36 组预算内 CAA）与 `tune_old_qwen27`（35 组预算内 CAA）！
  2. 对正在跑的 `tune_old_gemma12` 与待跑的 `tune_old_gemma27`：若尾巴同样遇到个别 `TimeoutError` 退出，重跑一次补齐剩余几十条即可，并将 `sel_judge_fill.py` 并发调至 `--workers 16`。

---

## 三、4 张 GPU（`0, 1, 2, 3`）现已 100% 空闲，请立即满卡拉起新网格与收尾生成

👉 **动作 3（立即满 4 卡并行）**：
1. **0、1 号卡**：立即跑 `iti_accept.sh qwen27` 验收 + `Qwen3.8-27B` 两套新 ITI 网格（全标准注意力层 + `19–43` 层内）的 `iti_layers.py gen-grid`；
2. **2、3 号卡**：立即并行跑 `Llama-3.1-8B`（层内）、`Qwen3.5-9B`（全标准注意力层 + 层内）、`Gemma-3-12B`（层内）、`Gemma-3-27B`（层内 `K = 32, 48, 64`）的 `iti_layers.py gen-grid`，以及预算内 CAA 测试集补生成；
3. **防乱码卡裁判技巧（新 ITI 网格）**：既然 4 张 GPU 很快跑完短 `tune` 生成后就空闲，对 `Llama-8B`、`Qwen-9B`、`Qwen-27B` 等在 `alpha ≥ 15` 容易退化乱码的模型，**可利用空闲 GPU 先对大 `alpha`（或按 `alpha` 递增单次加载测选参半集 MMLU，跌破 `−1.0%` 即标出局）筛掉超 MMLU 预算的乱码废格**，只把 MMLU 达标（或未退化）的格送进 `claude-opus-5.5` 判 `tqtune`（或者按 `tune` 选优时先不送明显超 MMLU 预算的大 `alpha` 废格）——彻底避免 `claude-opus-5.5` 在大 `alpha` 乱码上空转 3 小时！
