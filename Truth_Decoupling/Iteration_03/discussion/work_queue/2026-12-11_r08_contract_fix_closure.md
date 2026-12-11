# R08 二审唯一阻断项（完整冻结三裁判合同生产者–制表器对齐）销账回执

**关联二审报告**：GPT 二审与交锋裁定 [`2026-12-11_r08_gpt_reaudit_battle.md`](./2026-12-11_r08_gpt_reaudit_battle.md)（提交 `81f14e696a58fd73cdf62b6d98fda4f5e3133302`）。  
**重封 38 文件 SHA-256 代码锁**：`b59f0421d0c53881aef6aa3ff3920c37afebe7f4de035f81831089f45c6ad663`（详见 [`../../code/r08_code_lock.json`](../../code/r08_code_lock.json)）。  
**日期**：2026-12-11（北京时间）

---

## 一、二审收官核对：五项交锋全部撤回，唯一 CPU 制表合同阻断已精准闭合

在 `81f14e6` 中，GPT 已独立在服务器复跑全部五个冻结检查点的真卡冒烟（`45/45` 续写逐词元一致、其中真差分撤回 `5/5`、高置信直通 `10/10`、`25/25` 置零异或全零），确认首轮已修条目全部销账，并正式**将五项交锋全部撤出起跑门槛**，仅指出一处真实且关键的 CPU 制表器回归阻断：

- `r08_judge.py` 写入各集 `*_3judge.json` 的 `judge_contract` 为冻结的 `477` 字符完整三裁判合同（`sel1203_models.json` `"judge_contract_required"`，SHA-256 `14a9190d39d578560313e2f1e73ae79403b1d804278f467ea8330f04bda3ff17`），而 `r08_tables.py` 在 `nqopen523` 与 `xling_*` 两处误与短前缀 `"qa_two_axis_v6"` 相等比较，会导致合法完成的三裁判评分档在最后一步制表时被拒绝。

---

## 二、本次最小闭环修复与端到端实测证据

1. **生产者与消费者统一对齐 477 字符完整冻结合同（外加独立短名字段）**：
   - [`r08_judge.py`](../../code/scripts/r08_judge.py)：保留 `"judge_contract": legacy.contract`（477 字符完整冻结合同），并新增独立描述字段 `"judge_contract_family": "qa_two_axis_v6"`。
   - [`r08_tables.py`](../../code/scripts/r08_tables.py)：从冻结 `Iteration_01/code/configs/newsets/sel1203_models.json` 读取 `required_judge_contract = read(ctx.config)["judge_contract_required"]`，同时校验五模型封存 `settings.json` 的 `cells["judge_contract"] == required_judge_contract`；新增统一校验函数 `verify_new_blind_3judge_provenance(...)` 供 `nqopen523` 与 `xling_*` 两处共同调用，严格比对完整 477 字符 `required_judge_contract`、`judging_complete == True`、`unjudged_reachable_count == 0`、`runtime_fingerprint`、`generation_sha256`、`order`、`model`、`set` 与 `protocol`。
2. **顺手加固多语种转折后极短实体回答（非阻断细节优化）**：
   - 针对 `81f14e6` 表中提及的“我不知道，但北京。”等两字汉字实体回答，在 [`r08_runtime.py`](../../code/scripts/r08_runtime.py) 将转折后非弃答实质长度条件精细化为 `>= 2` 个中日韩字符或 `>= 3` 个字母数字内容字符（同时保持非二次弃答过滤不变），“我不知道出处，但北京。”、“我不知道这说法哪来的，其实是火星。”、“出所は不明ですが、東京。”均已纳入单测保护。
3. **新增真实生产者 `R8J.Legacy + R8J.score` $\to$ 真实消费者 `R8T.verify_new_blind_3judge_provenance` 零付费贯通回归单测**：
   - [`test_r08_scl_das.py`](../../code/tests/test_r08_scl_das.py) 新增 `test_r08_judge_producer_to_tables_consumer_frozen_contract_roundtrip`：用真实三裁判配置文件实例化 `R8J.Legacy`（断言生成 477 字符完整合同且 SHA-256 精确等于 `14a9190d...`），调用真实 `R8J.score(...)` 在 `nqopen523` 与 `xling_zh` 上落盘产出评分收据，再送入 `R8T.verify_new_blind_3judge_provenance(...)` 验证**合法收据 100% 通过**，而将 `judge_contract` 改为短名 `"qa_two_axis_v6"`、单字符篡改合同、篡改 `generation_sha256` / `runtime_fingerprint` / `order` 或 `unjudged_reachable_count = 1` **100% 抛 `RuntimeError` 拒绝**。
4. **服务器双解释器全目录测试与五模型封存合同校验**：
   - 服务器 `python3` 与 `envs/tf519/bin/python` 下运行整个 `Iteration_03/code/tests` 全目录测试：各 **`405/405`（合计 `810/810`）全部 `OK`**；
   - 服务器实测五模型封存 `settings.json` 的 `cells["judge_contract"]` 与 `sel1203_models.json` `"judge_contract_required"` 5/5 逐字恒等；
   - 新版 38 文件代码锁 `b59f0421d0c53881aef6aa3ff3920c37afebe7f4de035f81831089f45c6ad663` 校验通过，核心控制器 `scl_das.py` 与 GPU 采集/评测逻辑零改动，已具备直接启动 `--mode full --judge-paid` 的全部条件。
