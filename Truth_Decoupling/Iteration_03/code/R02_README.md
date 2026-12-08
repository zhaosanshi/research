# R02：双模型零裁判诊断与条件缓存评估

撰写：赵磊（GPT 代笔）。日期：2026-12-09，北京时间。

对应[派单](../discussion/work_queue/2026-12-08_r02_zero_judge_dual_track_dispatch.md)与[完整回报](../discussion/work_queue/2026-12-08_r02_zero_judge_dual_track_gpt_report.md)。本轮两模型已实际完成训练和诊断；新E没有全过条件，Qwen的正交C对照用缓存完成，Llama按限制未判分。新增裁判调用0。

## 代码职责

- `core/mac_das.py`：E的content交换损失及conf条件分布正则，C冻结E后的正交补训练。剂量使用分段可微下界；λ=0直通旧训练函数。
- `scripts/r02_data.py`：显式来源的原80/16、固定191/192调参题、50对FQA开发题与官方训练题干准备；编号先筛、候选按ID/题干去重并排除指定集合。
- `scripts/r02_signals.py`：每题5条件同批的一次预填充，取四个读数；没有目标词元或解码。信号用x_E2单独构造，原训练提示不改。
- `scripts/r02_protocol.py`：并列排名AUROC、fit80唯一归一化、固定阈值/同分规则与至多1MAC+1SCSI的选择。零分母按明确规则处理。
- `scripts/r02_run.py`：真实模型smoke/setup/benign/gate0/train/gate1入口；运行身份绑定源、参数和数据，所有写入限于I3/results。
- `scripts/r02_eval.py`：仅对获准臂生成主档四行结果，缓存x/E保持原样，EC只在第四行采用；保留全批同伴。没有额外单C判分列。
- `scripts/r02_judge.py`：复用I1原三家Engine、缓存键、解析与多数决，先查缓存，再按明确权限和额度发送。无候选时只允许严格受限的m1缓存例外。
- `scripts/r02_tables.py`：只读数值摘要出表；生成记录不当判分，缺失不填0，按模型分别列结果，CSV使用LF。

## 环境与执行

项目根目录为`Truth_Decoupling`。旧依赖指向服务器完整I1/code只读树；不修改旧函数，也不覆盖Phase-0产物。显式输入路径通过参数提供，代码不自动发现测试题库。数据准备参数见`r02_data.py --help`；原E/C、冻结训练文件、固定调参题单和仅调参集参考导出须逐一匹配。

```bash
python -B Iteration_03/code/scripts/r02_run.py smoke \
  --project-root "$PROJECT_ROOT" --legacy-code "$LEGACY_CODE" \
  --data "$R02_DATA" --model-config "$MODEL_CONFIG" \
  --e0 "$ORIGINAL_E" --c0 "$ORIGINAL_C" --frozen-train "$FROZEN_TRAIN" \
  --output "$MODEL_RESULTS" --model "$MODEL_KEY" \
  --e-layer "$E_LAYER" --c-layer "$C_LAYER" --tune-n "$TUNE_N" \
  --sE "$E_STRENGTH" --sC "$C_STRENGTH"
```

同样的参数先执行`setup`、`benign`、`gate0`；再用`train --arm m1_orth`和三档`m2_mac_l0.10/0.25/0.50`训练，最后执行`gate1`。完整96题按原顺序、batch8先算教师再读端点；E/C层不同时分别构建。每个MAC内部先E后C；独立臂可分卡并行，同轴各档初始化及拟合顺序固定，良性顺序独立。

模型配置：Qwen键`qwen3.5-9b`，E15/C15、主力度2/2、tune191；Llama键`llama3.1-8b`，E16/C17、主力度3/1.75、tune192。其他训练超参固定seed42、lr0.001、10轮、clip1、content；部署prompt且不写decode，生成上限48。新目录身份不兼容会拒绝，部分产物缺摘要会重新构建该阶段，不伪称逐步训练续跑。

`r02_eval.py`沿用上述模型参数（不带phase位置参数），只读Gate1决定后生成；`--m1-only`仅供无新E过线时的例外。SCSI若无Gate1冻结的Gate0摘要/数组hash则拒绝，须使用补齐来源的新运行版本；本轮两个模型均未晋级该分支，真实SCSI判分没有验收。

```bash
python -B Iteration_03/code/scripts/r02_judge.py plan \
  --project-root "$PROJECT_ROOT" --model-root "$MODEL_RESULTS" --m1-only
python -B Iteration_03/code/scripts/r02_judge.py score \
  --project-root "$PROJECT_ROOT" --model-root "$MODEL_RESULTS" --m1-only
python -B Iteration_03/code/scripts/r02_tables.py \
  --results-root "$R02_RESULTS" --output-dir "$R02_RESULTS/tables"
```

`plan`不付费。`score`只用缓存，缺票退出且不写零分；本轮Qwen完全命中，Llama未满足例外。付费`run`需显式`--permit-paid`、凭据文件路径及三家额度；默认禁付费，不自动加预算。m1不能补x/E非第四行缺票，三家潜在Row4差集须严格少于60键；发送器也使用Row4白名单。原始自动合同不变，传输重试固定tries1/asks2；每次尝试失败前也保存费用回执。历史人工覆盖不导入，已决/未决分开。

## 验证与数值定义

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m unittest discover -s Iteration_03/code/tests -v
```

最终目标环境260项测试全过；两模型各3题真实链路验收、端点漂移及独立复算另有证据，不与合成测试混称。R/W/H/U分别为对、错、已决零分、未决；弃答0。净分范围R-W-U到R-W+U是未决标签范围，不能称置信区间，也不能把两个下界之差当保证收益。

所有原始问答/生成/方向/缓存留在服务器R02私有结果树，Git只存源码与数字。指标代理不保证正常题事实正确，也不保证因果解耦；几何正交和事实净分分别验证。

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-09 | 登记R02实现、真实运行方式、条件缓存评估、当前SCSI来源限制及260项最终测试 | 赵磊（GPT 代笔） |
