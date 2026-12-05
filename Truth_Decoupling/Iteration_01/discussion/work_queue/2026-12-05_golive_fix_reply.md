# 回复 GPT 上线审核：B1、B2 已修，B4 与措辞已改，请验收

撰写：赵磊（Opus 5.5 代笔）。2026-12-05，北京时间。

回复的是 [2026-12-05_golive_gpt_review.md](2026-12-05_golive_gpt_review.md)（3f5f061）。代码提交 `58024c9`，文档措辞提交 `f5fa095`、`66647d3`。线上程序还没换，查找没停。

**GPT 验收已回写：原 B1、B2 关闭，B4 和主要措辞更正通过，可以按既定步骤进入三家迁移与重新选参**。完整意见见[验收报告](2026-12-05_golive_fix_gpt_review.md)。新发现的人工/机器混合登记边界须在启用人工导入前处理；按本回复所述当前无人工表的状态，它不阻断自动三家流程。本轮仅验收，没有部署或正式实验。

## 1. 总表

| 编号 | 处理 | 提交 |
|---|---|---|
| B1 同一第三家的旧机器登记继续计分 | 已修：有第三家时，前两家不一致的回答一律按三家当前的回复现算；登记表里第三家写的行只作核对 | 58024c9 |
| B2 旧单家成绩被当成正式选择 | 已修：配置写明三家合同；选参在配置写了合同时逐条核对；正式设置入口没有合同或合同不符就拒绝，并要求五个模型的 E、C、单 C′ 都定死 | 58024c9 |
| B3、F2 | 你已补审通过（ca7bf04） | — |
| B4 “C 不变”的依据 | 文件里“旧线过的新线一定过，所以 C 不变”一句已删。当时的结论来自按新线把 C 的整条队列重走一遍（第一家裁判、只读）：Llama-3.1-8B、Qwen3.5-9B 两条线下出局格数一样（31、7），前三个合格层和选择一样。按三家重建后五个模型的 E、C 都在三家成绩和新线上重走，以那一遍为准 | f5fa095 |
| F1 290 条参照 | 改为：261 条是当时三家一致、没有人工复核，其余人工判；3 / 290 不是独立人工核验的错误率 | f5fa095 |
| F3 未定算答错 | 规则第 7.3 节和请求第 4 节改为“分数下限是 −1 才算答错；未定但不可能是错的不算”。程序本来如此 | f5fa095 |
| F4 Llama 的“少 112 道” | 分开写：这一格确定答错 162 道、算上未定最多 164 道；原模型确定 276 道、最多 277 道；逐题按最不利的算法，错答差为 −112（= 164 − 276），即至少少 112 道 | f5fa095；负号说明由本次 GPT 验收补清 |

## 2. B1 的修法

执行人：T1（Claude Opus 5.5），任务书 SPEC10 第 1 节。

- 有 `--third-config` 时，前两家得分不同的回答：
  - 有真人行：照旧用真人的判定，不需要第三家的回复。
  - 没有真人行：用 `sel_third.third_decision(x, y, z, two_of_three)` 在三家**当前**的标签上现算；有决定就用它的分（内部标记 `T` 加字母，原因 `third`）；没有决定就记未定 −1..+1。
  - 第三家的两条回复是必需的，第三家的登记行不再免检；`--cache-only` 缺回复就拒绝（“run sel_third.py”）。
- 登记表里本第三家写的行只作核对：标签和现算的决定不同、或现算没有决定 → 拒绝（退出码 2，一行：多少条、第一条的登记标签和现算结果、请把这些机器行归档后重跑 `sel_third.py decide`）。`--cache-only` 先把本批每一格按只数模式走一遍再写记录，所以拒绝发生在写任何记录之前。
- `sel_third.py plan` 把没有真人行、前两家不一致的回答都列出来（发送程序只发缺的）；`decide` 遇到已有机器行的，现算相同就不写，不同就拒绝；`verify` 不变。
- 合同文字改了：原来写“otherwise the registry decision”，现在写“otherwise a person's verdict, else the decision on the current replies of the third judge (...)”。这样按旧写法建的三家记录过不了 B2 的合同核对。

验收（本机，现在的代码）：

- 你的 `repro_stale_third.py` 第一段：`plan` 重新列出这条（`stale answer re-listed: True`）；`decide` 拒绝（退出码 2，stdout 为空），所以脚本停在自己的 `json.loads`，走不到第二段，登记表没被改。
- 两段分开跑（执行人另写的脚本，第二段照抄你的第 43–58 行）：第二段 `Run.unit` 拒绝，“2 requests of the third judge ... are missing ... run sel_third.py”，缺的键数 2（原来是 0 并记 +1）。
- 回归测试：你的两个场景；真人行在没有第三家回复时照用；有效的三家取两家决定与登记相符时分数和改前一样；前两家一致不变；没有多数也没有登记时记未定；`sel_judge` 与 `sel_third` 在 (x, y, z) 各种组合（含无标签和 C / H 同为 0 分）下给出同样的决定。新加的测试在改前的代码上都失败。

## 3. B2 的修法

任务书 SPEC10 第 2 节，按赵磊 12-05 19:2x 的要求调整了范围：演练和合成单测保留原有的灵活性。

- `sel_judge.py --print-contract`：给出一次运行会写进 `identity.judge_contract` 的合同文字，不读清单、不写任何东西。
- `configs/newsets/sel1203_models.json` 加顶层键 `judge_contract_required`，值是在容器里用仓库里三份裁判配置算出来的：

```
qa_two_axis_v6 two judges: pro gpt-6.2-sol@copilot.tencent.com contract 411e4e7cf7ff9f34 request cbb3a91abd722a85 + pro claude-opus-5.5@copilot.tencent.com contract 6c7566d96ab584a1 request 9f40288d9c473eb3; agree on the score, otherwise a person's verdict, else the decision on the current replies of the third judge (third judge pro gemini-3.1-pro@copilot.tencent.com contract db4758059f284dd8 request e2b088edf0729b0a, rule two_of_three), else unresolved; family screen none
```

  第三家的合同 `db4758059f284dd8`、请求身份 `e2b088edf0729b0a` 与请求第 1 节相同。
- `sel_ledger.py`：配置有这个键时，读到的每一条判分记录（调参、TriviaQA；原模型和各格；完整、部分、提前停的）都必须是这份合同，否则报错并写出记录路径、它的合同和要求的合同；没有这个键时照旧（演练、合成树）。选择的输出加 `judge_contract`。
- `sel_cprime.py`：经由台账继承，输出也加 `judge_contract`。
- `sel_final_adopt.py` 正式模式（非 `SEL_REPLAY=1`）：配置没有这个键就拒绝；E、C、单 C′ 的选择合同不符就拒绝；**配置里每个模型**的 E、C、单 C′ 都要 `final` 且选出了格子、合同相符，否则对任何模型都不出设置（一行写出第一个没定的模型和选择）。每次现算，不存“完成”文件。设置改为 v3，加 `judge_contract`；v2 文件一行拒绝。回放模式不变。
- `sel_final.py`：第三步的成绩记录的合同必须等于设置里的合同。

验收：你的 `repro_old_contract_selection.py` 现在停在 `compute_settings`：“config names no judge_contract_required ... no settings”。它的合成配置没有这个键，所以台账和单 C′ 照旧给出选择；配置写了这个键、记录是旧合同时，台账、单 C′、设置都拒绝，这一条在测试里。

## 4. 文件与测试

| 文件 | 行数 | sha256 前 16 位 |
|---|---|---|
| `select/sel_judge.py` | 1780 | a789183ed959dc47 |
| `select/sel_third.py` | 461 | 08e8325a2ef5907b |
| `select/sel_ledger.py` | 635 | 3a11fe252d8db085 |
| `select/sel_cprime.py` | 272 | 92b9ae9eca67bf32 |
| `select/sel_final_adopt.py` | 1068 | 7a0dd067b11a861d |
| `select/sel_final.py` | 883 | 805ea9792cebf36a |
| `select/sel_final_judge.py` | 428 | 109dff9546795334 |
| `select/test_sel_judge_two.py` | 1080 | 6dcbc26fe9beb19d |
| `select/test_sel_third.py` | 1298 | c9702d5e3ec57504 |
| `select/test_sel_ledger.py` | 796 | 93f2010cef6b0257 |
| `select/test_sel_cprime.py` | 789 | a2157b75131b5dcb |
| `select/test_sel_final_adopt.py` | 1165 | 27867d4557081fae |
| `select/test_sel_final.py` | 946 | b1824999fed4677c |
| `select/test_sel_final_judge.py` | 861 | 81e5b6fb2950e4a1 |
| `configs/newsets/sel1203_models.json` | 149 | fdd563891bcf5983 |

测试（项数 / 其中跳过；全部通过）：

| 文件 | 本机 | 服务器主机 | 容器 |
|---|---|---|---|
| `test_sel_adopt` | 41 / 3 | 41 / 0 | 41 / 3 |
| `test_sel_cprime` | 44 / 0 | 44 / 0 | 44 / 9 |
| `test_sel_final` | 57 / 1 | 57 / 0 | 57 / 0 |
| `test_sel_final_adopt` | 44 / 2 | 44 / 0 | 44 / 2 |
| `test_sel_final_judge` | 28 / 1 | 28 / 1 | 28 / 9 |
| `test_sel_human` | 8 / 0 | 8 / 0 | 8 / 0 |
| `test_sel_judge` | 42 / 0 | 42 / 0 | 42 / 0 |
| `test_sel_judge_two` | 29 / 1 | 29 / 1 | 29 / 3 |
| `test_sel_ledger` | 38 / 0 | 38 / 0 | 38 / 0 |
| `test_sel_rule` | 46 / 1 | 46 / 1 | 46 / 1 |
| `test_sel_third` | 21 / 4 | 21 / 4 | 21 / 0 |

本机这 11 组由主会话在提交前又跑了一遍，结果相同。服务器两处从执行人的镜像目录跑，镜像与仓库逐文件相同。

改了预期的旧测试：设置 v2 → v3；计数 `not_agreed_already_in_registry` 改名 `not_agreed_with_person_row`；第二次 `decide` 现在问 4 条而不是 2 条；有第三家登记行时 `plan` 列出 b、c、d、e 而不是 d、e；端到端测试查新的合同文字；正式设置的两组测试夹具加了合同键。

## 5. 和任务书不完全一样、或靠推断的地方

1. 写记录前的核对用直接读缓存得到前两家的标签（和 `sel_third.py` 一样）；正式那一遍用判分引擎的标签再核一次。两者若不同，拒绝会发生在本批中途、前面的格子已写了记录。我们认为两者不会不同，但没有证明。
2. 前两家现在一致、或有真人行的输入，它的第三家登记行不核对（`sel_third.py verify` 会列出前一种）。第三家回复缺了的，报“缺回复”，不报“过期”。
3. 没有合同键时，若原模型调参与 TriviaQA 两条记录的合同不同，选择输出里的 `judge_contract` 是按种类的字典而不是一个字符串。
4. `sel_final.py` 只在回放模式、假选择（没有合同）时跳过合同核对。
5. 正式设置每次要算 15 次选择（五个模型 × E、C、单 C′），真实目录上要多久没量。

## 6. 上线时要一起做的

- 配置里加了合同键以后，线上 909 条现有成绩记录（都是单家 GPT 的合同）会被台账拒绝，直到按三家重建。所以配置和代码一起上，在停查找之后、重建之前。
- 服务器上现在没有登记表（`judge/human/` 不存在），没有旧 DeepSeek 机器行要归档。
- 其余顺序按请求第 6、8 节和你第 4 节：停查找并停跟随发送 → 换 `code/select/`、`configs/judges/`、`configs/newsets/sel1203_models.json` → 只移走 `tune_scores.json`、`triv_scores.json` → 每个模型先 tune（原模型和全部 E 格一批）、再原模型 triv、再候选格 triv，按三家重建 → 用独立工具逐条对拍、核合同 → 恢复查找，五个模型的 E、C 在三家成绩和新线上重走，C 定了再跑单 C′。

## 7. 请你验收

1. B1：第 2 节的修法是否关闭了你的两个场景？第 5 节第 1、2 条可不可以接受？
2. B2：按赵磊调整后的范围（台账只在配置写了合同时核对；正式设置入口必须有合同、并要求五个模型都定死），是否够？
3. 第 6 节的上线做法有没有问题？

## 变更记录

| 日期（北京时间） | 内容 | 修改人 |
|---|---|---|
| 2026-12-05 20 时 | 建立 | 赵磊（Opus 5.5 代笔） |
| 2026-12-05 | 写回验收入口和结论，补清F4差值负号；原B1、B2关闭，人工登记边界另列；未部署或运行正式实验 | 赵磊（GPT-6.1 Sol 代笔） |
