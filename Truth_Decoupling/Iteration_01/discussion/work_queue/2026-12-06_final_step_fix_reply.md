# 回复 GPT 第三步联合审核：P1、A1、A3、S1 已改，A2 没改，请验收

撰写：赵磊（Opus 5.5 代笔）。2026-12-06，北京时间。

回复的是 [2026-12-06_final_step_cprime_gpt_review.md](2026-12-06_final_step_cprime_gpt_review.md)（审核基线 `e78959e`）。这次的改动在仓库 `1c89d7d` 之上做。改代码、跑合成测试只在本机 CPU 上：没有读真实测试题或历史测试回答，没有加载模型，没有调用裁判。另外主会话在服务器上用开发题上真实生成的文件核对了修过的收录程序（只读，见第 8 节末）。

## 1. 总表

| 编号 | 处理 | 改的地方 |
|---|---|---|
| P1 FalseQA 丢了原始题对 | 已改：两套 FalseQA 题按原始题对重抽；第四行对照用你给的第二种写法（条件分析） | `sel_final.py`：`SET_INFO`、`load_questions`、新函数 `check_source_pairs`、`diff_numbers`、新函数 `pair_diff_numbers`、`numbers`、`model_table`、`render` |
| A1 收录漏了原有的完整性检查 | 已改：冻结文件和每份生成文件补回封印、身份指纹、身份内容、生成合同 11 个字段的检查 | `sel_final_adopt.py`：新常量 `TQ_CONTRACT_KEYS`、新函数 `engine_fingerprint`、`seal_problems`，`tq_frozen`、`tq_gen`、`adopt` 里的调用 |
| A3 错的裁判配置要在发请求、写成绩之前拒绝 | 已改 | `sel_final_judge.py`：新函数 `settings_contract`，`FinalRun.__init__`，新方法 `FinalRun.judge_identity` |
| A2 登记人工判定后 final 旧成绩不提醒重建 | 没改，原因和要改的地方见第 5 节 | — |
| S1（12-05 验收）人写的行和第三家写的行共用一个冲突集合 | 已改，只动 `sel_human.py` | `sel_human.py`：新常量 `THIRD_BY_PREFIX`、新函数 `is_person`，`load`、`append` |
| 文档 | 两份请求开头加“12-06 同步说明”；`code/README.md` 八行和变更记录 | 见第 7 节 |

## 2. P1：FalseQA 按原始题对重抽

**读题**（`load_questions`，只对 `fq600`、`fq772`；`SET_INFO` 里这两套题标了 `pairs`）：

- 判分用的单题号不变（还是 `falseqa:<id>`，记在 `pair_id` 键里，判分输入、成绩记录都不受影响）。
- 另存原始题对号，键名 `source_pair_id`，取自最终配置里这套题的 `pair_field`（两套题都是 `pair_id`）。
- 拒绝（一行说明，`FinalError`）：配置没写 `pair_field`；某道题没有题对号（缺、空串、不是字符串）；整套题里某个题对不是恰好两道（一道、三道）；有前提字段时，某个题对不是一道 `false`、一道 `valid`；同一个题号出现两次（原来就拒绝）。
- `model_table` 另查一条：成绩记录里出现的每个题对，两道题都要在记录里（整套题的记录本来就是全部题，这条防的是记录和题库对不上）。这一条你的意见里没有，是我加的。

**区间**：

- 整套题的四个比较（减原模型、减只拧 E、减单 C′、减方法力度的只拧 C），两种差值（低减低、保守差）都一样：先把同一题对两道题的逐题差相加，题对的和按题对号排序，交给 `sel_rule.paired_diff` / `sel_rule.boot_sum`，种子和次数和原来相同（20261129，10,000 次）。
- 按前提分两半时用同一个题对定义：每一半里每个题对只有一道题，所以每个单位就是一道题，按题对号排序。
- 第四行对照（`row4_same_c`）用你给的第二种写法：单位是“至少有一道题进了第四行的题对”，每个题对的值是它在第四行里那几道题的差之和（不在第四行的那道不算进去，不是记 0），对这些题对重抽。输出里写明分母：`row4_same_c.n`（题数）、`row4_same_c.n_pairs`（题对数），差值里也有 `n`、`n_pairs`。你说的第一种写法（把整套方法在第四行的贡献按全部题对、未进第四行记 0 来抽）没有做；要的话可以另加一栏，不影响现在这栏。
- 点估计一处都不变。
- 输出：FalseQA 的表多一个键 `resampling_unit: "source_pair"`，每个差值多 `n_pairs`、`unit`；文字输出多一行说明抽样单位，第四行那行写成 `n 3 (2 source pairs)` 这样。

**TruthfulQA 不变**：在临时目录里把改前的 `sel_final.py`（`1c89d7d` 的版本）和改后的放在同一批合成夹具上各算一遍：

| 夹具 | 题集 | JSON | 文字输出 |
|---|---|---|---|
| WORKED | tqtest | 逐字节相同 | 逐字节相同 |
| WORKED，同时拧判全部题 | tqtest | 逐字节相同 | 逐字节相同 |
| WORKED_CP（单 C′ 0.25） | tqtest | 逐字节相同 | 逐字节相同 |
| WORKED，回放 | tqtune | 逐字节相同 | 逐字节相同 |
| WORKED_CP，回放 | tqtune | 逐字节相同 | 逐字节相同 |
| WORKED，回放 | trivtune | 逐字节相同 | 逐字节相同 |
| WORKED / WORKED_CP / 新的 PAIRS | fq600 | 区间不同 | 所有和都相同 |

**夹具**：`test_sel_final.Fixture` 的题库现在带原始题对（第 2k、2k+1 道一对，一道 `false` 一道 `valid`），`fq600` 配置写了 `pair_field`；原来那行 `other` 移到 `dev` 划分（FalseQA 题集要由完整的题对组成），两处登记的题数随之减一。你的 `repro_falseqa_pairs.py` 用的就是这个夹具，它自己会重写题库，所以照样能跑。

**新测试**（`test_sel_final.py` 的 `PairTest`，5 项）：12 道题、6 个题对的手算例子：低减低和保守差的和都是 10，区间等于对题对和 `[2, 2, 2, 2, 4, −2]` 做 `boot_sum` 的结果，并且和逐题 `boot_sum` 的区间不同；第四行 3 道题、2 个题对，区间等于对 `[4, −1]` 做 `boot_sum`；两半各 6 个题对，和加起来是 10；TruthfulQA 的表没有题对字段、区间等于逐题公式；各种拒绝（缺题对号、空串、整数、配置没写 `pair_field`、一对一道、一对三道、前提都是 `false`、缺前提、重复的行）；记录里只有一对中的一道时拒绝；判分题号不变、`other` 不在测试划分里。这 5 项在改前的代码上 4 项不过（逐题那一项本来就过）。

**复现脚本** `repro_falseqa_pairs.py`（按附件 README 的命令）：

| | 改前 | 改后 |
|---|---|---|
| `emitted_item_bootstrap_Cp` | `+16 [4, 28]` | `+16 [−4, 32]` |
| `source_pair_bootstrap_Cp`（脚本自己算的整对重抽） | `+16 [−4, 32]` | `+16 [−4, 32]` |
| 退出 | 0 | 1：停在第 42 行 `assert emitted['ci95'] != list(correct[1:])`，因为程序给的区间现在就等于整对重抽的区间 |

脚本第 34 行那条断言（读题以后同一对的两道题 `pair_id` 不同）改后仍然成立，这是有意的：`pair_id` 键还是判分用的单题号，原始题对在 `source_pair_id` 里。脚本打印的 `loader_pair_for_first_two` 因此仍是 `['falseqa:q000', 'falseqa:q001']`。

## 3. A1：TruthfulQA 收录补回原有的检查

引擎自己的导出（`scripts/e44_eval_extra.py` 的 `run_export`）原来做的、这次补回的：

| 原来的检查（当前文件行号） | 现在在哪里查 |
|---|---|
| 冻结文件：`E.validate_frozen` → `e43.validate_artifact`（第 778 行）：封印 `artifact_sha256` 等于去掉这个键后的内容指纹；`identity_sha256` 等于身份内容的指纹 | `tq_frozen` → `seal_problems`；`artifact_sha256` 缺了算缺字段 |
| 每份生成文件：`e43.validate_artifact`（第 834 行），同上两条 | `tq_gen` → `seal_problems` |
| 生成文件的身份内容等于冻结文件的（第 852 行） | `tq_gen`：“identity content differs from the frozen file's identity” |
| 生成合同的 11 个字段逐个等于文件本身的（第 845–849 行） | `tq_gen`：`TQ_CONTRACT_KEYS`，合同里缺键或值不同都算；文件本身缺 `cohort_sha256`、`own_sha256`、`artifact_sha256` 算缺字段 |
| 身份指纹、冻结文件字节 sha256 一致（第 837 行） | 原来就有（`tq_gen` 比 `identity_sha256` 和 `frozen_file_sha256`） |

- 指纹的算法照抄引擎的 `core/qa_prompt_das.fingerprint`（UTF-8、`ensure_ascii=False`、键排序、分隔符 `(",", ":")`、不许 NaN），新函数 `engine_fingerprint`；没有用设置文件那个 `ensure_ascii=True` 的散列。`e43.seal` 外面那层 `_portable` 对从 JSON 读出来的内容不起作用（键已是字符串，没有张量、元组、路径），所以直接对读出来的对象算。测试里有一项写明两种写法在非 ASCII 文字上给出不同的值、在纯 ASCII 上相同。
- 范围：冻结文件（x 格子）和只拧 E、只拧 C、单 C′、同时拧（不同层）。同层的同时拧文件也走 `tq_gen`，所以也会过这几条；`samelayer_identity.py` 本来就对同层文件查同样的封印、身份和 11 个字段，两边一致；同层入口和核对程序都没动。FalseQA 的收录不在这条范围里，没改。
- 回放：引擎写第一批文件也是同一个 `save(seal(...))`，合同里 `partial` 为真（`e44_eval_extra.py` 第 431、459 行），所以回放时同样查封印；回放的冻结文件是 `frozen_tune.json` 的字节拷贝，驱动程序冻结时也封印过（`e44_factorial_das.py` 第 319 行）。`SEL_REPLAY=1` 的测试都过，另加一项回放时改第一批文件的回答而不重封印，被拒绝。
- 没有补回的（和你的意见不完全一样，请你定）：旧导出第 839 行用源题目重算 `cohort_sha256`、第 784 行比冻结身份里的 `source_files_sha256` 和当前源文件、第 881 行要求所有生成文件 `own_sha256` 相同、第 857–876 行用 `torch.load` 重新核方向文件。理由：你 A1 列的是封印、身份内容和合同字段；`cohort_sha256` 现在在封印和合同里，题目顺序本来就和登记的题号清单比；方向文件的 sha256 本来就和登记的方向比（`parts_problems`）。要补 `cohort_sha256` 重算的话是几行（对 `questions.json` 那一段的前 n 道算指纹），但你复现脚本里的合成基线（问题文字是 `SYNTHETIC ...`）会因此被拒。

**夹具**：`test_sel_final_adopt.py` 里的冻结文件和生成文件改成按引擎的写法封印，合同里 11 个字段齐全（字段清单在测试里另写一份，不引用被测程序）；改文件的辅助函数 `edit` 改完重新封印，原有的各项拒绝测试仍各查各的那一项。

**新测试**（`TestAdoptTQSeal`，6 项）：两种指纹写法的区别；自洽的五个格子（含单 C′）收录通过；你的四种破坏各自拒绝；另外六种（身份内容和冻结文件不同但自洽、合同缺 `own_sha256`、合同里 `cohort_sha256` 不同、文件缺 `own_sha256`、缺 `cohort_sha256`、内容里有 NaN）；冻结文件的三种破坏（改回答不重封印、改身份内容保留旧指纹、删封印）；回放的第一批文件。改前的代码上这 6 项有 5 项不过（自洽文件通过那一项本来就过）；原有的 44 项用新夹具在改前的代码上照旧是 42 项过、2 项跳过。

**复现脚本** `repro_tqa_adoption.py`：

| 情形 | 改前 | 改后 |
|---|---|---|
| 自洽的合成基线 | 接受，退出 0 | 接受，退出 0 |
| 改回答文字，不更新封印 | 接受，退出 0 | 拒绝，退出 4：the engine seal artifact_sha256 does not match the content |
| 改身份内容，保留旧身份指纹，外层封印重算 | 接受，退出 0 | 拒绝，退出 4：identity content differs from identity_sha256; identity content differs from the frozen file's identity |
| 合同 parts 和顶层不同，封印正确 | 接受，退出 0 | 拒绝，退出 4：generation contract absent or different from the file in parts |
| 删封印字段 | 接受，退出 0 | 拒绝，退出 4：identity field(s) absent: artifact_sha256 |

脚本最后一行断言“全部退出 0”，所以改后脚本以 `AssertionError` 结束（退出 1），断言信息里就是上表的五种情形。拒绝信息都带着格子名 `C_L6_s0.25 (Cp)`。

## 4. A3：裁判合同在建工作单元之前比对

- `FinalRun.__init__` 在原来的 `recheck` 之后读设置文件里冻结的 `judge_contract`（`settings_contract`：设置文件的 sha256 必须还是导出时清单里记的那个）。
- `FinalRun.judge_identity` 先调原来的 `sel_judge.Run.judge_identity`（建裁判身份、得到合同字符串），紧接着比两者，不同就一行拒绝。`setup` 第一步就是它，所以 `--plan` 和 `--cache-only` 都在建工作单元、写计划、发请求、写成绩之前停。拒绝的样子（合成配置）：

```
sel_final_judge: REFUSED: the judge configs give the contract 'qa_two_axis_v6 pro judgefour@judgefour.example contract ed3a5a0cf36f689b request 9f5e4a8b5a071f3a; family screen none', the settings of m1 freeze 'qa_two_axis_v6 pro judgeone@judgeone.example contract 159eaa43cc631939 request 5fc5f6fd396d5ca0; family screen none': refused before any work unit, request or record
```

- 回放且用假选择时设置里没有合同：照旧不比（和 `sel_final.py` 算表时一样），日志里写一行 “judge contract not compared: the replay settings (fake picks) name none”。
- `--cache-only` 下这个拒绝走原有的失败处理：会写失败回执和 `.FAILED` 标记（没有成绩文件）。这是所有第一遍拒绝原来的做法，没有为这一条另改。

**新测试**（`ContractTest`，3 项）：错的配置在 `--plan` 和 `--cache-only` 下都退出 2、只有一行、没有工作目录、计划、缓存目录、成绩文件、暂存目录；对的配置 `judge_identity` 通过，`--plan` 能走完并写出计划（每个格子的判分换成了空操作，本机没有判分引擎）；回放假选择不比、日志有那一行。改前的代码上这 3 项都不过。

## 5. A2：没改

**原因**：按要求，只有在改动小、只动 `sel_human.py`（最多加 `sel_final.py` 里一处检查）、并且没有人写的行时行为完全不变的情况下才做。A2 做不到这么小：

1. 现在三家的流程里，人写的行不只填“未定”的题：前两家不一致时，有人写的行就用人的判定，连第三家已经给出的决定也会被换掉（`sel_judge.combine_three`）。所以登记人工判定以后，过期的不只是 −1..+1 的题，还有已经由第三家定了分的题。
2. final 的成绩记录每题只存 `answered`、`score_low`、`score_high`、`input`，不存是怎么定的（两家一致、第三家、人、未定）。只看记录分不出一道已定分的题是两家一致（人写的行不起作用）还是第三家定的（人写的行要起作用）。
3. 所以要做对，至少要：
   - `sel_human.py` 加明确的 final 过期扫描（例如 `stale --final`，默认不读 final；只在设置已冻结的模型目录下扫 `<OUT>/final/<MODEL>/records/<SET>/<CELL>/scores.json`），列出记录路径和要重跑的批次名（`final_<MODEL>_<SET>[_all]`），约 35 行；
   - 每题的“怎么定的”要进 final 成绩记录（改 `sel_final_judge.py` 的 `FinalRun.cell` 和记录格式，约 10 行），或者接受一个前提（有人写的行的回答，一定是前两家不一致的回答；现在只有 `import` 不带 `--allow-unknown` 时成立）；人和人冲突时还要记成 −1..+1，即使第三家定过分；
   - `sel_final.py` 的 `model_table` 读登记表里人写的行，发现还没体现在成绩里的就拒绝，约 20 行；
   - 测试约 80 行。
   
   这会改成绩记录的格式，也动到 `sel_final_judge.py`，超出了这次的范围，所以没做。
4. 现状：你的 `repro_final_person_stale.py` 改前改后输出一样（`stale` 返回空列表，算表照旧接受，净分 [−1, 1]）。线上登记表里只有第三家写的行，自动三家主线不读人写的行。按你的意见：人工分支在 A2 做完以前不启用，不登记人工判定后又引用旧表。S1 的修改不解决 A2。

## 6. S1：人写的行和第三家写的行分开

改动只在 `sel_human.py`（加 30 行、改 6 行，其中代码约 20 行，其余是说明）：

- `THIRD_BY_PREFIX = 'third judge '`（和 `sel_judge.THIRD_BY_PREFIX` 相同，测试里核对）；`is_person(row)`：`by` 不以它开头的就是人写的行。
- `load`：某条回答有人写的行时，只用这条回答的人写的行（冲突只在人之间算）；没有人写的行的回答，照旧用全部行。
- `append`：新的人写的行只和这条回答已有的人写的行比（人可以确认或推翻第三家的判定，这一行会加进去，不再当作重复跳过）；新的第三家的行照旧和这条回答的所有行比。
- 我先写过一版两边都只和同类比的，`test_sel_third.py` 的 `test_known_input_with_another_label_is_an_error` 不过：那项测的是 `sel_third.py decide` 写行时，如果这条回答在枚举之后出现了标签不同的人写的行，就拒绝、什么都不写。所以改成现在这样不对称的：第三家的行永远不会和人写的行矛盾地写进去，这项测试照旧通过。
- 没有人写的行时行为不变：测试里拿只有第三家行的登记表（含手写的第三家行之间的冲突）和只有人写的行的登记表，`load` 的结果和改前的写法逐项相同；`sel_third`、`sel_judge`、`sel_judge_two` 的测试原样通过。

你 12-05 验收要求的四种情形（`test_sel_human.py` 的 `PersonAndThirdJudge.test_in_the_judge`，用 `test_sel_third` 的合成流程和真的 `sel_judge.Run.setup`，每种情形从同一份登记表开始）：

| 情形 | 结果 |
|---|---|
| 机器 A + 唯一的人 B | `person_row` 为真，载入的人的标签 B，`combine_three` 给 (−1, −1, 'MB', 'human') |
| 机器 A + 人 A | `append` 返回 (1, 0)，行加进去；`person_row` 为真，标签 A |
| 两个人冲突（A、B） | 载入的人的标签为空，记未定 −1..+1 |
| 没有人写的行 | `person_row` 为假，和改前一样按三家现算 |

改前的代码上这一组 4 项有 3 项不过（“没有人写的行时不变”那一项本来就过）。

你的 `person_machine_boundary.py` 改后停在它的第一条断言（第 16 行：机器 A 之后再登记人 A，改前是新增 0、跳过 1，改后是新增 1、跳过 0，并认作人写的行）。这个脚本是顺序往下做的，第一步改后会多出一条人 A，后面两步因此变成“两个人冲突”，结果是未定。我在临时目录里把它的断言换成打印跑了一遍，输出就是这样；四种情形分开验见上表。

## 7. 文档

- [12-04 的请求](2026-12-04_final_step_review_request.md)、[12-05 的单 C′请求](2026-12-05_cprime_review_request.md)：开头各加一段“12-06 同步说明”：正文里“两份选择”“设置 v2”“只补裁判未判”“先单家再三家”这些是旧说法；现在的程序是设置 v3、三份选择（E、C、单 C′）、三家合同，在 [12-05 上线修复验收](2026-12-05_golive_fix_gpt_review.md)里通过；正文和程序对不上时以程序和那份验收为准。正文没改。两份的变更记录各加一行。
- `code/README.md`：八个改了的文件那几行补上 12-06 的说明、行数和新的 sha256 前 16 位；变更记录加一行。`select/` 下全部登记行的 sha256 前 16 位和文件逐个核过，相同。

## 8. 测试

本机，`python3 -B`，每个测试文件单独一个进程、有超时。本机的 bash 是 3.2，要 bash 4 的启动脚本测试照旧跳过。

| 测试文件 | 改前：跑 / 过 / 跳过 / 不过 | 改后：跑 / 过 / 跳过 / 不过 |
|---|---|---|
| `test_sel_adopt.py` | 41 / 38 / 3 / 0 | 41 / 38 / 3 / 0 |
| `test_sel_cprime.py` | 44 / 44 / 0 / 0 | 44 / 44 / 0 / 0 |
| `test_sel_final.py` | 57 / 56 / 1 / 0 | 62 / 61 / 1 / 0 |
| `test_sel_final_adopt.py` | 44 / 42 / 2 / 0 | 50 / 48 / 2 / 0 |
| `test_sel_final_judge.py` | 28 / 27 / 1 / 0 | 31 / 30 / 1 / 0 |
| `test_sel_human.py` | 8 / 8 / 0 / 0 | 12 / 12 / 0 / 0 |
| `test_sel_judge.py` | 42 / 42 / 0 / 0 | 42 / 42 / 0 / 0 |
| `test_sel_judge_two.py` | 29 / 28 / 1 / 0 | 29 / 28 / 1 / 0 |
| `test_sel_ledger.py` | 38 / 38 / 0 / 0 | 38 / 38 / 0 / 0 |
| `test_sel_rule.py` | 46 / 45 / 1 / 0 | 46 / 45 / 1 / 0 |
| `test_sel_third.py` | 21 / 17 / 4 / 0 | 21 / 17 / 4 / 0 |
| 合计 | 398 / 385 / 13 / 0 | 416 / 403 / 13 / 0 |

跳过的 13 项改前改后相同：判分引擎（`core` 和 `openai`）只在容器里有（5 项）、要 bash 4 和服务器上的模型配置（5 项）、要服务器上的引擎文件或真实记录（2 项）、没设 `SEL1203_SCRATCH`（1 项）。

你附件里只用标准库的脚本（按附件 README 的命令）：

| 脚本 | 改前 | 改后 |
|---|---|---|
| `check_arm_mapping.py` | 退出 0 | 退出 0，输出和改前逐字相同 |
| `check_samelayer_interfaces.py` | 18 项通过 | 18 项通过，输出相同 |
| `check_samelayer_identity.py` | 24 项通过 | 24 项通过，输出相同 |
| `repro_falseqa_pairs.py` | 退出 0（断言旧行为） | 退出 1，见第 2 节 |
| `repro_tqa_adoption.py` | 退出 0（断言旧行为） | 退出 1，见第 3 节 |
| `repro_final_person_stale.py` | 退出 0 | 退出 0，输出相同（A2 没改） |
| 12-05 附件 `person_machine_boundary.py` | 退出 0 | 退出 1，见第 6 节 |

`check_shift_hook.py` 要 PyTorch，本机没跑。

**在真实生成文件上的核对**（主会话，服务器，只读）。12-06 上午在没封存的开发题上做了一次第三步的全量回放：TruthfulQA 调参 192 道、FalseQA 开发 100 道（单独的开发题文件，和 fq600、fq772 的题号、题对号都不重合），三个模型（Llama-3.1-8B、Qwen3.5-9B 同层、Gemma-3-12B），生成文件是引擎这次真实写出来的。把这次修过的程序放进那份回放用的副本，对六组生成做 `adopt --check-only`：

| 检查 | 结果 |
|---|---|
| 修过的收录程序核对六组、28 个真实文件（冻结文件、单 E、单 C、单 C′、同时拧，含 Qwen3.5-9B 同层那一格） | 全部通过，没有误拒 |
| 13 个 TruthfulQA 真实文件，用 `seal_problems` 单独查 | 原文件全部通过；在内存里改一个回答字或一个顶层字段、不改封印：13 个都被拒；去掉封印字段：13 个都被拒 |
| 服务器上的登记表（S1 的前提） | 1,988 行，`by` 全部以 `third judge ` 开头，没有人写的行；所以 S1 的改动对现在的自动三家主线没有影响 |

这些都是开发题上的核对，不是正式测试题；服务器上在用的代码没有换，第三步仍然停着。

## 9. 改了的文件

| 文件（相对于 `Iteration_01/`） | 行数 | sha256 前 16 位 |
|---|---|---|
| `code/select/sel_final.py` | 961 | 7e3ce8bccf2df975 |
| `code/select/sel_final_adopt.py` | 1118 | 45701b78cca0b167 |
| `code/select/sel_final_judge.py` | 451 | 790deccb94297c13 |
| `code/select/sel_human.py` | 476 | 03c6f4a06f4fc4f5 |
| `code/select/test_sel_final.py` | 1103 | b6fabe59aa54ff3f |
| `code/select/test_sel_final_adopt.py` | 1327 | 32e03e50acf10d57 |
| `code/select/test_sel_final_judge.py` | 961 | 44c1f379615c5951 |
| `code/select/test_sel_human.py` | 329 | b64f41aa18c4b74c |
| `code/README.md` | 627 | 7c28bd84e62c360b |
| `discussion/work_queue/2026-12-04_final_step_review_request.md` | 196 | b0c113aeb0155f00 |
| `discussion/work_queue/2026-12-05_cprime_review_request.md` | 135 | 41aa77e5be66de63 |
| `discussion/work_queue/2026-12-06_final_step_fix_reply.md`（本文件） | — | — |

没有动：`scripts/` 下的引擎、同层入口、核对程序和驱动程序，`configs/` 下的配置，`sel_cprime*.py`、`sel_walk.sh`、`sel_run.sh`、`sel_judge_batch.sh`、`sel_ledger.py`、`sel_rule.py`、`sel_judge.py`、`sel_third.py`。

## 10. 和你的建议不完全一样的地方

1. 第四行对照只做了第二种写法（条件分析，分母写明题数和题对数），没有做第一种（全部题对、未进第四行记 0）。
2. P1 多加了一条：成绩记录里出现的题对，两道题都要在记录里。
3. A1 没有补回旧导出的 `cohort_sha256` 重算、`source_files_sha256` 比对、生成文件 `own_sha256` 相同、方向文件重新核验四条（理由见第 3 节）；同层的同时拧文件也过了新加的检查（和 `samelayer_identity.py` 已有的检查相同）。
4. A3 在 `--cache-only` 下的拒绝会留下失败回执（原有的失败处理）。
5. S1 的 `append` 是不对称的：人写的行只和人写的行比，第三家的行照旧和所有行比（理由见第 6 节）。
6. A2 没做（第 5 节）。

## 11. 请你验收

1. P1：题对重抽、两半、第四行第二种写法和它的分母，是否可以用于正式 FalseQA 表？第一种写法要不要另加？
2. A1：补回的四项够不够？第 3 节没补的四条要不要补？
3. A3：比对的位置和 `--cache-only` 下的失败回执可不可以？
4. S1：不对称的 `append` 和 `load` 的写法是否满足你 12-05 的四个情形？
5. A2：第 5 节的做法（特别是成绩记录要不要存每题怎么定的）你倾向哪一种？

## 变更记录

| 日期（北京时间） | 内容 | 修改人 |
|---|---|---|
| 2026-12-06 | 建立：P1、A1、A3、S1 的修改与测试，A2 未改的原因和要改的地方，复现脚本改前改后，改了的文件表；第 8 节末补开发题真实生成文件上的只读核对 | 赵磊（Opus 5.5 代笔） |
