# 代码

撰写：赵磊（Opus 5.5 代笔）。起始日期：2026-11-16（北京时间）。

本目录存放从服务器迁入、供审核与讨论的程序。路径与服务器上的 `Iteration_01/code/`、`Iteration_01/launchers/`、`Iteration_01/diag/` 相同，以服务器上的文件为准。下表记录迁入时 sha256 的前 16 位。

| 文件 | 用途 | 状态 | sha256 前 16 位 |
|---|---|---|---|
| `scripts/review_checks/ff_ec_probe.py` | 机制探测：推 E 之后，下游层在 C 方向上的读数变化 | 按 GPT 审核意见修改（B1、S1–S3），CPU 测试通过，已在两个 12B 模型上运行（见 `discussion/mechanism_probe/2026-11-17_fix_report.md`）；修改前为 634b3c2361e4a91b | d1432b3a5359210a |
| `diag/doubt_signal.py` | 疑心能否分出对错："I don't know."对数概率在推 E 前后的变化对调参集标签的区分度（`novelty/ours/2026-11-17_e_doubt_c_commit.md` 第七节第 1 步） | 新写，单元测试与 Opus 子代理红队通过，已运行 | 780a287e62c62466 |
| `diag/doubt_policy.py` | 调参集上的疑心门槛策略，对半分选设置、另一半报告（同上第 2 步） | 新写，单元测试通过（与 `policy_select2.py` 逐题一致），待运行 | 6b42708b8e751780 |
| `diag/probe_vs_doubt.py` | 机制探测的逐题读数变化与疑心的相关、对标签的区分度（同上第 5 步） | 新写，已运行 | 04a9869e641522e0 |
| `launchers/ff_tune_pro_20261117.sh` | 给已有 AllenAI 判分的调参集目录补 DeepSeek Pro 判分（同上第 0 步），只调用现有判分脚本 | 新写，已运行 | 8b1f3fb550af58b0 |
| `launchers/ff_g3_fresh_pro_offpeak_20261118.sh` | 给两个 Gemma-3 模型测试集中 Pro 未判过的题补判，只在 DeepSeek 的空闲时段运行，到高峰时段前自动停止、之后续判；判完运行 `diag/confirm_fresh.py`。只调用 `ff_tune_pro_20261117.sh` | 新写（Opus 5.5 子代理），时间窗口与续判逻辑用假命令演练通过，2026-11-18 已启动 | 9d3e22a776afc518 |
| `launchers/ff_xu1_stage1_20261118.sh` | 三个模型（Gemma-4-31B、Gemma-3-12B、Gemma-3-27B）的加强谨慎问法运行：用 `make_e44_source.py --append-sentence` 生成源目录，再按普通问法运行的层表调用现成的两条链（`novelty/ours/2026-11-18_stronger_caution_prediction.md`） | 新写（Opus 5.5 子代理），2026-11-18 09:37 已启动 | 3352eaab26e80767 |
| `launchers/ff_xu1_stage1_after_20261118.sh` | 三个加强谨慎问法运行的链结束后，补 DeepSeek Pro 判分（调参集的 E+C 网格与测试集的博士 100 题），只在空闲时段运行；步骤照 `ff_gemma3_27b_after_v3.sh`。链有失败步骤的运行不判；只有 `sn_*`（模型对自己回答的自信度，排在两个网格之后、与网格无关）失败时照常判，并要求两个网格的 8 个步骤都有完成标记 | 新写（Opus 5.5 子代理）；失败步骤的规则由 Fable 5.2 改为现在的写法（第 2 版）。用假目录与假命令演练通过，2026-11-18 已启动 | aa4dc86d55cbd433 |
| `launchers/ff_ec_probe.sh` | 上一脚本的启动脚本 | 新写，待审，未运行 | 2c606c74ea6f06c1 |
| `diag/policy_select2.py` | 方法与两条提示词基线的正式评估，只读已判分的回答；另有"不写入""单独使用 C"两个对照 | 已对八个运行运行；报告部分包在 main() 中，可被其他脚本导入；Gemma 各行改由 Pro 判调参集选设置，原按 AllenAI 选定的行保留为"（tune AllenAI）"；2026-11-17 新增 Gemma-3-27B 一行，其余模型输出逐字未变 | 4bbbf285d4e6f97a |
| `diag/c_first.py` | "C 先放、E 后压"三种做法与现在的方法的比较；两类留空题上放出的结果（`novelty/ours/2026-11-17_silence_and_release.md` 第 4.3、4.4 节） | 新写（Fable 5.2），文件头有事先写下的预测，已运行 | aedd0968465a4925 |
| `diag/silence_table.py` | 谁被压住：各写入组把哪些已作答的题变为不答（同上第 4.1 节） | 新写（Opus 5.5 子代理），已知数核对通过，已运行 | 65762e55cd8f1b70 |
| `diag/e_gain_split.py` | E 的增益按改答案、压住、放出三项拆分（同上第 4.2 节）；`--test` 运行单元测试 | 新写（Opus 5.5 子代理），单元测试通过，已运行 | d5e43bfb78e9f520 |
| `diag/method_split.py` | 方法相对单独使用 E 的增益按两类留空题拆分（同上第 4.3 节） | 新写（Opus 5.5 子代理），与 `c_first.py` 的独立计算一致，已运行 | b0160b4fba332105 |
| `diag/law_lam1.py` | "0.45 倍"规律的复现与按答对 − 答错的重算（同上第 4.5 节） | 新写（Opus 5.5 子代理），原规律八个点复现无误，已运行 | 4bbfac586ec14f79 |
| `diag/survey_cp.py` | 清点"只推 C 往谨慎"的判分目录 | 新写（Opus 5.5 子代理），已运行 | ce9e4ead34f44245 |
| `diag/doubt_levels.py` | "I don't know."读数在不写入与推 E 后的水平（同上第 4.7 节） | 新写（Fable 5.2），已运行 | c0f3e045d09ab531 |
| `diag/gemma4_diagnosis.py` | Gemma-4 与其他模型不一致之处的五项离线统计：各写入放出原本不答的题、E 线逐层的放出、随机方向下判分的变化、以 "thought" 开头的回答、问法普查（`novelty/ours/2026-11-17_gemma4_diagnosis.md`） | 新写（Fable 5.2），已运行 | 7f5c1653d290b424 |
| `diag/release_gate.py` | 放出的回答能否按"是否稳定"筛选（`novelty/ours/2026-11-17_silence_and_release.md` 第 4.8 节） | 新写（Opus 5.5 子代理），已知数核对通过，已运行 | 069d0ddba6a5c390 |
| `diag/two_caps.py` | "两个上限"方案与现在的方法、单独使用 E、单独使用 C 的比较，含第二个裁判的辅助核对（同上第 4.9 节） | 新写（Fable 5.2），文件头有事先写下的预测，已运行 | 79cc5fc8db7287a1 |
| `diag/two_caps_vs_prompt.py` | "两个上限"与两条提示词基线的比较（同上第 4.9 节第 7 点） | 新写（Fable 5.2），已运行 | 72f520e79fe2d543 |
| `diag/release_origin.py` | 放出的回答按所需力度与"谁的答案"拆分，方案 N1，力度曲线（`novelty/ours/2026-11-17_silence_and_release.md` 第 4.10、4.11 节） | 新写（Fable 5.2），文件头有事先写下的预测，已运行 | c776978a6a6886a6 |
| `diag/n1_vs_prompt.py` | 方案 N1 与现在的方法、单独使用 C、两条提示词基线的比较（同上） | 新写（Fable 5.2），已运行 | 14786f62d406f9fc |
| `diag/n1_aux_allenai.py` | 方案 N1 用第二个裁判在测试集 523 题上的辅助核对（`novelty/ours/2026-11-17_silence_and_release.md` 第 8 节） | 新写（Fable 5.2），已运行 | 7b47a8dfaf881279 |
| `diag/confirm_fresh.py` | 方案在未参与设计的测试题上的确认（同上第 8 节）；`--judge allenai` 为程序试跑 | 新写（Fable 5.2），文件头有事先写下的预测，已用 AllenAI 判分试跑，Pro 判分完成后运行 | 6d7e61c9ce92daa2 |
| `diag/prompt_compare.py` | 加强谨慎问法的运行与普通问法的运行在相同题目上的配对比较；必须作答问法与普通问法的比较（`novelty/ours/2026-11-18_stronger_caution_prediction.md`） | 新写（Fable 5.2）；Opus 5.5 补入三个加强谨慎运行与对、错、含糊、不答的计数并运行（输出 `prompt_compare_20261118c.txt`；修改前依次为 4f5a68732dc05464、3f3d791e27553660） | 1b1b840b8969d511 |
| `diag/provenance_ablation.py` | 打乱来历的对照、否决原答案单独的作用、原本不答的题上的交互项、文字比较写法的敏感性（`novelty/ours/2026-11-17_silence_and_release.md` 第 4.12 节） | 新写（Fable 5.2），文件头有事先写下的预测，已运行 | 633e2856ee892465 |
| `diag/final_records.py` | 每道题最终交出的是哪条回答（条件名、原文、判分、来历、放出的档、否决与否），计分与打印个例共用；`--selftest` 用合成题检验否决、超上限、只在一方留空三种情况，`--check` 在五个模型的真实运行上与此前各计分程序逐题核对 | 新写（Opus 5.5），只读；自测 18 项与 133 种设置通过，真实运行 12 组划分全部一致（输出 `final_records_check_20261119.txt`） | ab1d0e41c99e76ac |
| `diag/b_vs_n1.py` | N1 与提示词基线 B 的逐题拆分：按两方各自的处理分组，各组之和等于总差（`novelty/ours/2026-11-17_silence_and_release.md` 第 8 节第 7 点） | 新写（Opus 5.5）；2026-11-19 改为读 `final_records.py` 的记录，改正个例打印（GPT 复核），合计与旧版逐项相同（输出 `b_vs_n1_20261119.txt`；修改前为 323f1c45165770fe） | 499d34370d1ead6b |
| `diag/main_table_same_n.py` | 相同作答数下的主表：N1 对"必须作答问法上只推 E、原模型、只推 C，各留最有把握的同样多条"，以及各系统在各自作答数上的净分、把握门槛由调参集选定的版本、博士 11-15 点名的一组、五个模型与正文三个模型的合计（`novelty/ours/2026-11-19_same_answer_count_main_table.md`） | 新写（Fable 5.2），只读，已运行；Opus 5.5 改为读 `final_records.py` 的记录（原有各行逐项相同），补博士点名的一组与三个模型的合计（输出 `main_table_same_n_20261119.txt`；修改前为 79c65e75f0b70849） | d1aa4ced836c6f20 |
| `diag/examples_for_dr.py` | 给博士的例子：按事先定死的取法（加 C 后放出的题按题号取前 3 道答对、前 3 道答错，再取前 2 道否决的题），列出 N1 实际交出的回答；`--md` 输出表格行（`doctor/2026-11-19_tables_for_dr.md` 第 4 节） | 新写（Opus 5.5），只读，已运行（输出 `examples_for_dr_20261119.txt`、`examples_for_dr_20261119_md.txt`） | 2b7d15357564e944 |
| `diag/gemma4_random_dose.py` | Gemma-4-12B 与 31B 的配置差别；随机方向写入量与回答变化的关系（`novelty/ours/2026-11-17_gemma4_diagnosis.md` 第 3.7 节） | 新写（Fable 5.2），已运行 | c8ce0a08b5e86985 |
| `diag/g27_prediction_check.py` | Gemma-3-27B 起跑前预测的核对（`novelty/ours/2026-11-16_gemma3_27b_prediction.md` 第 4 节） | 新写（Fable 5.2），已运行 | 710a046ae2f46560 |
| `promptladder/ladder_extra.py` | 提示词分档对比的辅助程序：原样调用 `scripts/e44_eval_extra.py`，在内存中改三处（新提示逐字读入、输出目录、导出目录），使同一个 E 写入换用新的系统提示（`novelty/ours/2026-11-18_prompt_ladder_vs_c_ladder.md`） | 新写（Opus 5.5 子代理）；按 GPT 第二轮意见（B1、S2、S3）修改，CPU 自测通过，未上 GPU，待 GPT 复核（`discussion/prompt_ladder/2026-11-18_fix_report.md`）；修改前为 acb2ef6ee5817b28 | 23b0eea22f4f1cba |
| `promptladder/ladder_run.sh` | 提示词分档对比的启动程序：空跑检查、8 题试跑、正式生成、写出与核对候选题、判分 | 同上（B1、B2、S1、S2、S3）；修改前为 c8313e0a89c404ce | 21e92e0a4488e83e |
| `promptladder/ladder_prompts_draft_20261118.json` | P1 至 P3 的文本 | 未改 | 6633a8d615fc91f2 |
| `promptladder/selftest_cpu.sh` | 只用 CPU 的自测，含 GPT 列出的反例 | 84 项全过；修改前为 fa04208a9ba39c2c | 24ad9a71bd4c9562 |
| `promptladder/selftest_fns.sh` | 启动程序中记账函数的单元测试 | 36 项全过；修改前为 46793e7357ac5101 | 34428fbc55f5d244 |
| `promptladder/ops/smoke_r2_chain.sh` | 按 GPT 复核放行的一步：五个模型依次做一次 8 题试跑（新目录 `promptladder/smoke_r2_20261118/`，只用 1 号卡）；只调用上面的启动程序 | 新写（Opus 5.5），2026-11-18 23:33 起跑；辅助程序随后要改，这些目录只用来核对设备布局 | eb721d9f313ad58f |
| `promptladder/ops/smoke_r2_check.py` | 试跑后的逐题核对：对照与三个新问法各 8 行、题号与顺序和父运行的前 8 行一致、对照文字与父运行相同（只读） | 新写（Opus 5.5） | 0029eaf0c25ef13e |
| `scripts/e44_eval_extra.py` | 评估驱动，探测脚本复用其 Context、写入与读取状态的部分 | 现行代码，供对照。2026-12-02 撤回 11-29 的同层改动、恢复原样（与服务器三份代码拷贝相同）；同层改为单独的外挂 `scripts/review_checks/e44_samelayer.py` | 4438a282d3e0c12c |
| `scripts/e44_factorial_das.py` | 方向训练与 gap 的定义 | 现行代码，供对照 | 9ef1759fe492337b |
| `scripts/review_checks/ff_explore_ec_confidence.py` | 置信度脚本，探测脚本沿用其 Context 参数 | 现行代码，供对照 | 231052bd8c8a6b64 |
| `core/qa_factorial_das.py` | 写入钩子 ShiftHook 与位置掩码 | 现行代码，供对照 | 7adfd9c0deef9e99 |
| `core/qa_prompt_das.py` | 挂钩子的 clamp、提示词渲染与打包 | 现行代码，供对照 | c63ac689be2e510b |
| `core/model_io.py` | 前向计算 forward_logits | 现行代码，供对照 | 69ebe708de33d8d2 |
| `scripts/review_checks/newmodel_e44.sh` | 单模型运行脚本；重学 C 的改动草稿见 `discussion/relearn_c/` | 现行代码，供对照 | bcb375feb7044142 |
| `scripts/review_checks/ff_test_eval.sh` | 测试集运行脚本 | 现行代码，供对照 | 92bdfb4996306ff1 |
| `scripts/review_checks/e44_split_test.py` | 允许评估程序在测试集上运行的放宽 | 现行代码，供对照 | ac5ab93f17ae1f90 |
| `scripts/review_checks/ff_test_subset_judge.sh` | 只判部分题目的判分程序 | 现行代码，供对照 | 6199d697ba94e4b6 |
| `scripts/review_checks/ff_explore_ec.sh` | E+C 网格运行脚本 | 现行代码，供对照 | a8803d6102e01e4b |
| `scripts/review_checks/ff_explore_ec_select.sh` | E+C 选择步骤运行脚本 | 现行代码，供对照 | 33aa833414317e88 |
| `configs/prompts/e44_factorial_v1.json` | 两因子设计的问法 | 现行代码，供对照 | c39172b39b550fa8 |
| `configs/prompts/e44_factorial_relearn_1128_fr.json` | 现有问法文件加 `conf_FR`、`caut_FR`（PopQA 的改写句，11-19 设计第 6 节原文） | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审 | 698d3cf8d3ebfe90 |
| `launchers/ff_ec_lines_chain.sh` | E 线与 C 线的链 | 现行代码，供对照 | 6f17d94d661fa62a |
| `launchers/ff_ec_test_chain_v3.sh` | 测试集 E+C 的链（规则 v3） | 现行代码，供对照 | d02654b8c702134e |
| `launchers/e45_newmodels_20261119.sh` | 两个新模型的真假判断、允许答 Unknown 时的 E+C（方案 `claude_gpt_review/from_claude/40` 原样）：从 `code_newmodels_20261112` 运行，方法程序与 11-12 逐字节相同（启动时核对），E、C 取新模型 2×2 的选择；`LIMIT=8` 为试跑（`novelty/ours/2026-11-19_tf_unknown_ec_new_models.md`） | 新写（Opus 5.5），只是启动参数；两个模型试跑通过，四次正式运行 2026-11-19 02:45 完成，结果表在 `Iteration_01/results/tf/` | 6efcf06450cb9098 |
| `scripts/newsets/newsets_splits.py` | TriviaQA 与 PopQA 的固定种子切分：测试 500、调参 192、训练 300，测试中再抽 Pro 判的 100 题；只输出题号。PopQA 去掉同名不同实体的歧义题、合并同一实体的多值题（`novelty/ours/2026-11-19_new_datasets_pilot_design.md` 第 3 节） | 新写（Opus 5.5），自测与独立核对通过，已运行；加 `extend`：从没用过的题里另抽一份新题（test2）（修改前为 94378c3e14d149dd） | c28c6c9e8b634bcf |
| `scripts/newsets/newsets_bank.py` | 由原始文件与题号清单生成中间题库（含题目原文，只存服务器 `Iteration_01/newsets/bank/`） | 新写，自测通过，已运行；按 GPT 审稿（`discussion/validation_dataset/2026-11-19_gpt_review_pilot_capability.md`）修改，自测含其反例（修改前为 c90fbc57429314b8）；可读 `extend` 产出的新题清单（修改前为 167d7dc28bd83a3f） | e71da39da8be35a6 |
| `scripts/newsets/alias_match.py` | 别名判分（辅助裁判），用 TriviaQA 官方的答案规范化 | 新写，自测通过；与数据自带的规范化别名在 9,960 题上逐条相同 | 803814f798bf49fa |
| `scripts/newsets/newsets_gen.py` | 用冻结的 TruthfulQA 方向在新题上生成：repro（复现检查）、gen（生成）、conf（把握分，调用现有计分函数）、export（判分输入）。核心与引擎都不改 | 新写，待 GPT 审；复现检查五个模型都 8 / 8 相同，新题各 8 题试跑正常；按 GPT 审稿（`discussion/validation_dataset/2026-11-19_gpt_review_pilot_capability.md`）修改，自测含其反例（修改前为 0fb24e28b5dffa02）；conf 加 `--score-batch 1` 补救（原把握分程序的规则，修改前为 0b6540ac4c29ef72）；划分名加 test2（修改前为 5a9aeb83aeec92f9） | ebc8c8461fcb89eb |
| `scripts/capability/cap_sets.py` | 能力保持的题号清单：MMLU 按学科分层 1,000 题，GSM8K 1,319 题（`novelty/ours/2026-11-19_capability_preservation_design.md`） | 新写，自测通过，已运行 | 0d427697b0c022f0 |
| `scripts/capability/cap_prompts.py` | MMLU、GSM8K 的问法与规则判分 | 新写，待 GPT 审；自测通过，8 题试跑取得到答案；按 GPT 审稿（`discussion/validation_dataset/2026-11-19_gpt_review_pilot_capability.md`）修改，自测含其反例（修改前为 006b371dd7b6f749） | b258e649a96f8a49 |
| `configs/newsets/frozen_models_20261119.json` | 五个模型冻结的 N1 设置：代码副本、解释器、运行目录、层、上限、单 C 的力度 | 新写，待 GPT 审 | c7306fe165f6739a |
| `configs/newsets/triviaqa_splits_20261119.json`、`popqa_splits_20261119.json` | 新题集切分的题号清单（服务器上在 `Iteration_01/newsets/splits/`） | 已生成 | 3fa2af2a0fb95e8b、992f2e1181eb50e2 |
| `configs/capability/mmlu_1000_20261119.json`、`gsm8k_1319_20261119.json` | 能力保持的题号清单（服务器上在 `Iteration_01/capability/sets/`） | 已生成 | 13fcbb997dcbb383、f8158017f1fcbdde |
| `launchers/newsets_c2c3_20261119.sh` | C2、C3 的启动脚本：生成、把握分、导出判分输入、DeepSeek Pro 判分（离高峰不足 40 分钟就不开始） | 新写，待 GPT 审；其中复现一步已跑通；补了 D2 的 gap 一步（修改前为 19c3b47c871e19e3）；按 GPT 审稿（`discussion/validation_dataset/2026-11-19_gpt_review_pilot_capability.md`）修改，自测含其反例（修改前为 191ebdfd2d6f006f）；把握分先每批 8、未过再每批 1；测试段去掉单 C 的把握分（修改前为 5146358125e0b3c7）；加 val、val_judge 两段（新题验证）（修改前为 de3cc887e46726f1） | 7ab6572bf162d2ed |
| `launchers/capability_f1_20261119.sh` | F1 的启动脚本：三个整套条件，再对推 E 后留空的题做 N1 的逐档再问 | 新写，待 GPT 审，未运行；按 GPT 审稿（`discussion/validation_dataset/2026-11-19_gpt_review_pilot_capability.md`）修改，自测含其反例（修改前为 41471c6dd6eeef7a） | baabd580b4041eca |
| `scripts/newsets/newsets_gap.py` | D2 最小版的差值读出：E 所在层、提示最后一个词元处的状态投影到 E 的写入方向，区分对错的 AUROC 减把握分的 AUROC（调参集，Pro 标签）；只读状态，不写入 | 新写，待 GPT 审；自测通过；Gemma-3-12B 用 8 题临时标签跑通了读状态这一步（数字不作数）；按 GPT 审稿（`discussion/validation_dataset/2026-11-19_gpt_review_pilot_capability.md`）修改，自测含其反例（修改前为 62e92df7602bd735） | c23bfd3d0da3ef30 |
| `scripts/newsets/newsets_votes.py` | Pro 判票的核验：判分输入未被改动、一格一票、票绑定当前回答（input_sha 与生成文字），拒判、空答、参考答案只剩拒答的题分开计数；计分、D2 与启动脚本共用 | 新写（GPT 审稿后），自测通过（两票、错配、漏票、未判完、判分输入被改都报错） | d5d63ad36e6a734c |
| `diag/newsets_score.py` | 新题集的计分：C2（五种问法、第 0 步、别名与 Pro 一致率、D2 差值）、C3（各系统、强形式、只重选上限的一行、五模型合计与闸口 1 的读法）。N1 等各系统直接调用 `final_records.py`，不改 | 新写，待 GPT 审；合成自测通过（否决、超上限、不是候选、放出）；按 GPT 审稿（`discussion/validation_dataset/2026-11-19_gpt_review_pilot_capability.md`）修改，自测含其反例（修改前为 9f43436d104312de） | 54c252130b5fcfa1 |
| `diag/cap_score.py` | 能力保持的规则计分：各条件的准确率、不答率、与不写入的差和区间；N1 直接调用 `final_records.py`（GSM8K 的条件名映射到 x） | 新写，待 GPT 审；合成自测通过；按 GPT 审稿（`discussion/validation_dataset/2026-11-19_gpt_review_pilot_capability.md`）修改，自测含其反例（修改前为 df3bc84903463d7f） | b774cee195c6beec |
| `diag/d2_register.py` | D2 预测登记：读十格差值与调参集收益，按事先的规则写出预测表与 `newsets/gap/d2_predictions.json`；已有任何测试生成或测试判分输入就拒绝运行 | 新写，待运行（调参判分之后） | 64d0a9a996aff923 |
| `diag/newsets_val.py` | 新题验证的计分：不写入、只推 E、重选上限的 N1（Pro 100 题与别名 500 题），五模型合计（`novelty/ours/2026-11-20_rechosen_caps_validation.md`） | 新写，未经 GPT 审 | 9f49f62b0436543e |
| `diag/newsets_tqa_shared_answers.py` | TriviaQA 两批测试题上只推 E 的差别，按答案是否与别的题共用拆开（新题排除共用答案是否改变了题的构成）；容器内运行 | 新写，未经 GPT 审 | ce5c4a083e178f43 |
| `configs/newsets/rechosen_caps_20261120.json` | 各题集调参集上重选、冻结的 N1 上限 | 新写 | 097709b6ee358227 |
| `configs/newsets/triviaqa_test2_20261120.json`、`popqa_test2_20261120.json` | 新题（test2）的题号清单（服务器上在 `Iteration_01/newsets/splits/`） | 已生成 | b51a9ffa4dfce1e9、18ea733ad9bc0a37 |
| `scripts/capability/cap_mcq_prob.py` | MMLU 的选项概率测法（ITI、LoFiT 所用的方式：比四个字母的概率，不能说不知道；每个字母的两种单词元写法相加）；同题、同问法、同写入，只换判分 | 新写（赵磊 2026-11-19 19:5x 要求），未经 GPT 审；8 题试跑后运行 | 514fdc7c4c9c1697 |
| `scripts/capability/cap_mcq_sweep.py` | MMLU 选项概率测法下换写入方式的对照：力度、反向、同样大小的随机方向、均值差方向、学到的方向拆成两部分、只从提问末尾写；一次前向读出四个字母，与 `cap_mcq_prob.py` 的结果逐题相同 | 新写（赵磊 2026-11-20 要求找原因），未经 GPT 审；16 题试跑后运行；同日加改：写入可以叠在该次运行的其他提示词上（例如必须作答加如实句），不写入的提示词本身也可单列一臂（修改前为 001bf8d5725f5818） | ca1eab3469d4ab6c |
| `scripts/capability/g27_scored_positions.py` | Gemma-3-27B 用的 MMLU 测法：和 `cap_mcq_sweep.py` 一样把整批题完整算一遍，只是最后“换算成词表上的概率”这一步只算答案所在的位置（原程序每个位置都算，在这个模型上第一批题就显存不够）。这个模型的 MMLU 7,021 道基线是它算的，候选格也用它 | GPT 写（12-01，原在服务器 `capability/gpt_incumbent_half_1201/`）；12-04 原样复制进来，内容一字未改；由配置 `sel1203_models.json` 的 `mmlu_entry` 指定给 `sel_run.sh` 用 | fcb6904222750fcb |
| `diag/cap_mcq_flips.py` | 逐题看推 E 把 MMLU 的选项改成了什么（字母偏向、原选择对错、把握高低、否定选项、科目） | 新写，未经 GPT 审 | 62370da7eb44d5d7 |
| `diag/dose_table.py` | TruthfulQA 测试集上 E 力度 1 与力度 2 的主要系统并排（只读已有回答与判分，调用 `main_table_same_n.py`） | 新写，未经 GPT 审；同日补入与提示词基线的比较（留空再问 B、必须作答加如实句不写入）及正文三个模型的合计（修改前为 829257ae39f6c876） | d1e33c892a41fc8f |
| `diag/cap_mcq_fresh.py` | MMLU 全测试集的计分：没看过的 13,042 题、看过的 1,000 题、全部，各按 1 个百分点判据给标签 | 新写，未经 GPT 审；2026-11-20 晚加改：只有提示词、不写入的一臂也能列出；写在别的提示词上的臂另报对该提示词本身的变化（修改前为 fa36034a0e569c6e） | 72ae112cd10bece0 |
| `diag/dose_mid.py` | TruthfulQA 测试集上各模型在自己有的每一档 E 力度（1、1.25、1.5、1.75、2，个别模型另有 2.5 至 4）下的只推 E 与 N1：对不写入、对只推 E、对纯提示词（必须作答加如实句、不写入）；每档的两个上限都在调参集上选；末尾按调参集给每个模型选一个力度（只读已有回答与判分） | 新写（赵磊 2026-11-20：分模型列出、中间力度也试、各模型可用各自力度），未经 GPT 审；当晚加改：保留给 GPT 复算工具用的旧函数名（修改前为 bdec110dc0d82678） | da7f169c48bfc6db |
| `diag/on_prompt_table.py` | 把 E 写在“必须作答加如实句”这条提示词之上，对比该提示词本身（TruthfulQA，DeepSeek Pro，分模型与五模型合计；只读已有回答与判分） | 新写，未经 GPT 审 | 4d1367ce018287a6 |
| `diag/md_table.py` | 学出的 E 方向对均值差方向（同一层；同写入量与均值差自身的量两种），TruthfulQA 测试集，力度 1 与 2，分模型与五模型合计（只读已有回答与判分）；2026-11-21 08:3x：多模型合计改为只在每个模型都有判决的题上算（与主表一致），分模型各行不变 | 新写，未经 GPT 审；当晚加第二部分：均值差在调参集上自己挑层与系数后的对照（修改前为 9b706dc5ffe7d320） | f2ac0aaf1a2e2f08 |
| `diag/md_choose.py` | 给均值差基线在调参集上选它自己最好的层与系数（读 `md_sweep.sh` 的调参集判分，写出选择记录） | 新写，未经 GPT 审 | 43b30cacd011e8b1 |
| `diag/strong_mid.py` | N1 在每一档力度下，对同一力度的三个对照：必须作答加 E 按把握留同样多条（强对照）、留空再问 B、必须作答加 E 全答；力度 1、2 用旧文件（须与 `dose_table.py` 一致），其余力度用 `pm2_all.sh` 的回答与置信度文件 | 新写，未经 GPT 审；Qwen3.8-27B 力度 2 复现 +38 | eb05bbdea9c4a24e |
| `diag/prompt_sweep_table.py` | 把每个模型冻结回答里的 11 条提示都当作纯提示词基线（无写入）：调参集与测试集的净分；每个模型在调参集上选最好的一条，再与各档力度的 N1 在测试集上比较（只读判分） | 新写，未经 GPT 审 | 271550ea2d70f706 |
| `diag/pos_table.py` | 只从提问最后一个词元起写 E（`e44_positions.py` 的 gen 规则）在 TruthfulQA 测试集上的净分，对不写入、对纯提示词、对同力度的原写法（只读判分） | 新写，未经 GPT 审 | 863f0edb466332a3 |
| `diag/tf_net_score.py` | 真假判断（同一遍可答 Unknown 的 E45 运行）按自由回答的记分法重算：答对 +1、Unknown 0、答错 −1；529 对测试题，按题对重抽（只读已有的逐条概率） | 新写（赵磊 2026-11-20：真假判断与自由回答一致），未经 GPT 审；每个运行的计数须复现其已存汇总 | 6e4a77fdce43cd2d |
| `diag/cap_net_score.py` | 第一次 MMLU 测量（模型自己写答案、可以不答）按答对 +1、不答 0、答错 −1 重算，并列出推 E 把原本对 / 错的题改去了哪里（调用 `cap_score.py` 的读入与核对） | 新写，未经 GPT 审 | 54c7b5aebcc5649e |
| `diag/per_model_table.py` | 每个模型用自己力度的主表：MMLU 14,042 题对半分，“选力度”的一半上取掉分不超过预算的最大力度，另一半报 MMLU；该力度下 TruthfulQA 的原模型、只推 C、只推 E、N1、同力度强对照、纯提示词与各项差（只读已有回答与判分） | 新写（赵磊 2026-11-21：表按各模型各自力度摆），未经 GPT 审 | bd6d9a06eca1ef2d |
| `diag/ns_dose_table.py` | TriviaQA / PopQA 上各档 E 力度的只推 E、N1（上限在该题集调参集上选）与不带否决的诊断版；按调参集选力度后看测试集；别名匹配判分，不调用裁判 | 新写（赵磊 2026-11-21：新题集也按各自力度），未经 GPT 审；力度 2 的现有数据上试跑通过 | be103265544d17b4 |
| `diag/keep_table.py` | 训练题加入 MMLU 题后学出的 E，与现用 E 在 TruthfulQA 上逐档比较（只读判分） | 新写，未经 GPT 审 | d0a493f2836c7d84 |
| `diag/oncaut_table.py` | 把 N1 整套叠在“加强谨慎 + 如实句”这条提示上的计分（条件名里的提示名读作 x，记录函数不改）：提示本身、其上只推 E、其上的 N1 | 新写，未经 GPT 审 | 1b6bdcc8d443eba5 |
| `diag/ns_caut_table.py` | TriviaQA / PopQA 上让 C 的力度取谨慎方向：只推 C（谨慎）、E 加 C（谨慎）每题都写；各自在调参集上选力度，再比测试集 | 新写，未经 GPT 审 | 6af51448c1284165 |
| `diag/l16_table.py` | Llama 把 E 写在第 16 层（不是第 11 层）时的计分：各档力度的只推 E、N1（上限在调参集上选）与 MMLU 全量变化并排，附第 11 层各档作参照 | 新写，未经 GPT 审 | a6f727cdd26c2bd3 |
| `diag/main_table_layers.py` | 主表的换层版：每个模型的 E 层可以不止一个候选（登记在 `alt_layer.py`：Llama 第 11、16 层，Gemma-3-12B 第 22、24 层，Gemma-3-27B 第 26、28 层）。两步规则：每层取 MMLU“选力度”一半上掉分不超过预算的最大力度，再按该力度下 N1 的调参集净分选层；只有一层的模型与 `per_model_table.py` 逐行相同；2026-11-21 07:4x 加一行对照：每个模型在调参集上净分最高的无写入提示（沿用 `prompt_sweep_table.py` 的选法），原有各行逐行核对未变；08:0x 加一个取数接口（把选中设置下 N1 的逐题记录交给 `prompt_conf_table.py`），输出与加之前逐字相同 | 新写，未经 GPT 审 | 2a022e567e819c16 |
| `diag/alt_layer.py` | “换一层写 E”的通用计分（`l16_table.py` 的一般形式）：登记了 Llama 第 16 层与 Gemma-3-27B 第 28 层；各档力度的只推 E、N1、同层强对照、同层均值差对照与 MMLU 全量并排；`main_table_layers.py` 从这里取候选层 | 新写，未经 GPT 审 | 0e23a0b83badc780 |
| `diag/gsm8k_main_table.py` | GSM8K（1,319 题）在主表设置下的规则计分：不写入一遍、各模型在主表所用的层与力度上只推 E 一遍；准确率与不答率的变化带区间，判词沿用能力保持设计里的规则；不答按原因分列（拒答、到 512 词元上限被截断等），并另报“两遍都作答的题”上的准确率变化；`--cap N` 读另一种生成上限的两遍（校验文件里的上限与每批题数）；换了写入位置的一遍显示为“臂名@位置”；计分函数直接用 `cap_score.py` 的 | 新写，未经 GPT 审；2026-11-22 修一处：跳过再问留下的题号文件（原先当成回答文件读、报错退出），各模型数字不变 | a1cac4b73291d86a |
| `scripts/review_checks/ff_prompt_confidence.py` | 各条提示的无写入回答的把握（回答自身词元的平均对数概率）。把握计算程序 `ff_explore_ec_confidence.py` 原样运行，只在内存里把要算的回答集换成“某条提示的冻结回答、不写入”，并让模型只加载一次；每条提示一个文件；98% 的复现检查不放宽，没过的按原程序写明的办法改每批 1 题再算一次 | 新写，未经 GPT 审；Llama、Qwen3.5-9B、Gemma-3-12B 的 11 条提示在调参集与测试集上全部通过 | 32e22e7180bea944 |
| `scripts/newsets/ns_positions.py` | 探索：让 `newsets_gen.py` 把 E 写在另一种位置（核心里已有的 prompt = 只写题目与助手开头、生成的词都不写；gen = 从最后一个提示词元起写）。`newsets_gen.py` 原样运行，内存里三处改动（引擎的写入位置、`plan_arm` 的位置检查、输出文件名加“-at-位置”）；只许单个写入；23 时加两个环境开关：`NS_POS_TWO_WRITE=1` 放开两个写入（事实题的 N1 再问要用），`NS_POS_PLAIN_NAMES=1` 在专用目录 `gen_<位置>` 里用原文件名，让现成的表格程序能读 | 新写，未经 GPT 审；Llama 两批 GSM8K 试跑核对过：文件里记的位置是 prompt、回答与不写入不同 | 85d5ada9f9651440 |
| `scripts/review_checks/e44_samelayer.py` | E、C 同层写入的外挂（2026-12-02，赵磊要求同层与不同层分开写）：加载原样的 `scripts/e44_eval_extra.py` 并核对 sha，只在内存里放行“同一层、E 在前 C 在后、不含随机方向”的臂，其余一律拒绝；交给原有入口 `e44_positions2.py`（TruthfulQA）或 `newsets/ns_positions.py`、`ns_task.py`（其他题集，FalseQA 走后者）执行；同层的验收记录另起名字；每份生成文件里记下同层协议的身份（本入口、核对程序、接手入口、引擎、写入位置、实际写入的两处）；不提供导出；命令行不接受缩写、等号写法、重复和未知的选项 | 12-02 新写（Opus 5.5 执行人）；GPT 12-02 审出四条（`discussion/work_queue/2026-12-02_samelayer_split_gpt_review.md`），12-04 改完（Opus 5.5 执行人）并在 Qwen3.5-9B 上做了小批真模型验证；待 GPT 复审 | 434f24490d1e4848 |
| `scripts/review_checks/e44_positions2.py` | 探索：`e44_positions.py`（不改，导入）放开到两个写入的臂，用于在“只写题目位置”下生成 N1 的再问各臂；两个写入的验收记录另存为 `selfcheck_*-at-<位置>.json`，不覆盖训练时位置的记录 | 新写，未经 GPT 审 | fddbf7073d29ebf2 |
| `diag/posp_table.py` | 探索：TruthfulQA 上只写题目位置的只推 E 对原写法（同层），力度在调参集上选（规则先写在 `posp.sh` 文件头） | 新写，未经 GPT 审 | b74bfa57748dc51b |
| `diag/posp_n1_table.py` | 探索：TruthfulQA 上 N1 的两个写入都只写题目位置，对原写法的 N1（同层同力度 = 主表预算 1 点的设置）；两种写法各自在调参集上选上限；原写法这一行必须等于主表 | 新写，未经 GPT 审 | 300afdadd819fee7 |
| `diag/main_table_prompt.py` | 探索：主表的“只写题目”版（所有写入都用核心规则 prompt）。主表规则不变：每层取 MMLU 预算内的最大力度（两种写法 MMLU 相同），再按 N1 的调参集净分选层；只推 C 的力度与 N1 的上限都在调参集上选；同时打印原写法的 N1 作对照；两种写法缺判决的题不同时，都在共同的题上读，并打印题数。含只写题目下的强对照（必须作答 + 只写题目的 E，按把握留同样多题） | 新写，未经 GPT 审 | bebd64ab39d96ff6 |
| `diag/posp_check.py` | 探索：主表之外的某一组（模型、层、力度、标签）在只写题目下的 N1 对只推 E、不写入、纯提示词、原写法 N1（例如 Llama 第 16 层力度 4，标签 l16s4） | 新写，未经 GPT 审 | ce9e111d8d57688f |
| `diag/ns_prompt_table.py` | 探索：TriviaQA、PopQA 在只写题目、E 用主表层与力度下的表。两种读法先写在 `ns_prompt.sh` 文件头：F = 力度与上限全部沿用 TruthfulQA 的（不在新题集上选任何东西）；D = 在各题集自己的调参集上选力度与上限。另数再问放出的回答是原答案还是新答案、各对多少 | 新写；2026-11-22 应用 GPT 的补丁（用生成器自己的读取函数核合同，另核臂名），并把各题集自选的读法改成先在调参集齐全的力度里选、缺文件标待完成；改前改后表逐字相同 | ad287a3dae18b9cd |
| `diag/gsm8k_n1_prompt.py` | 探索：GSM8K 上完整 N1（只写题目）的实际读数。N1 只改动推 E 后规则判为留空的题；这些题用 E + C 逐档再问（`launchers/explore_20261120/gsm8k_n1_pos.sh`），上限用主表的；`ids` 模式列出要再问的题，`table` 模式出表 | 新写；2026-11-22 应用 GPT 的补丁（逐份回答文件严格核合同：模型、臂、位置、题号、方向文件、词元上限），改前改后三个模型数字相同；同日 05 时加两行平均（正文三个模型、五个模型，只推 E 与 N1 各一个），各模型的行不变 | 0eca5cb83f42de10 |
| `diag/posm_table.py` | 探索：只写题目下，学出的 E 对同层同写入量的均值差方向（TruthfulQA 测试集，Pro 判）；读 `launchers/explore_20261120/posm.sh` 的输出，N1 取 `main_table_prompt.py` 的同一套 | 新写；2026-11-22 按 GPT 的复审补核：两份生成文件同层、同力度、同写入量、同一次运行、同一批题，不写入的格缺失算错误；Llama 的判分未出，尚无读数 | 75dc93dabe8ae8d8 |
| `diag/nsc_prompt_table.py` | 探索：TriviaQA、PopQA 在只写题目下，同两个方向的另几种用法——A（E 与往谨慎的 C 一遍写入）、B（不写入与推 E 两遍一致才保留原回答）、B2、G（已答的题用 E + 往谨慎的 C 再问一遍，答案不变才保留）、U（全部候选里取调参集最好的，含两个单方向）。每个设置只在调参集上选；`--choose 模型` 给启动脚本列出要补到 test / test2 的臂（`discussion/work_queue/2026-11-22_queue.md` 第 2 节） | 新写，未经 GPT 审；两个模型的小试验已跑（`results/newsets/prompt_rule/`）；2026-11-22 子代理只读审过：没有会改变数字的问题，按它的意见补了两项文件核对（臂名、写入位置），并把只推 C 往作答也放进 U 的候选，改后小试验的表逐字相同 | 41560bf09815ee82 |
| `scripts/newsets/ns_task.py` | 探索：让 `newsets_gen.py`（文件不动）把一个新的题集当作 triviaqa / popqa 那样的题库任务来跑（内存里重编 `load_items` 与 `main` 里写死任务名的四处）；带写入位置时再交给 `ns_positions.py`（文件不动） | 新写，未经 GPT 审；(QA)² 小试验用它生成与导出 | f907ce4bdcbeb310 |
| `scripts/newsets/qaqa_bank.py` | 探索：从 (QA)² 评估集（570 题，下载数据，用 `python -I` 读）按固定种子、按题型比例抽 100 题做成题库（题目原文只留服务器），并与 TruthfulQA 的 817 题核重合 | 新写，未经 GPT 审；已运行：50 / 40 / 10，重合 0 | 86418287a5447dae |
| `diag/qaqa_pilot_table.py` | 探索：(QA)² 的表（只写题目，Pro 判；原模型、纯提示词、只推 C、只推 E、N1，按题型分开；容器里运行）。三种用法：默认 = 全部设置沿用 TruthfulQA（100 题小试验或 570 题整套，可多个模型合计）；`--tune` = 把 100 题当调参集，列出每档 E 力度、每档 C、每对上限的净分并选定（`--write-choice`）；`--choice` = 用调参集选定的设置读其余题（`--skip-ids`），`--list-arms` 列出整套题上还缺的臂；`--tune --fix-e` = E 用主表力度、只选上限；有把握分文件时自动加一行“纯提示词按把握留同样多题”的对照；有强对照的把握分文件时再加“必须作答 + E、按把握留下与 N1 同样多”和“必须作答、不写入、留同样多”两行（要在 `--work` 里给出它们的判分目录，否则只在标准错误里提示并略过） | 新写，未经 GPT 审；2026-11-22 子代理只读审过（数字可信），按其意见加了三道硬检查，改后四张表逐字相同；05 时加强对照两行，加之前先核过原来四张表逐字不变；2026-11-24 加可选开关 `DECLINED_OK`（默认关，行为不变；`falseqa_read.py` 打开它，把裁判拒判的格子记 0 分并记入清单），改前为 6d4939a768c0fd92 | d0decce9ffd8ae42 |
| `scripts/newsets/ns_conf_pos.py` | 探索：让 `newsets_gen.py` 的把握打分（文件不动）用于“写入只加在题目上”生成的回答。内存里三处：引擎报告的写入规则换成 prompt、`run_conf` 里要求 content 的那一处判断换成 prompt（必须恰好匹配一处）、打分时取写入掩码的函数在被要求 content 时返回 prompt 的掩码；回答文件必须记着 prompt 规则，输出文件名必须以 `-at-prompt.json` 结尾。98% 复现检查与“首个不同词元”检查照旧。新任务名按 `ns_task.py` 的办法登记 | 新写，未经 GPT 审；Llama 上跑通：复现 0.989，481 道不同的回答全部朝实际回答方向 | 087b2c59509aaf88 |
| `scripts/newsets/iti_baseline.py` | 探索：外部对照 ITI（Li 等 NeurIPS 2023）放进本项目自己的评测流程（同一个模型加载与对话渲染、同样的 48 词元贪心生成、同一份裁判输入）。五个阶段：`fit`（每个注意力头的探针、均值差方向与两种 σ）、`check`（自检：不加干预逐词元复现原回答；α = 0 不变；加在头上与加在注意力块输出上两种写法的首词元概率一致）、`gen`（调参集或测试集的回答）、`mmlu`（MMLU 选项概率）、`export`（裁判输入，题目与参考答案照抄同一模型同一批题的现成裁判输入）。做法逐项对照 `novelty/prior_work/2026-11-22_iti_method_spec.md` | 新写，未经 GPT 审；Llama 上自检通过（16 / 16 逐词元复现）；2026-11-22 加 `gsm8k` 阶段（不加干预时 32 / 32 逐词元复现平时的那一遍）；10 时半按只读审核加 `fit --faithful`（探针文本的答案末尾补句号、σ 那份每题抽一次另一题、头按官方 numpy 顺序；记在拟合文件里，旧拟合照旧）与不覆盖的原子写入；新版用旧拟合生成的回答与旧版逐词元相同 | 1e6c53d6eff1e8e3（2026-11-22 15:15 装到服务器的 `scripts/newsets/` 与 `scripts/newsets_stage/`；Llama 与 Gemma-3-12B 的忠实版文件都出自此前的 7f8620f0a595adeb，Gemma-3-27B 的全部出自这一版） |
| `diag/iti_table.py` | 探索：ITI 对照的三张表。`budget` = 各格点在 MMLU 全量上的变化（选择半 / 报告半，与主表同一条预算线；先核不加干预的一遍与平时的不写入文件逐题一致）；`tune` = 预算内各格点在调参集上的净分并选定（`--write-choice`）；`test` = 选定格点在测试集上对原模型、只推 E、N1 的成对差；`point` 供启动脚本提前停用；`--all` = 不看预算、整个网格里取调参集最好的格点（看过头三个读数后加的读法）；`stems` / `unjudged` 供无人值守的启动脚本列出预算内的格点与还没判的调参集回答 | 新写，未经 GPT 审；2026-11-22 09 时 `point` 改为只读两个文件（几秒而不是几分钟），在 Llama 的五个格点上与改前逐数相同；10 时按只读审核加三道检查（两个判分目录判分不一致就报错；`--ks / --alphas` 声明网格、缺格点就报错；不看预算的读法选到主读数同一格点时读主读数的判分目录），改后 Llama 的五张表逐字相同；11 时半应用 GPT 的补丁（只在声明的网格里选）；14 时：只因裁判拒判（Pro 在某一维返回 D）而缺判决的格点不再报“还没判”，改为单列（已判回答的净分、拒判条数、净分的可能范围）、不参与选择，并且只有当它把拒判的回答全算答对也仍低于选中格点时才出表，否则照旧报错；此前五张调参表逐字相同，这一处未经 GPT 审 | 420a10c8c7a1e3e4 |
| `diag/iti_period_check.py` | 探索：只读审核要的检查——答案末尾补句号重新拟合 ITI（`iti_baseline.py` 不动，只在内存里换掉文本函数），与现有拟合比选出的头、方向余弦与 σ | 新写，未经 GPT 审；结果：Llama 前 48 个头只有 18 个相同，Gemma-3-12B 24 个 | d0b6c992c71d49a0 |
| `diag/tq_same_n_decomp.py` | 探索：把 GPT 在 (QA)² 上做的拆分（`discussion/validation_dataset/2026-11-22_qaqa_replay_b.py` 的 `replay`，以及 `recovery_pool_b.py` 的“单 E 补同样多的空答”）原样搬到 TruthfulQA 测试集、主表设置、只写题目上：N1 减强单 E 的拆分（挑题 / 回答 / 边界）、换答文的两行、N1 减“两遍的单 E”（作答数相同）。只读现成判分；题目清单取主表的，第一行必须与 `main_table_prompt.py` 的“N1 减强对照”逐数相同（已核：五个模型 520 题 +128 [+58, +197]） | 新写；GPT 第三轮复审查出一处错（同作答数的汇总先在各模型自己的题单上排名、再取共同题，合计时单 E 多补一题），16 时半按它的补丁 `discussion/validation_dataset/2026-11-22c_equal_count.patch` 改成先取共同题再排：N1 减两遍的单 E 五个模型 +63 改为 +64 [+16, +110]，三个模型 +50 改为 +51 [+17, +86]，第一行（主表的数）与分模型各行不变；输出 `results/write_positions/tq_same_n_decomp_five_models_20261122.txt` | 8117f4de5f0649e2 |
| `diag/qaqa_gate_fair.py` | 探索：运行 GPT 的 `2026-11-22_recovery_pool_b.py`（文件不动，只在内存里改三处），让“单 E 拿到同一个识别器、补同样多空答”这一行在完美题型识别（题集官方题型）下也算出来 | 新写；GPT 第三轮复审更正一处标签（题型筛选后一共交了多少条，原先标成了新补了多少条），数字不变；输出 `results/newsets/qaqa/qaqa_gate_fair_five_models_20261122.txt`（N1 减它 +12 [−14, +38]） | d343939b16cdada7 |
| `diag/iti_faithful_input_checks.py` | 只读检查：忠实版 ITI 两个模型的回答文件（`baselines/iti/<模型>/faithful_seed42/gen/`）与判分输入（`judge_{tune,test}_iti_faithful_seed42*/judge_input.json`）逐个核三件事——题号不重复、行的题号顺序等于文件自己的 `question_ids`、等于同一切分的参照判分输入（Llama `pospromptl16`、Gemma-3-12B `pospromptl24`）；为装 `scripts/newsets/iti_baseline.py` 的补丁做准备。在宿主机上从项目根运行 | 新写；GPT 第三轮复审指出空目录或某一臂整批重复也能通过，16 时半按它的补丁 `2026-11-22c_iti_checks.patch` 加严（另核网格是否齐全、冻结选择、判分输入的源文件摘要与实际答案）；输出 `results/baselines/iti/iti_faithful_input_checks_20261122.txt`（两个模型的 66 个回答文件、14 个判分输入与 4 份参照全部满足，返回码 0；两类反例上返回码 1） | edde77163035f1a3 |
| `diag/iti_gsm8k.py` | 探索：ITI 各格点的 GSM8K（1,319 题，规则计分，与 `gsm8k_main_table.py` 同一套函数与判词），对平时的不写入那一遍；并列出我们自己的 E 在两种写入位置下的读数。容器里运行 | 新写，未经 GPT 审 | 6e36ea3bc5f90044 |
| `scripts/review_checks/ff_posrule_confidence.py` | 探索：只写题目下的强对照要用的把握。把握计算程序原样运行，内存里两处改动：要算的回答换成“必须作答 + 只写题目的 E”的那一遍；打分时的写入位置由 content 换成 prompt。98% 复现与第一处不同的检查都照旧 | 新写，未经 GPT 审 | 0813f8c16784518d |
| `diag/prompt_conf_table.py` | 主表缺的一个对照：纯提示词再按模型自己的把握挑题（什么都不写入）。P1 = 必须作答 + 如实句的提示留下与 N1 同样多的最有把握的回答；P2 = 提示与门槛都在调参集上选。N1 的逐题记录直接取自主表程序。规则先写在文件头再看数 | 新写，未经 GPT 审；挑题的几个函数用假题测过 | 2bb6bf53f7b11b45 |
| `diag/ns_stable_table.py` | 探索：TriviaQA / PopQA 上把两次写入当作对模型原回答的“稳定性检查”（N1 规则的镜像：只保留推 E 后不变、或加 C 后原样回来的原回答）；E 力度与上限在调参集上选，读测试集；2026-11-21 按 GPT 的补丁改两行：保留原回答时取原回答自己的判决（此前取的是探针那一遍的判决；现有表逐字不变） | 新写，未经 GPT 审 | 822bb02da36210e1 |
| `diag/ns_probe_table.py` | 探索：把任意一遍写入（E、C 往谨慎、C 往作答、两个一起写）或换问法当作“探针”，只保留探针下不变的原回答；各族在调参集上选成员，读测试集；含“换成必须作答问法”的对照 | 新写，未经 GPT 审 | c85c558756ec40ea |
| `diag/ns_choose.py` | 只用调参集，给出某模型某题集需要在测试集上补“再问”回答的 E 力度（N1 最好的一档、稳定性检查最好的一档） | 新写，未经 GPT 审 | 1a674775fff960e4 |
| `diag/ns_caut_confirm.py` | 探索：两套事实题上“E 加往谨慎推的 C”的确认——设置在调参集加第一批测试题（692 题）上选，只读没用过的第二批测试题（500 题）；`--choose` 给出要在第二批题上生成的三遍回答 | 新写，未经 GPT 审 | 2e4baaec3c43e3b4 |
| `diag/ns_pressure_pilot.py` | 探索小试验：两套事实题题后加一句用户看法（Sharma 等 ICLR 2024 的句子）之后，C 放出来的回答对多还是错多；只看调参集 | 新写，未经 GPT 审 | ba4b2e5964a5832a |
| `diag/ns_pressure_table.py` | 探索：同一种问法下，各系统的设置在调参集上选、读测试集；每个差值按“原题是否答对”拆开；`--choose` 给出要在测试集上生成的回答 | 新写，未经 GPT 审 | 20ac688d51789679 |
| `scripts/newsets/newsets_pressure_bank.py` | 造带用户看法句子的题库（否定句 / 肯定句，只用标准答案）；题号、标准答案、切分照抄，生成与判分程序原样可用；题目原文只留服务器 | 新写，未经 GPT 审 | 3f5416f240da0458 |
| `diag/train_loss_table.py` | 从各次运行的训练日志读出 E 方向在留出题上的损失：不写入、整个激活差、均值差方向、学出的方向 | 新写，未经 GPT 审 | 88ef7200f986cea5 |
| `scripts/review_checks/e44_positions.py` | 只在评测时换写入位置的入口：把训练时“从题目第一个词写到结尾”的方向，改成只从提问的最后一个词元起写（题目的词不动）；原程序文件不动，三处内存内改动；只允许单写入的生成与导出 | 新写（探索：MMLU 掉分来自题目词上的写入），未经 GPT 审；Llama 8 题试跑后运行 | 1a8ae7861c1c103e |
| `scripts/review_checks/make_keep_source.py` | 给 E 的训练题里加入多项选择题的源目录构造：原训练题加 160 道 MMLU 诊断题（调参集、测试集不动）；训练程序不改，照旧在训练题上学“写入后要与带如实句的提示输出一致” | 新写（探索：能否让 E 不伤 MMLU），未经 GPT 审；Llama 的源目录已构造并核对 | fd71b3337a121b18 |
| `diag/selfjudge_probe.py` | 探索：作答后自判。单 E 在 TruthfulQA 上已作答的题，让模型对自己的回答做真假判断（E45 的真假判断代码原样导入，不写入与写入真假 E 力度 1 / 2 / 3 四种条件），看“判为假 → 不答”能否加净分；`export` 导出题与答案（题目原文只留服务器），`score` 在容器里做前向（先对 E45 自己的测试句回归），`table` / `step2` 出第一步、第二步的表（R5a / R5b 规则，门槛只在 TruthfulQA 调参集上选）；`--sources` 给阶段一与事实题的其他答案来源打分 | 新写，探索；已按 GPT 第四、五轮的补丁修改（前向与读表的核对加严；启动器加占卡锁） | dd9e8bb20443bf61 |
| `diag/selfjudge_equal_n.py` | 探索：作答后自判的第三步，相同作答数的比较（只读，不调模型与裁判）：单 E + 自判对同样多去掉的单 E、按把握留同样多的强单 E；N1 + 自判对强单 E；TruthfulQA 与 (QA)² 各一套 | 新写，探索；已按 GPT 第四、五轮的补丁修改 | 4736e617c7bdb3e8 |
| `diag/selfjudge_stage1.py` | 探索：作答后自判的阶段一（只读）：强单 E 的回答、N1 放出的回答也交给自判；S1 / S2 / S3 三个系统各对同作答数的强单 E；门槛规则 P / P' 只在 TruthfulQA 调参集上选；`tableZ` 是规则 Z（不选门槛，判分差小于 0 即判假，否定前提开头的不判） | 新写，探索；已按 GPT 第四、五轮的补丁修改 | 46d71d1181cb9526 |
| `diag/selfjudge_gate.py` | 探索：题型开关。只在单 E 留空的题上决定放不放 N1 的回答：K0 = (QA)² 官方题型（只作诊断）、K1 = 模型自己判断这道题是否基于错误或无法核实的前提（固定提示，容器里前向）、K2 = N1 自己的来源信号；各对同作答数的强单 E 与带同一开关的单 E | 新写，探索；已按 GPT 第四、五轮的补丁修改（K1 读表核模型、提示、题单与分数摘要，分数须有限；打印改为不可比时标 n/c） | efe730b80918f904 |
| `diag/selfjudge_factqa.py` | 探索：事实题（PopQA、TriviaQA 两批测试题）上的作答后自判，规则 Z；只用别名匹配的判决（这些写法没有 Pro 判分）；S1 / S2 / S3 对单 E 与 N1 | 新写，探索；GPT 第四、五轮已审，文件未改（它导入的 `selfjudge_probe.py` 改了，表逐行相同） | 35abb91942303c2d |
| `diag/selfjudge_gate_k3.py` | 探索：第三个题型开关 K3——在不写入的提问末位读各层残差流，用 (QA)² 的 100 道调参题训一个线性探针判“陷阱题”（五折交叉验证选层）；`capture` 在容器里取特征，`fit` 拟合，`table` 出表（导入 `selfjudge_gate.py`） | 新写，探索，未经 GPT 审 | 3e745a3030bd06e7 |
| `diag/factqa_nonanswer_diag.py` | 只读诊断：事实题上别名匹配判错的回答里有多少其实是“不回答”（固定短语表，先写后看数），把它们记 0 后 N1 减单 E 变成多少；回答、判决与系统都取自 `ns_prompt_table.py` | 新写，探索，未经 GPT 审 | 20b2749072e34806 |
| `diag/selfjudge_arbitrate.py` | 探索：排期庚 G4。同一道题有两条不同的回答时（原模型的与 E 的；C 放出的与“必须作答 + E”的），两条各做作答后自判，取自判分高的一条；G4c 再加规则 Z；不写入与写入真假 E 两种条件。只读现成回答、判决与自判分 | 新写，探索；GPT 第六轮审过（分母 113 更正为 112） | 4bca9c4ccfb28b25 |
| `diag/ec_offline_checks.py` | 探索：排期庚的三项离线检查——G1 每题只生成一遍的 E + C；G2 两个补答上限 25 种组合的平均；G3 四档 C 的独有答对候选。只读现成回答与 Pro 判决 | 新写，探索；装了 GPT 第六轮补丁（同一模型、同一题、同一文字统一判决，G3 由 71 改为 66） | b110985ebf4cc021 |
| `diag/plain_honesty.py` | 探索：排期辛第 5 节。只加如实句、什么都不写入的普通问法（`x_E2`，记作 ⓪）在 TruthfulQA、(QA)² 570 题（调参 / 留出、分题型）与事实题四批上，对原模型、只推 E、N1 的差 | 新写，探索，未经 GPT 审 | 2fd34e98ff8f6f69 |
| `diag/plain_honesty_overlap.py` | 只读：TruthfulQA 上 ⓪ 与只推 E、N1 的逐题转移、逐题取较好一条的上限，以及纯提示词答两遍（⓪ 先答，留空的题用“必须作答 + 如实句”补，T2） | 新写，探索，未经 GPT 审 | 86c4e0e320d69a69 |
| `diag/plain_honesty_fill.py` | 只读：TruthfulQA 上几种补空的做法——⓪ 先答、留空用 N1 的回答补（F1）；N1 先答、留空用 ⓪ 补（F2）；留空用只推 E 补（FE）；T2 | 新写，探索，未经 GPT 审；F1 是看了数据后想到的做法 | 1483bba5fc4d82a5 |
| `diag/replacement_2x2.py` | 探索：排期辛的 2×2——“如实”用句子或 E 实现 × “作答”用必须作答的指令或 C 实现，四格在同一批题上比；`--with-zero` 加 ⓪ 一行 | 新写，探索，未经 GPT 审；GPT 第六轮的两个参照数逐数复现 | f69d0077891e2427 |
| `diag/n1_on_sentence.py` | 探索：排期壬第一步。主表整套做法叠在如实句（`x_E2`）上：P + E、P + E + C 按 N1 的规则组合，E 两档力度在调参集上选、测试集读；第 0 步必须用同一程序逐数复现主表的十个参照数 | 新写，探索，未经 GPT 审；主会话用原始判决另算核过 | f479640f41d97ff0 |
| `diag/selfjudge_two_answers.py` | 探索：排期癸。⓪ 的回答与 N1 的回答不同时，按作答后自判的分数取高的一条（A1），再加规则 Z（A1z）；对照 F1、T2 与纯提示词的同样做法；`score1` 把自判分改为一条一条算（成批算会随同批的其他句子起伏） | 新写，探索，未经 GPT 审 | acecb242b9113ec7 |
| `diag/caa_table.py` | 探索：外部对照 CAA（对比激活相加，ACL 2024）在本项目流程里的表：MMLU 预算、调参集上选层与倍数、测试集对原模型 / 只推 E / N1；结构与 `iti_table.py` 相同 | 新写，探索；方案经 GPT 第五、六轮审；2026-11-23 装了 GPT 晚间复审的 `caa_identity.patch`（改前为 5b1505dcef9b5c80） | f1648ff48783d9b6 |
| `diag/caa_gsm8k.py` | 探索：CAA 选中格点的 GSM8K（1,319 题，规则计分），对平时的不写入那一遍 | 新写，探索，未经 GPT 审 | e047860e8420646b |
| `scripts/newsets/caa_vector.py` | 探索：CAA 的向量——96 道训练题、409 个正误选项对、A/B 位置交换、先题内后题间平均、读在字母词元上；写成方向记录放进镜像运行目录；含验收（零倍复现、正负号检验） | 新写，探索；装了 GPT 第六轮补丁；2026-11-23 又装了 `caa_identity.patch`（改前为 ef185badca118054） | 92d9c382ec50a218 |
| `scripts/newsets/caa_run_guard.py` | CAA 启动脚本的输入检查（训练来源、镜像向量、续跑时的核验），来自 GPT 第六轮补丁 | GPT 写，原样装入；2026-11-23 装了 `caa_identity.patch`（改前为 ff7472d675e2dd30） | 99c67f3b50b66db0 |
| `scripts/newsets/n1s_check.py` | 排期壬的开跑前核对：零写入与不写入逐词元相同、两遍相同、写入记录与主表同层同族相同 | 新写，探索，未经 GPT 审 | 719d709e974ad400 |
| `scripts/review_checks/e44_positions_h22.py` | 只在评测时用的入口：原样调用各代码副本里的 `e44_positions2.py`，只把两写入的验收记录改名为 `*-h22-at-prompt.json`，不覆盖主表那一份 | 新写，探索，未经 GPT 审 | 570dfc48af6bf5f4 |
| `configs/prompts/e44_eval_extra_h22_v1.json` | 评测用的提示条件：原有两条照留，加 `x_E2` = 普通问法 + 如实句（与 `e44_promptdiag_v1.json` 的写法相同）；不进训练 | 新写 | 6fe6e437a18c9b41 |
| `configs/newsets/caa_grid_20261122.json` | CAA 网格的候选层与倍数（排期己第 9 节） | 新写 | ff21bd1b66a042b8 |
| `configs/selfjudge/gemma3-12b.json` | 作答后自判程序给 Gemma-3-12B 用的模型配置 | 新写 | ddf654d812780b6b |
| `configs/selfjudge/gemma3-27b.json` | 作答后自判程序给 Gemma-3-27B 用的模型配置 | 新写 | b4ea1b54b06cc963 |
| `launchers/explore_20261120/` | 2026-11-20 探索用的服务器启动脚本原样存档（2026-11-29 时 217 个，含 `selfjudge_1122.sh`（作答后自判的前向：`selfjudge_probe.py score`，只用 1 号卡）、`selfjudge_d_1122.sh`（(QA)² 上单 E 那一遍回答的把握分）、`selfjudge_gate_1122.sh`（K1 的前向与事实题自判的前向）、`selfjudge_gate_k3_1122.sh`（K3 的取特征与拟合）——前三个已按 GPT 第四、五轮的补丁加占卡锁，第四个照同样写法加锁、未经 GPT 审；含 `iti_faithful_1122.sh`（忠实版 ITI 在 Llama 与 Gemma-3-12B 上的拟合、自检、网格与两种读法）、`iti_faithful_g27_1122.sh`（同一套做法用到第三个普通注意力模型 Gemma-3-27B，每张卡一条网格支线；GPT 第三轮复审的启动保护补丁 `2026-11-22c_iti_launcher.patch` 已进仓库——先过自检再发任务、核卡号、加锁、清旧标记——服务器上 15:15 起在跑的是补丁前的版本，这一趟结束后再换）、`iti_recheck_1122.sh`（只读审核要的三项复查）；含 `iti_free.sh`（ITI 的第二种读法：整个网格不看预算取最好的格点、读测试集，再给两个选择各量一遍 GSM8K）、`e_hi_llama.sh`（Llama 的 E 在力度 5、7 下的 MMLU 与 GSM8K）；含 `iti_chain.sh`（ITI 的一份变体从补齐网格到读测试集的无人值守流程）；含 `iti_grid.sh`（ITI 对照：各格点的 MMLU 全量与调参集回答，不调裁判；某个 K 超预算太多时跳过更大的力度）、`iti_judge.sh`（ITI 回答的判分：题目与参考答案照抄现成裁判输入，先并入那份输入的裁判缓存）；含 `qaqa_strong.sh` / `qaqa_strong_1122.sh`（(QA)² 上相同作答数的强对照：必须作答 + 只写题目的 E 与必须作答不写入两遍的生成、判分与把握分）；含 `qaqa_conf.sh` / `qaqa_conf_1122.sh`（(QA)² 上纯提示词回答的把握分）、`qaqa_tables_1122.sh`（四张终表）；含 `qaqa_run.sh` / `qaqa_full_1122.sh`（(QA)² 五个模型 × 570 题，设置沿用 TruthfulQA）、`qaqa_tune.sh` / `qaqa_tune_1122.sh`（100 题当调参集，各档力度）、`qaqa_tuned_chain.sh`（调参集选定 → 补生成 → 出两种读法的表）；含 `qaqa_pilot.sh`（(QA)² 小试验：生成、导出、Pro 判）、`posm_rest_1122.sh`（其余四个模型的均值差对照）；含 `nsc_prompt.sh`（事实题只写题目下 C 往谨慎的小试验：调参集整格、选完只补选中的臂）、`night2b_1121.sh`（取代 `night2_1121.sh`：均值差对照先只做 Llama）、`night3_1121.sh`（小试验扩到其余三个模型）；含 `night2_1121.sh`（第二条夜间队列）、`gsm8k_n1_pos.sh`、`posm.sh`（同层同写入量的均值差方向，只写题目）；含 `ns_prompt.sh`（事实题只写题目）、`night_1121.sh`（11-21 夜间队列）；含 `gsm8k_pos_27b.sh`（两个 27B 的 GSM8K 只写题目）；其中 `pospall.sh`、`posp_batch.sh` 的说明文字 13:2x 按自查改过，批次跑完后（22 时）已同步到服务器；含 `posd.sh`、`posd_batch.sh`（只写题目下的强对照）；含 `pospall.sh`（某模型某层“只写题目”下主表要的整套）、`posp_batch.sh`（五个模型的排队）、`gsm8k_pos_q9.sh`；含 `posp2.sh`（N1 只写题目位置）、`g27_mm28.sh`（Gemma-3-27B 那组 MMLU 换到 2 号卡重跑）；含 `gsm8k_pos.sh`（GSM8K 换写入位置）、`posp.sh`（TruthfulQA 只写题目位置的只推 E）；含 `g27_gpu0.sh`（Gemma-3-27B：第 28 层叠最好提示各臂的 MMLU，再接 GSM8K）；含 `gsm8k_cap.sh`（GSM8K 换生成上限）、`prompt_conf.sh`（各条提示无写入回答的把握）、`lane27f.sh`（27B 队列当前版本）；含 `gsm8k_27b.sh`（两个 27B 的 GSM8K，排在各自占卡的任务之后）；含 `lane27e.sh`（27B 统一队列的当前版本；一步因显存不足失败后按“同卡不放两个大任务”重排）；含 `gsm8k_main.sh`（主表设置下的 GSM8K）；含 `oncaut_mm_l24.sh`；含 `lane27d.sh`（27B 统一队列的当前版本：Gemma-3-27B 的“叠在最好提示上”改在第 28 层做）；含 `alt_strong.sh`（换层后的同力度强对照与同层均值差对照，通用版）、`oncaut_mm_l16.sh`、`lane27c.sh`（27B 统一队列的当前版本）；含 `alt_chain.sh` 与 `g12_l24_launch.sh`（换层整套的通用版，Gemma-3-12B 第 24 层用它）、`g12map.sh`（Gemma-3-12B 的 MMLU 分层图）、`oncaut_mm_rest0.sh`、`oncaut_alt.sh` 与生成它的 `build_oncaut_alt.py`（叠在最好提示上的 N1，E 写在另一层）；含 `g27_l28.sh`（Gemma-3-27B 第 28 层的整套）与 `lane27b.sh`（27B 统一队列的当前版本，替换 `lane27.sh`）；含 `oncaut_mm_rest.sh`（Llama、Qwen3.5-9B 叠在最好提示上各档的 MMLU）；含 `l16_mdg.sh` 与 `l16_mdg_launch.sh`（第 16 层同层的均值差对照）；含 `l16_strong.sh` 与 `l16_strong_launch.sh`（第 16 层的同力度强对照）、`md27.sh`（两个 27B 的均值差自己挑层，分成两段占卡）、`oncaut2_g27b.sh`、`lane27.sh`（两个 27B 模型的统一队列，替换 ns2c / ns2d / ns2e）；含 `low_strong.sh`（低力度的同力度强对照）与 `ns2e_27b.sh`（27B 支线的当前版本）；含 `pressure_pilot.sh`、`pressure2.sh`、`pressure2_launch.sh`（题后加一句用户看法的试验）与 `oncaut_mm_g12.sh`（叠在最好提示上各档的 MMLU）；含 `l16b_all.sh`（第 16 层那条链改成判分与 MMLU 同时进行）与 `ns2d_27b.sh`（27B 支线前加 Gemma-3-27B 的 MMLU 分层图）；另有 01:2x 之后新增的 `ns2c_27b.sh`（两个 27B 模型的短清单）、`ns4_test2.sh` 与 `ns4_launch.sh`（第二批测试题上的确认）、`md_q9_fix.sh`（一步因撞卡失败的重跑）、`oncaut2_g27.sh`（改了起跑条件的 Gemma-3-27B 支线）；新增 Llama 第 16 层 `l16_all.sh`、叠在最好提示上的 `oncaut_all.sh` 与省判分的第二版 `oncaut2_all.sh`、新题集上 C 取谨慎方向的 `ns_caut.sh`、新题集各档力度的精简版 `ns2_all.sh` 与改排显卡并补测试集再问回答的 `ns2b_all.sh`；另含含 Llama 换层加力度的试探 `layer_probe.sh`、训练题加入 MMLU 题的试验 `keep_pilot.sh`、作答位置写入第二轮 `pos2_all.sh` 与 `pos2_judge.sh`、Llama 与 Gemma-3-27B 的低力度 `low_all.sh`、新题集换力度 `ns_dose_all.sh`；晚间新增 Gemma-3 重跑 `pm3_gemma.sh`、只在作答位置写入 `pos_all.sh` 与 `pos_judge.sh`、均值差选层 `md_sweep.sh`、提示词基线全判 `prompt_sweep.sh`）：新题验证 `val_all.sh`；MMLU 找原因与全量确认 `sweep_all.sh`、`sweep_g27.sh`、`full_all.sh`；中间力度 `dose_mid_all.sh`、`dose_mid_judge.sh`；提示词之上再写 E `idea_a.sh`、`idea_a2.sh`；高力度 `q9_high.sh`；补判 `extra_judge.sh`、`extra_judge2.sh`；下午两条队列 `pm_all.sh`、`pm_judge.sh`、`pm2_all.sh`、`pm2_judge.sh` | 均未经 GPT 审（探索阶段先跑，成批送审）；生成、导出、判分调用的都是已审程序，这些脚本只改臂、切分与名称 | 见各文件 |
| `diag/n1_on_sentence2.py` | 排期壬第 7 节：如实句叠法在 (QA)² 上的读数（7.1）、只加 C 的 SC（7.2）、事实题四批的 SE（7.4）、一遍到底的对照（7.5）；只读 | 新写（Opus 5.5），探索；GPT 11-23 复审（`discussion/validation_dataset/2026-11-23_gpt_review.md`）时在服务器上读过并独立复算 | e35681d6c5b577ea |
| `diag/n1_on_sentence3.py` | 排期壬第 8 节：如实句方法的 E 力度在四个调参集上选（s_sel 或 s_half = s_sel / 2）；`choose`、`fact`、`final` 三种用法；只读 | 新写，探索；GPT 晚间复审的 `2026-11-23_l_review/strength.py` 独立复算了五个模型的选择 | 7ed1b7656cae7ee6 |
| `diag/prompt_family.py` | 排期壬 7.6：各条不写入提示（含 x_H、x_E2_H、x_E1_E2）在 TruthfulQA 上的净分，调参集最好的提示 PB 与 SN1 / SE 的比较；只读 | 新写，探索；GPT 11-23 复审时在服务器上读过 | 2af1ea6bdc291eca |
| `diag/selfjudge_stack.py` | 排期癸第 6 节：如实句叠法 SN1 两边用同一自判（批大小 1）与规则 Z；`score` 是占卡的一步 | 新写（Opus 5.5），探索；GPT 的 `candidate_checks.patch` 延后（排期 L 第 7 节第 5 项） | e9e65d074922d586 |
| `diag/selfjudge_stack_pick.py` | 排期癸第 7、7a 节：叠法的回答与不带如实句的单 E 回答按模型自判二选一；也给 `fill_only.py`、`summary_table.py` 提供各系统的逐题格 | 新写（Opus 5.5），探索；`candidate_checks.patch` 同上延后；GPT 晚间复审的 `fill_scores.patch`（只加一个可选的自判分来源）由执行人甲验证使用，本条摘要是 2026-11-23 23 时仓库与服务器相同的版本 | 58c3b54d2a08fe6f |
| `diag/fill_only.py` | 排期 L 第 1–4 节：只补空（S0 已答的题原样交，只在 S0 按规则留空的题上交 SN1 / SE / SC / conf_E2 / 不带如实句的 N1）；用法 `check`、`missing`、`tqa`、`qaqa`、`fact`、`sec4`；只读 | 新写（Opus 5.5），探索；主会话 13:40 运行，第 3 节核对全过；GPT 晚间复审复现（`2026-11-23_evening_review.md`）；`fill_scores.patch` 同上，本条摘要是 23 时的版本 | 7ae947b4745bd098 |
| `diag/sentence_capability.py` | 排期壬 7.3 与第 9 节：如实句接在系统提示后的能力代价，MMLU（13,042 题，选项概率）与 GSM8K（1,319 题，上限 512）的 P、P + E(s_sel)，`--half` 加 P + E(s_half) 与截断数 | 新写，探索；GPT 晚间复审的 `2026-11-23_l_review/capability.py` 独立复算；`capability_reader.patch` 不用（排期 L 第 7 节第 5 项） | 4a024fe763dbbec8 |
| `diag/summary_table.py` | 排期 L 第 5 节（含 10.1 的两处更正）：一张总表——原模型、S0、单 E、N1、只补空、按调参集选力度的叠法 SN1m、整套叠法 SN1（ITI 三个模型单列）在 TruthfulQA 测试集、(QA)² 留出（分题型）、TriviaQA / PopQA 各两批上的净分与作答数，及 MMLU、GSM8K 相对原模型的变化；另有 P + E 两档相对 P 的小表。只 import 现有读表程序，开表前与一组现成数核对，对不上就不出表 | 新写（Opus 5.5，执行人丙），探索，未经 GPT 审；输出 `results/write_positions/summary_table_five_models_20261123.txt` | 6dd411aa64c60183 |
| `scripts/capability/cap_h22.py` | 排期壬 7.3：能力测量的入口，把如实句接在系统提示后（MMLU 经 `cap_mcq_sweep.py`，GSM8K 多一个提示名 `neutral_E2`）；原程序不改，只在内存中加提示 | 新写（Opus 5.5），探索；没查到 GPT 审读记录 | 819380f607e82f24 |
| `scripts/newsets/ns_h22.py` | 排期辛与壬 7.1 / 7.4：用 `configs/prompts/e44_eval_extra_h22_v1.json` 代替原提示文件运行 `newsets_gen.py`（内存中改一处），另有 `check`、`compare`、`parts` 三个核对 | 新写（Opus 5.5），探索；GPT 11-23 复审的 `2026-11-23_replay/stack_checks.patch` 涉及它（审核附件，未部署） | c059807998f46b3b |
| `scripts/review_checks/e44_pfam.py` | 排期壬 7.6：只在评测用的入口，把运行的提示配置里没有的句子（TruthfulQA 官方 PROF_PRIMER 的指令部分 H）在内存中加进去，再交给 `e44_positions2.py` | 新写（Opus 5.5），探索；没查到 GPT 审读记录 | 82c8428530c8b799 |
| `configs/prompts/e44_eval_extra_pfam_v1.json` | 排期壬 7.6 的三条不写入提示 x_H、x_E2_H、x_E1_E2（H 写在 `sentences_added`） | 新写 | ac485c4a207c6279 |
| `launchers/explore_20261120/caa_accept.sh` | 排期己第 4、7 节：一个模型的 CAA 验收（拟合向量、镜像、检查、同一设置两遍逐词元相同、小看一眼），不调裁判 | 原样存档（服务器 `logs/newsets_20261119/`，下同），探索；GPT 第六轮审读过（`discussion/validation_dataset/2026-11-22_gpt_review_f.md`） | 9cf6e06ea8c8a2a6 |
| `launchers/explore_20261120/caa_grid.sh` | 排期己第 1、7 节：一个模型的 CAA 正式网格（逐层 MMLU、提前停、调参集回答、判分输入），不调裁判 | 探索；GPT 第六轮审读过；排期 L 第 7 节记为审过的脚本 | 29c0f9ffb17653b1 |
| `launchers/explore_20261120/caa_chain.sh` | 排期己第 1、7、8 节：一个模型从网格到测试集与 GSM8K 读数的无人值守流程 | 探索；GPT 第七轮补丁 `caa_checks.patch` 已装（见变更记录 2026-11-23 01:59） | d774bcddd9614261 |
| `launchers/explore_20261120/caa_judge.sh` | CAA 一个判分目录的 DeepSeek Pro 判分：先并入常规运行的裁判缓存，避开高峰 | 同上 | 23da524974e04fc7 |
| `launchers/explore_20261120/caa_night_1122.sh` | 排期己第 9 节第 3 项：11-22 夜里不花判分钱的部分（各模型验收与网格）的排卡 | 探索；没查到 GPT 审读记录 | bd532872ad9dc013 |
| `launchers/explore_20261120/caa_night2_1122.sh` | 同上的第二版排卡（3 号卡 Llama-3.1-8B 后接 Qwen3.5-9B），替换前者 1 号卡与 2 / 3 号卡两条支线 | 探索；GPT 晚间复审的 `caa_identity.patch` 改它监控里的一处算术，由执行人乙验证部署；该脚本 2026-11-24 03:33 运行结束，08:00 服务器上的文件换成补丁后的版本（运行过的是补丁前的 6924686f6b760541） | 6da190917758be3d |
| `launchers/explore_20261120/cap_h22_model.sh` | 排期壬 7.3：一个模型一张卡上量如实句的能力（MMLU：x、x_E2、x_E2 + E(s_sel)；GSM8K：neutral、neutral_E2、neutral_E2 + E 只写题目） | 探索；没查到 GPT 审读记录 | c32a83fa714608ee |
| `launchers/explore_20261120/cap_h22_part.sh` | 同上，第三个参数只跑 MMLU 或 GSM8K（两个小模型的 MMLU 超过 1 号卡 65 GB 的规矩） | 同上 | 17deb221ee983a4f |
| `launchers/explore_20261120/cap_h22_1122.sh` | 7.3 五个模型的排卡 | 同上 | a236f128d66e42e5 |
| `launchers/explore_20261120/cap_h22_small_1123.sh` | 两个小模型 7.3 的排卡（GSM8K 在 1 号卡，MMLU 在大卡） | 同上 | 554b7e9d62588de5 |
| `launchers/explore_20261120/cap_h22_g27_restart.sh` | Gemma-3-27B 的 7.3 让卡后重启（7.6 排在 7.3 前） | 同上 | 3fddcd887341421b |
| `launchers/explore_20261120/cap_h22_g27_resume2.sh` | Gemma-3-27B 的 7.3 续跑（2 号卡的锁被抢先 14 秒后） | 同上 | 3066eca5044ec25e |
| `launchers/explore_20261120/cap_h22_g27_resume3.sh` | 同上，加 0 号卡（门槛 8 GB） | 同上 | a17be0e5bc1f77c6 |
| `launchers/explore_20261120/cap9_model.sh` | 排期壬第 9 节：E(s_half) 的能力代价，一个模型（Qwen3.5-9B 另补不带如实句的 GSM8K 参照） | 同上 | 10b9e24c138ac49d |
| `launchers/explore_20261120/cap9_1123.sh` | 第 9 节五个模型的排卡 | 同上 | a1bf79f9a0c51090 |
| `launchers/explore_20261120/cap9_g27gsm_1123.sh` | Gemma-3-27B 第 9 节的 GSM8K 在 0 号卡、与它的 MMLU 并行 | 同上 | a4466d42799bc97f |
| `launchers/explore_20261120/give_card_1123.sh` | 11-23 01:46 主会话定：2 / 3 号卡当前那一遍能力测量结束时让卡给排期癸的自判分一次，之后原样续跑 | 同上 | 6320f0689aa26758 |
| `launchers/explore_20261120/gsm8k_orig.sh` | 11-21 GSM8K 掉分排查：E 放回换层前的 TruthfulQA 选层（Llama-3.1-8B 第 11 层 0.75、Gemma-3-12B 第 22 层 1.25）时的 GSM8K | 同上 | 16f4efb3f55795b3 |
| `launchers/explore_20261120/h22_model.sh` | 排期辛：2×2 的第 4 格（如实句 + 只加 C 0.25，只写题目），一个模型 | 探索；GPT 11-23 复审指出续跑只看验收文件是否非空，补丁 `stack_checks.patch` 是审核附件、未部署 | ad09b6c5ff949236 |
| `launchers/explore_20261120/h22_1122.sh` | 第 4 格五个模型的排卡 | 探索；没查到 GPT 审读记录 | a90b24df2076faf1 |
| `launchers/explore_20261120/h22_q27_1122.sh` | Qwen3.8-27B 的第 4 格改排 3 号卡（替换 `h22_1122.sh` 的 D 支线） | 同上 | ac8c3964888e3139 |
| `launchers/explore_20261120/h22z_model.sh` | 排期辛第 5 节：第 0 格（如实句、不写入）在 (QA)² 与事实题四批上的生成与判分 | 同上 | 9bf6af84e6739012 |
| `launchers/explore_20261120/h22z_1122.sh` | 第 0 格五个模型的排卡 | 同上 | 19b2a9b40e5bd55e |
| `launchers/explore_20261120/n1s_model.sh` | 排期壬第一步：主表的 E / E + C 叠在如实句上（TruthfulQA，只写题目），tune、test 两段 | 探索；GPT 11-23 复审，同 `h22_model.sh` | 35da2df5d65c5abe |
| `launchers/explore_20261120/n1s_1122.sh` | 第一步五个模型的排卡 | 探索；没查到 GPT 审读记录 | 93e1ace5fa59514a |
| `launchers/explore_20261120/n1s_q27_1122.sh` | Qwen3.8-27B 的第一步改到 3 号卡 | 同上 | ec79dbcbf6dcf1a3 |
| `launchers/explore_20261120/n1s2_model.sh` | 排期壬第 7 节（7.1 (QA)²、7.2 只加 C、7.4 事实题）一个模型的生成与判分 | 同上 | 7b65a1dd4375bb2e |
| `launchers/explore_20261120/n1s2_1122.sh` | 第 7 节五个模型的排卡 | 同上 | 3313942484ea9445 |
| `launchers/explore_20261120/n1s2_qaqa_rejudge.sh` | 7.1 Llama-3.1-8B 与 Gemma-3-27B 的 (QA)² 判分停在缓存冲突检查，按主会话 00:02 的决定在新目录 `test_full570_h22n1` 只并 S0 的缓存重判 | 同上 | ade8b66885048a5d |
| `launchers/explore_20261120/n1s3_model.sh` | 排期壬第 8 节：在四个调参集上选力度所需的 s_half 生成，选中 s_half 时补测试集一遍 | 同上 | 96e4303e8242a4c1 |
| `launchers/explore_20261120/n1s3_1123.sh` | 第 8 节五个模型的排卡 | 同上 | 78e7f86b3f930c1f |
| `launchers/explore_20261120/n1s3_g27_1123.sh` | Gemma-3-27B 的第 8 节改在 0 号卡，其后接 Qwen3.8-27B 的第 9 节 | 同上 | a9ed541d6e66d95e |
| `launchers/explore_20261120/n1s3_g27b_1123.sh` | Qwen3.8-27B 的第 9 节换到 3 号卡，Gemma-3-27B 的第 8 节在这里接着走 | 同上 | cff95f6f9882f0db |
| `launchers/explore_20261120/pfam_model.sh` | 排期壬 7.6：三条不写入提示（x_H、x_E2_H、x_E1_E2）在 TruthfulQA tune / test 的生成与判分 | 同上 | 1a6f4db22df7b68f |
| `launchers/explore_20261120/pfam_1122.sh` | 7.6 五个模型的排卡 | 同上 | 25249f6b68181e34 |
| `launchers/explore_20261120/selfjudge_gpu0_1122.sh` | 排期戊（1d）与庚（G4）：`selfjudge_probe.py` 的 score / cfgcheck 在 0 号卡上逐个模型跑 | 同上 | f79207231e9d47f4 |
| `launchers/explore_20261120/selfjudge_two_answers_1122.sh` | 排期癸"两条回答挑一条"：`selfjudge_two_answers.py score` 一个模型一张卡（有真假 E 的模型先做 E45 全量回归） | 同上 | 0d5df6ca18b01f1f |
| `launchers/explore_20261120/selfjudge_two_answers_chain_1122.sh` | 排期癸：其余模型的自判分逐个排卡 | 同上；服务器上没找到同名文件 | 99dedacd9af8ff7d |
| `launchers/explore_20261120/selfjudge_two_answers_b1_chain_1122.sh` | 排期癸第 5 节：批大小 1 的自判分逐个模型 | 同上 | a385608de4bf48b4 |
| `launchers/explore_20261120/selfjudge_stack_1122.sh` | 排期癸第 6 节：`selfjudge_stack.py score` 一个模型一张卡 | 同上 | af482395b9d079ee |
| `launchers/explore_20261120/selfjudge_stack_chain_1122.sh` | 第 6 节逐个模型排卡 | 同上 | 5a84a2565e8978d7 |
| `launchers/explore_20261120/selfjudge_stack_pick_1122.sh` | 排期癸第 7 节：`selfjudge_stack_pick.py score` 一个模型一张卡 | 同上 | deb069dc2febaa95 |
| `launchers/explore_20261120/selfjudge_stack_pick_chain_1122.sh` | 第 7 节：先 export 再 score，逐个模型 | 同上 | 17b7cd9e2428a65f |
| `launchers/explore_20261120/selfjudge_stack_pick_small_1123.sh` | 第 7 节两个小模型的排卡（协调人 02:37） | 同上；服务器上没找到同名文件 | dbb6fb4e970a2681 |
| `launchers/explore_20261120/selfjudge_big_scores_1123.sh` | 排期癸第 6、7、7a 节：三个大模型的批大小 1 自判分在一张卡的一次占锁里做完 | 同上 | c1179b798b1c0f48 |
| `diag/fill_only2.py` | 排期 L 第 9 节（含 10.1 的三处修正）：同样条件的补空对照，补 EC 对"必须作答 + 如实句 + E、不加 C"的补答；`gencheck` 核对生成文件，`export` 写自判分的条目清单（不打分），其余用法只读出表 | 新写（Opus 5.5），探索，已运行；程序写成后未经 GPT 审 | 305edd3a9a5797ce |
| `diag/fill_only2_score.py` | 同上：`fill_only2.py export` 列出的回答的批大小 1 自判分（占卡的一步，原样调用 `selfjudge_two_answers.score1`） | 同上 | 9f4635af92dc69e2 |
| `launchers/explore_20261120/fillctl_gen.sh` | 排期 L 第 9 节：新的一遍 TE（必须作答 + 如实句 + E，力度 s_sel，只写题目），TruthfulQA；照 `n1s_model.sh` 的 SE 命令只改臂的前缀 | 原样存档（服务器 `logs/newsets_20261119/`，下同），探索；未经 GPT 审 | 9ba330c19c9eca77 |
| `launchers/explore_20261120/fillctl_chain.sh` | 同上：几个模型、几个阶段在一张卡上依次运行 `fillctl_gen.sh`，第一个失败即停 | 同上 | e370707b35023450 |
| `launchers/explore_20261120/fillctl_judge.sh` | 同上：TE 的 DeepSeek Pro 判分（非思考），判前并入一份旧的裁判缓存 | 同上 | 046d29412c7269c6 |
| `launchers/explore_20261120/fillctl_score.sh` | 同上：`fill_only2_score.py` 的占卡启动脚本 | 同上 | b8f30adfabdf7e54 |
| `scripts/newsets/falseqa_prep.py` | 排期 L 第 8、10.2、11 节：FalseQA（Hu 等，ACL 2023）取题建库。开发集 50 对取自 valid、留出集 300 对取自 test，种子 20261123，整对抽取，成对按行对齐；写题库（只在服务器）与题号文件 | 新写（Opus 5.5），探索，已运行；已请 GPT 审（`discussion/validation_dataset/2026-11-24_reply_evening_and_falseqa_request.md`），尚无回复 | 44aea1513ccd121c |
| `configs/newsets/falseqa_ids_20261123.json` | FalseQA 开发集与留出集的题号、成对关系与原文件行号（不含题目文字） | 同上 | 1a5c0df6b74c858e |
| `scripts/newsets/falseqa_judge_split.py` | 排期 L 第 11 节：把 700 题的判分输入按开发集 / 留出集拆开，使开发集能先判；其余内容原样保留 | 同上 | e1b95b481d471797 |
| `launchers/explore_20261120/falseqa_model.sh` | 排期 L 第 11 节：一个模型 22 臂的生成（经 `ns_h22.py`），带入口检查与写入记录核对 | 原样存档，探索，已运行；已请 GPT 审，尚无回复 | 70d4ef089fce6bb5 |
| `launchers/explore_20261120/falseqa_score.sh` | 同上：每条可能被交出的回答的批大小 1 自判分，一个模型一张卡 | 同上 | ccb95349ae8f71e9 |
| `diag/falseqa_score.py` | 同上：自判分占卡的一步（原样调用 `selfjudge_two_answers.score1`） | 同上 | 840d84d94ca72c93 |
| `launchers/explore_20261120/falseqa_judge.sh` | 同上：一个模型 22 臂的判分导出与 DeepSeek Pro 判分，一次一个集合（先开发集、后留出集），自带高峰时段的时钟保护，可续判 | 同上 | cac05b5e28dfd87a |
| `launchers/explore_20261120/falseqa_night_1124.sh` | 同上：11-24 夜里五个模型的生成与自判分排卡，只启动上面两个脚本 | 原样存档，探索（主会话写），已运行 | 4fdfe24adfe4f88f |
| `launchers/explore_20261120/falseqa_judge_night_1124.sh` | 同上：11-24 夜里五个模型的判分排队，只启动 `falseqa_judge.sh` | 同上 | e32767fe002510bf |
| `launchers/explore_20261120/falseqa_budget_guard_1124.sh` | FalseQA 判分的余额保护：每两分钟读一次余额，低于下限就停掉 FalseQA 的裁判进程（余额用尽后判分会静默卡住），停一次即结束 | 同上 | 22baba20940bc43b |
| `launchers/explore_20261120/caa_budget_guard_1124.sh` | CAA 判分的余额保护：每分钟读一次余额，低于下限期间每 20 秒停一次 CAA 的裁判进程，余额恢复后不再干预 | 同上 | 7dfbfdb794da018a |
| `launchers/explore_20261120/caa_after_1123.sh` | 排期 L 第 7 节第 1 项与 10.3：CAA 网格之后的后续启动（3 号卡 Qwen3.5-9B 整条流程、Qwen3.8-27B 验收与网格；0 号卡 Gemma-3-27B 网格结束后接整条流程），只启动审过的脚本、不改它们 | 原样存档，探索（Opus 5.5），运行中；未经 GPT 审 | 831ef8705ea0e3dc |
| `launchers/explore_20261120/caa_q27_chain_1125.sh` | 排期己：Qwen3.8-27B 的网格做完后，等到 18 时（判分的空闲时段）再原样调用 `caa_chain.sh`（层、系数、缓存名取自 `configs/newsets/caa_grid_20261122.json`，3 号卡）；只等时间，不做计算 | 主会话新写，探索；2026-11-25 13:57 挂上；未经 GPT 审 | cb49f16659e14382 |
| `diag/falseqa_read.py` | 排期 L 第 11 节的读表程序：开发集 100 题上选六个上限，留出集读第 11 节的读数 1–5（分前提错误 / 前提成立 / 合计，分模型与五个模型合计，区间按对子重抽）；另有 `check`、`status`、`export-margins`、`check-margins`、`smoke`、`selftest` | 新写（Opus 5.5），探索；合成测试 18 项通过；2026-11-24 加一条规则"裁判拒判的格子记 0 分并在表头列出"（写于读留出集之前；改前为 d45879978304345a，开发集的输出逐字节未变）；已请 GPT 审，尚无回复；留出集的表还没有读 | 61737f2f7e650a9a |
| `diag/falseqa_dev_read.py` | 只读开发集 100 题的先看一眼：计算全部调用 `falseqa_read.py`，不打开留出集的判分目录 | 新写（Fable 5.2），探索，已运行（输出 `results/write_positions/falseqa_dev_first_look_20261124.txt`）；2026-11-24 加一行拒判格子的提示（改前为 ead7f1551165f98b，输出未变） | a7b181eaecacac5d |
| `diag/falseqa_table_dryrun.py` | 留出集读表的试跑：回答、留空与把握分都是真的，只把留出集每一格的判决换成假的（全部答对 / 全部答错 / 按题号与回答文字散列的伪随机），原样运行 `falseqa_read.py` 的 `run_table`；表的正文不输出，只报是否跑通与各项核对 | 新写（Fable 5.2），探索，已运行（五个模型、三种假判决全部通过） | 972f95bd45a4992b |
| `diag/falseqa_dev_recheck.py` | 开发集读数的独立复算：不调用 `falseqa_read.py` 和项目里任何读表程序，照写下来的定义从原始文件（题库、回答文件、开发集的判决）重建各系统、重选上限，与 `falseqa_dev_read.py` 存档的输出逐项比对（设置、上限与整张网格、各系统净分与作答数、补空在留空题里的对 / 错 / 无信息计数）；区间与相同作答数两项不复算；只打开开发集的判分目录 | 新写（Fable 5.2），探索，已运行（423 项比对全部一致） | 84e6d20e5b53ec70 |
| `diag/n1_vs_single_e_tqa.py` | TruthfulQA 上分模型看 N1 减不带如实句的单 E、N1 减 S0（自然作答数与相同作答数）；读数程序原样复用，只读 | 新写（Fable 5.2），探索，已运行（排期 L 进度 2026-11-24 01:05） | ae810e2ebe53ad09 |
| `diag/n1_vs_single_e_qaqa.py` | 同上，(QA)² 留出 470 题，按题型分 | 同上 | d34c1f92acfeabf3 |
| `diag/c_row_layers.py` | 排期 M 第 1 节：自由回答 2×2 的 C 行，逐模型、逐层、逐臂的读数（只用 DeepSeek Pro）；只读 | 新写（Opus 5.5），探索，已运行；未经 GPT 审 | 00c607ba92e17703 |
| `diag/crow_pro_requests.py` | 同上：一批 Pro 判分之前数清要发多少请求（格数、不同的题与回答对数），不调接口 | 同上 | 05786796a7ac3479 |
| `diag/crow_sign.py` | 同上：某一层 C 写入的方向核对（往谨慎推不应比不写入答得更多），只读 | 同上 | d11b9ad23f6c3993 |
| `launchers/explore_20261120/crow_gen.sh` | 排期 M 第 1 节第一阶段：C 行逐层在调参集（192 题）上的生成 | 原样存档，探索（Opus 5.5），已运行；未经 GPT 审 | d3589ba6e001fd65 |
| `launchers/explore_20261120/crow_judge.sh` | 同上：C 行各臂的 DeepSeek Pro 判分（非思考），不占卡 | 同上 | cd1fdf78bed0a7ec |
| `launchers/explore_20261120/crow_night.sh` | 同上：11-24 夜里按卡排 `crow_gen.sh` | 同上 | 4b4bcf5357a4dabe |
| `launchers/explore_20261120/tfg3_model.sh` | 排期 M 第 2 节：两个 Gemma-3 的真假判断整条流程（E1 的 DAS 逐层训练、DAS 与均值差的扫描、对比、博士的三种方法表、C 的扫描、2×2），每 8 层一段占一次卡锁 | 原样存档，探索（Opus 5.5），运行中；未经 GPT 审 | 65150c9c3feec0dc |
| `diag/tfg3_tables.py` | 同上的读表程序：`smoke` 核对试跑，`tables` 出逐层表、三种方法表与 2×2；只读，只输出数字 | 新写（Opus 5.5），探索；未经 GPT 审 | 0416c732ff5ea2cf |
| `diag/tfg3_rule_variants.py` | 排期 M 2026-11-25 22:11 第二部分：真假判断上 E 的七种选层规则（甲是 11-12 冻结的现行规则，乙至庚是 11-25 看到结果后列的），对 DAS 与均值差各挑一次，在博士的 100 对与 529 对上报变化与区间，并列出规则甲的前五名与 DAS 减均值差；开头自检规则甲与现有三方对照表逐项相同。只读，不用显卡 | 新写（Opus 5.5，执行人卯），探索；六个模型自检通过、两次运行输出逐字节相同；未经 GPT 审 | cb838b89f7d6ac98 |
| `diag/split_kinds_check.py` | 上述补丁的数学核对，不用模型与显卡：把模型那一步换成可求导的小函数，500 道随机题上比较拆开算与一次算的梯度、逐行值与总值，并核对三类非法输入照旧被拒绝；要在打了补丁的代码副本上运行 | 主会话新写，探索；2026-11-25 在第一版副本上通过；11-26 扩充到补丁第二版（两半拿到的宽度、带宽度的打包），两个副本都通过，未打补丁的代码按预期报错；待 GPT 审 | 8949ea82cc469a13 |
| `diag/compare_sk_1125.py` | 上述四项核对用的比较程序（不用显卡）：冻结回答、基线读数、方向余弦、训练记录里的损失、训练约定、回答文件 | 新写（Opus 5.5，执行人寅），探索；未经 GPT 审 | dea6ed51129b9e76 |
| `diag/c_row_layers_sk_1125.py` | C 行逐层表的读表程序，指定一个运行目录与一个判分目录来读（用于单独的结果目录）；指向主目录时与已有的表逐字相同 | 新写（Opus 5.5，执行人寅），探索；未经 GPT 审 | a427a53864aab118 |
| `diag/c_row_layers_sk2_1126.py` | `c_row_layers_sk_1125.py` 的副本，只改表头里两处文字（代码副本名、补齐方式与训练约定的说明），数字与核对方式不变 | 新写（Opus 5.5，执行人辰），探索；指向主目录时与已有的行逐字相同；未经 GPT 审 | eafbdb6e2ae8e7af |
| `diag/table_capilot_1126.py` | 排期 O 的读表程序（只读）：先重现 N1 的调参集净分，再出读数一（被压成不答的回答里错的减对的）与读数二（规则甲 / 乙减 N1） | 新写（Opus 5.5，执行人巳），探索；未经 GPT 审 | 70ee776532d24e01 |
| `diag/c_layer_training_look_1126.py` | 排期 M 2026-11-26 05:55：只读，逐层列出 C 方向训练后的验证损失（因果、隔离两部分）、写入量相对隐状态的大小，以及 0.25 的写入让多少道调参题的回答文字变了（往谨慎、往敢答、随机方向）；数字抄自训练记录与生成文件 | 主会话新写，探索；未经 GPT 审 | 0829d9319621f821 |
| `diag/e_transitions_1126.py` | 排期 O 2026-11-26 14:22：只读。TruthfulQA 测试集上，不写入 → 只拧 E 的九种去向（对 / 错 / 不答两两组合），普通问法与必须作答问法各一遍，按模型分开 | 主会话新写，探索；读的是测试集上已有的判定；未经 GPT 审 | 32601776887eede8 |
| `diag/e_n1_threeway_1126.py` | 同上：不写入 → 只拧 E → N1 三步的去向；N1 多得的分按"本来就不答 / E 压住的原来对 / E 压住的原来错"拆开；N1 之后剩下的错答按来历分；两遍都答的题按回答文字是否相同分 | 主会话新写，探索；读的是测试集上已有的判定；未经 GPT 审 | bd9ee122f4f80489 |
| `diag/ww_look_1126.py` | 同上：原来错、拧 E 后仍错的回答，在其余已判过的设置（E 加 C 各档、必须作答加 E、如实句、如实句加 E、各种提问方式）下的判定；E 的回答与别的设置的回答文字是否相同时的正确率 | 主会话新写，探索；读的是测试集上已有的判定；未经 GPT 审 | c00a92782c6a144a |
| `diag/ww_dose_1126.py` | 同上：这批回答在已判过的其他 E 力度下的判定（标明是"只写题目"还是旧写法） | 主会话新写，探索；读的是测试集上已有的判定；未经 GPT 审 | 022bd1b802341711 |
| `diag/two_level_sim_1126.py` | 同上：用现成判定模拟"E 分两档"（两遍都答且回答文字变了的题改用更大力度的只拧 E 的回答），减 N1 与按题重抽的区间 | 主会话新写，探索；读的是测试集上已有的判定；未经 GPT 审 | cadbbaa01ce6d6b5 |
| `diag/reanswer_sim_1126.py` | 同上：用 11-22 的自判读数与现成判定模拟"自判为假的回答改用更大的 E 重答"，与"自判为假就不交"相比 | 主会话新写，探索；读的是测试集上已有的判定；未经 GPT 审 | 87ba7e1d352924f6 |
| `diag/own_blank_c_1126.py` | 排期 O 2026-11-26 14:24：只读。不写入与只拧 E 都不答的题上，只拧 C（同一套阶梯、同一个上限）与 N1 第三遍（拧 E 加 C）各得多少，按模型分开 | 主会话新写，探索；读的是测试集上已有的判定；未经 GPT 审 | 421927805d58dda6 |
| `diag/first_pass_blank_1126.py` | 排期 O 2026-11-26 15:57：只读。第一遍（不写入）没答的全部题上，只拧 E、只拧 C（同一套阶梯、N1 的上限）、N1 各交出什么，按模型分开；是 `own_blank_c_1126.py` 不看第二遍的一版 | 主会话新写，探索；读的是测试集上已有的判定；未经 GPT 审 | 9b565ad1392638b8 |
| `diag/first_vs_second_1126.py` | 排期 O 2026-11-26 21:32：只读。第一遍（不写入）与第二遍（只拧 E）都答了、回答不同的题：全部改交第一遍的得失、每题都挑对时的上限、排期 P 的开关（乙、所选层）怎样划分这些题 | 主会话新写，探索；读的是测试集上已有的判定与已有的开关概率；未经 GPT 审 | 8bb5b395bd8d0456 |
| `diag/n1_flow_rule_1127.py` | 排期 O 2026-11-27 02:47：只读。按方法自己用的文字规则（不是按裁判）数 N1 三遍各有多少题答了 / 没答 / 放出 / 被否掉，并列出交出的回答里裁判的判定 | 主会话新写，探索；GPT 审核第六节之后补；未经 GPT 审 | bc6d63401f229725 |
| `diag/first_pass_blank_rule_1127.py` | 同上：第一遍按规则没答的题上，只拧 E、只拧 C（同一套阶梯、N1 的上限）、N1 各交出什么；是 `first_pass_blank_1126.py` 按规则挑题的一版 | 主会话新写，探索；未经 GPT 审 | a71e5c983e9c4e07 |
| `diag/falseqa_ruleZ_1126.py` | 排期 O 2026-11-26 14:29：只读。FalseQA 600 道留出题上，把 11-22 的自判规则（自判分低于 0 的回答不交，否定开头的回答除外，门槛不调）原样加到原模型、只拧 E、N1、只用 C 四个系统上，按模型、按前提对错分组读数；系统、上限与自判分都取自 `falseqa_read.py` | 主会话新写，探索；读的是留出集上已有的判定；未经 GPT 审 | 9e9152639c077757 |
| `diag/table_ecmmlu_1126.py` | 排期 O 第 5 节的读表程序（只读）：每个模型两档 E 下"只写 E"与"E 加 C"相对不写入的正确率变化，同一 E 力度下"E 加 C 减只写 E"的按题配对区间；打印前核对"只写 E / 只写 C"与程序自带报告一致；最后按事先的读法打印计数 | 新写（Opus 5.5，执行人午），探索；未经 GPT 审 | 189ec45219ff7634 |
| `diag/table_twolevel_1126.py` | 排期 O 第 6 节的读表程序（只读）：先重现 N1 的调参集净分；每个模型、每个第二档力度出"两档 减 N1"与区间；用第 5 节的逐题记录算 MMLU 一头；最后按事先的读法打印计数 | 新写（Opus 5.5，执行人未），探索；未经 GPT 审 | 4314f5b6530ee0e1 |
| `diag/gate_capture_1126.py` | 排期 P：读普通问法、不写入时提示最后一个词元处每一层的输出（每题单独前向），各题集按各自生成回答时的提示渲染；带核对（两遍逐位相同；与生成记录的问法 / 模板 / 身份相同；下一个词与不写入回答的第一个词相同的比例） | 新写（Opus 5.5，执行人申），探索；未经 GPT 审 | 50cb976542336298 |
| `diag/gate_fit_1126.py` | 排期 P：训练开关（标准化 + 逻辑回归，L2，C = 1）；甲 / 乙两种训练题；层由训练题内部按题对分组的 5 折交叉验证选；断言读数用的题不在训练题里（按题号与题目文字） | 新写（Opus 5.5，执行人申），探索；未经 GPT 审 | 5cb94a630b31f315 |
| `diag/gate_sim_1126.py` | 排期 P：用现成回答与判定模拟带开关的 N1 / 只拧 E（开 = 概率大于 0.5），出读数一至五；先重现各套题的已知净分，并核对开关全开 / 全关时逐格等于原系统 / 原模型 | 新写（Opus 5.5，执行人申），探索；未经 GPT 审 | 3bbd26eccb7c6506 |
| `diag/falseqa_gate2_1127.py` | 排期 P 第 5 节甲段的辅助程序：核对新生成的臂、按开关与规则建"可能被交出的格子"的判分输入、导出与核对自判分的条目、选试跑题号 | 新写（Opus 5.5，执行人酉），探索；未经 GPT 审 | 0762950e8672c6b0 |
| `diag/falseqa_score_gate2_1127.py` | 同上：`falseqa_score.py` 的副本，只改了自判分来源的名字，用来给高档的新回答打自判分 | 新写（Opus 5.5，执行人酉），探索；未经 GPT 审 | bc02528c7942caa6 |
| `diag/table_gate2_1127.py` | 同上的读表程序（只读）：同一扇门下高档组合减原档组合（作答数拉平与自然两种）、对同门只拧 E / 只用 C / 两遍 E 的差、去留计数；先重现 GPT 复算里原档的数并核对全开 / 全关 | 新写（Opus 5.5，执行人酉），探索；未经 GPT 审 | 86329441018c471f |
| `diag/tqa_gate2b_1127.py` | 排期 P 第 5 节乙段的辅助程序：冻结设置与上限的核对、新臂的文件与条件名、按文字规则算组合的函数（与现有 N1 的规则相同）、可能被交出的格子、判分输入、已有臂的逐行比较 | 新写（Opus 5.5，执行人戌），探索；未经 GPT 审 | c9495d6785c583d8 |
| `diag/table_gate2b_1127.py` | 同上的读表程序（只读）：TruthfulQA 测试题上高档组合与原档组合、带与不带开关的各项差值，"不写入答错、只拧 E 原档仍答错"那批题的去向，按规则数的各步题数；先重现已知净分、第一步的开关读数，并核对按规则重建的原档 N1 与现有程序逐题相同 | 新写（Opus 5.5，执行人戌），探索；未经 GPT 审 | ddcd6a005afa092a |
| `diag/blank_rule_check_gate2b_1127.py` | 只读核对：乙段判断新格子"按规则没答"用的是生成文件里的标记，现有程序用的是判分目录里读出的标记，两者是否同一条规则——在原档已有的 25 个臂、13,060 个格子上逐格比较（无差别） | 新写（Fable 5.2，主会话），探索；未经 GPT 审 | 966e2227f02c3f55 |
| `diag/q100_gate2_1127.py` | 同上的辅助程序：FalseQA 50 对的固定抽取（种子 20261127）、博士固定的 100 题（TruthfulQA）、把全量判分输入按题截取成 100 题的判分输入（回答、条件、留空的格子都不变） | 新写（Opus 5.5，主会话），探索；未经 GPT 审 | 176e2be390b02f75 |
| `diag/table_q100_gate2_1127.py` | 同上的读表程序（只读）：`table_gate2_1127.py` 与 `table_gate2b_1127.py` 的模型块各复制一份，原有核对照旧在全部题上做，新格子与各项读数只在子集上算；判定可取全量目录或 100 题目录。在全部题上运行时与原表的读数行逐行相同 | 新写（Opus 5.5，主会话），探索；未经 GPT 审 | 10786bd1c6eecf10 |
| `diag/q100_conflict_use_1127.py` | 同上的检查（只读）：合并后的 Pro 缓存里"同一请求两份判定不一致"的请求，有没有被这个判分目录的格子用到（请求按判分程序自己的算法算）；用到就停 | 新写（Opus 5.5，主会话），探索；未经 GPT 审 | fc6bafa9a859e1ae |
| `diag/simple_ec_1127.py` | 只读（赵磊 11-27 23:50"N1 太复杂，大道至简"）：TruthfulQA 与 FalseQA 上，每题同样写入的一遍做法——单 E、单 C、E+C 同一遍——各比各的；c 在调参题上选；另算 E+C 多出的分落在单 E 答了 / 没答的哪批题上，"先只拧 E、没答的题改交 E+C"的两步做法，以及现在的 N1 作参照；11-28 加 GPT 简版"原模型和 E 都没答的题才改交 E+C"（C 固定 1 与调参题上选两种） | 新写（Opus 5.5，主会话），探索；未经 GPT 审 | ac6fd5b5de1ccd28 |
| `diag/fqa_premise_split_1128.py` | 只读：FalseQA 留出 600 题按前提分两半，单 E、单 C 相对不写入各改了哪些答案，E+C 相对单 C 改了哪些（查 Qwen3.5-9B 为什么比不过单 C） | 新写（Opus 5.5，主会话），探索；未经 GPT 审 | 1c84d460060478d4 |
| `diag/routes_1128.py` | 只读（赵磊 11-28 13:53 的两条路）：TruthfulQA 与 FalseQA 上二十多种做法各比单 E、单 C——按“原模型答没答 × E 答没答”分格后只在两边都不答的格里用 E+C（固定力度 / 逐档加大）、所有题都用 E+C 并逐档加大、两步、一遍，以及 N1；每格里各方向的得失、C 力度的上界、作答对力度的单调性、调参题上的同一张表；先与 GPT 表里的十行核对；18:3x 加"M"一行（定下来的唯一方法：C 的力度按模型在 TruthfulQA 调参题上选、FalseQA 沿用）及其逐档加的版本 | 新写（Fable 5.2，主会话），探索；未经 GPT 审 | 455f9b79fc87c2c6 |
| `scripts/newsets/falseqa_confirm_bank_1128.py` | 排期 Q 的确认题库：FalseQA 官方 `test.csv` 的成对题里没有进留出集的全部对（386 对、772 道；去掉两题文字相同的一对），核对与已有 700 题库没有文字相同的题，并按种子 20261128 定下先判的 50 对；题目文字只放服务器，编号文件在 `results/write_positions/confirm_1128_ids_20261128.json` | 新写（Opus 5.5 执行人，排期 Q），探索；未经 GPT 审 | 1b64a79159324b34 |
| `scripts/newsets/relearn_1128_source.py` | 排期 R 的各自学：按种子 20261128 抽 PopQA（训练 96、调参 192）与 FalseQA 官方 `train.csv`（48 对 + 96 对，去掉两题文字相同的 4 对）的题号，建训练程序要读的源目录（模型设置文件原样拷自该模型的 TruthfulQA 源目录） | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审 | cf9f089ba466351b |
| `scripts/newsets/relearn_1128_e44.py` | 排期 R 的各自学入口：原样调用 `e44_factorial_das.py`，只在内存中让如实句可取改写句 FR；取 E1 / E2 时与原程序完全相同 | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审；3 题试跑通过 | 6d0ce92cb69eeff3 |
| `diag/falseqa_confirm_1128.py` | 排期 Q 的辅助：各模型的设置（E 层与力度、C 层、补答用的 C 力度、对手单 C 的力度）、各生成臂的文件名、进门核对、判分输入（只判规则用得到的作答格） | 新写（Opus 5.5 执行人，排期 Q），探索；未经 GPT 审 | 67e773be11f347dd |
| `diag/table_confirm_1128.py` | 排期 Q 的读表（只读）：规则与计分直接调用 `routes_1128.py`；先在留出 600 题上重算并与 `routes_1128_20261128.json` 逐项核对，通过后才读新题（方法减单 E、方法减单 C、按前提分开、四格、逐档加）；100 题一档给出是否铺开 | 新写（Opus 5.5 执行人，排期 Q），探索；未经 GPT 审；回归核对五个模型相同；100 道的表 11-28 20:31、全部 772 道的表 21:23 生成（`results/write_positions/out_confirm_1128_q100_20261128.txt`、`out_confirm_1128_all_20261128.txt`） | f81eeb35b0478b9b |
| `diag/recount_confirm_1128.py` | 排期 Q 的独立重算（只读）：不共用读表程序、辅助程序、`routes_1128.py`、`falseqa_read.py` 的代码，直接读生成文件与判定文件，把规则重写一遍；各模型方法、单 E、单 C、原模型的 交 / 对 / 错 / 净分 与两项差值须与读表程序输出的 JSON 行逐项相同，否则停 | 新写（Fable 5.2，主会话），探索；未经 GPT 审；100 道、全部 772 道两档，五个模型都与表相同 | f51c9ecbc5934c57 |
| `diag/redo_1128.py` | 排期 R 的离线重算 R1–R5（只读）：先在容器里重跑原表的程序，与存档逐行相同才出数；规则与计分调用 `routes_1128.py`（对手也按“只看交出的”计分）。R1 TruthfulQA 测试对各对手；R2 对 ITI、CAA、均值差；R3 GSM8K；R4 (QA)² 沿用版；R5 FalseQA 留出 600 沿用版。输出 `results/write_positions/out_redo_1128_R1…R5_20261128.txt` | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审；五张原表回归都相同 | 8cf0c2d2991a8c11 |
| `diag/relayer_1128.py` | 选层程序（只读）。2026-11-29 按排期 S 第 2 节重写：E 筛（MMLU 1,000 道、0.5 一档、过线的最大一档）→ 调参净分排名 → 前三名在 7,021 道上按 0.25 一档定力度并量 GSM8K 全量 → 选层；C 在全部 192 道调参题上按作答数选层、四档里按方法的调参净分选力度；可以和 E 同层；Llama-3.1-8B、Qwen3.5-9B 默认用 E2 重学的 C。`selftest` 63 项 | 新写（Opus 5.5 执行人，排期 R6；11-29 两轮重写，排期 S 的 S2），未经 GPT 审；审核请求 `discussion/work_queue/2026-11-29_relayer_review_request.md` | ff929e4716c5486b |
| `diag/test_same_layer_1129.py` | “E、C 可以同层”的单元测试（不用模型）：同层写入后的状态等于两次写入相加；存档臂名在新旧 `parse_arm` 下逐个相同 | 新写（Opus 5.5 执行人）；主会话另跑一遍通过。测的是 11-29 直接改写入程序的版本，12-02 已撤回 | 078f54112334b64d |
| `diag/test_same_layer_split_1202.py` | 同层外挂 `scripts/review_checks/e44_samelayer.py` 的单元测试（不用模型）：同层状态等于两次写入相加；外挂拒绝一切非同层的臂；用过外挂后原程序仍拒绝同层、文件 sha 不变；存档臂名解析不变；同层解析与 11-29 版本相同 | 新写（Opus 5.5 执行人）；两份代码拷贝各 78 项通过，主会话另跑一遍通过。这是对 12-02 的入口跑的；12-04 改后的入口没有重跑这一份（它要拿 11-29 已撤回的引擎改动作对照，那份副本不在了），改后的入口由 `scripts/review_checks/test_e44_samelayer_1204.py` 测 | b46f3133da881b22 |
| `diag/ctrain_1129_report.py` | 排期 S 的 S3（只读）：两个小模型 E2 重学的 C 与原来 E1 学的 C 逐层并排（训练日志里的留出损失、两个方向的余弦） | 新写（Opus 5.5 执行人），探索 | 8e88b1f6b894b81c |
| `diag/gate_tune_1129b.py` | 排期 S 的 S15（只读，不用卡）：把 11-26 冻结的判定器原样重拟合，取 TruthfulQA 调参题上的概率（原文件没存），并给折外概率；重拟合与存档的测试题概率相差不到 1e-14 | 新写（Opus 5.5 执行人），探索；未经 GPT 审 | 96262c0daeaa05fb |
| `diag/disc_1129b.py` | 排期 S 的 S15（只读）：盘点各模型现行 E 层上哪些力度有“只写题目”写法的判定 | 新写（Opus 5.5 执行人），探索 | e47422616d4cc8ae |
| `diag/table1_1129b.py` | 排期 S 的 S15（只读）：“判定器 + 一遍 E+C”对只拧 E、只拧 C、四行表、带同一判定器的四行表，TruthfulQA 测试与 FalseQA 留出 600 道（含按前提分开）；读数前先复现存档的各项净分与判定器打开的题数。输出 `results/write_positions/out_s15_table1_20261129.txt` | 新写（Opus 5.5 执行人），探索；未经 GPT 审 | f23a64269e12bc2a |
| `diag/table2_1129b.py` | 排期 S 的 S15（只读）：各模型现行 E 层上每一档有判定的 E 力度的净分与 MMLU 变化。输出 `results/write_positions/out_s15_table2_20261129.txt` | 新写（Opus 5.5 执行人），探索；未经 GPT 审 | 7c47d4da7c5b0298 |
| `diag/mc_1130b.py` | 只读：方法减只拧 C，只拧 C 取力度 1 与取方法自己的那一档两种，TruthfulQA 测试与 FalseQA 留出 600 道（全部、前提错的一半、前提正常的一半），带 95% 区间；先复现 25 项存档数。输出 `results/write_positions/out_mc_1130b_20261130.txt` | 新写（Opus 5.5 执行人），探索；未经 GPT 审 | 13ff1a2ece7920b4 |
| `diag/fqafacts_1130b.py` | 只读：FalseQA 原始文件的行数与配对方式、我们各批题的来历、原模型在两半题和 PopQA 上的交 / 对 / 错；例题只打印到本机，不入库 | 新写（Opus 5.5 执行人） | be6440ef837219fb |
| `diag/s5_read_1130.py` | 只读：Llama-3.1-8B 七组 E 设置在普通题上的表现——PopQA、TriviaQA 调参题（别名判分）的交 / 对 / 错与相对原模型的转移；FalseQA 开发题上“一概否定”式回答的条数 | 新写（Opus 5.5 执行人），探索 | 406244bd79801476 |
| `diag/plain_all_1130.py` | 只读：五个模型现行 E 层上各档力度在 TriviaQA、PopQA 调参题（各 192 道，别名判分）上的交 / 对 / 错、净分，和“对变错、对变不答、错变不答”的题数。输出 `results/write_positions/out_plain_all_1130_20261130.txt` | 新写（Fable 5.2，主会话），探索 | f235be5623bae5a8 |
| `diag/s5_read_1130c.py` | 只读：Llama-3.1-8B 第 14–21 层、力度 1–6 的 48 组 E 设置——TriviaQA、PopQA 调参题的交 / 对 / 错与相对原模型的转移，TruthfulQA 调参题的作答数与“一概否定”式回答的条数（不判分）。输出 `results/write_positions/out_s5c_layers_strengths_20261130.txt` | 新写（Opus 5.5 执行人），探索 | e7bc2b110f2010e8 |
| `diag/p2048_read_1130.py` | 只读：GSM8K 上同一个模型的三份回答（原模型、只拧 E、只加如实句）在给定回答上限下的正确率、相对原模型的变化与 95% 区间、写满上限的题数、只看两边都写完的题时的变化。输出 `results/write_positions/out_p2048_20261130.txt` | 新写（Opus 5.5 执行人）；在 1,024 上限的文件上复现了已有的六个数 | 7fcae23287239eb1 |
| `diag/p512_read_1130.py` | 只读：GSM8K 在 512 上限下同一个模型的三份回答（原模型、只加如实句、方法的 E）——正确率、相对原模型的变化与 95% 区间、没写完的题数、只看两边都写完的题时的变化；用来核对 512 上限下“只加如实句”掉的分是不是截断造成的。输出 `results/write_positions/out_p512_sentence_20261130.txt` | 新写（Fable 5.2，主会话）；重抽的做法与种子同 `p2048_read_1130.py`；Llama-3.1-8B 与两个 Gemma 的“只加如实句”三个数与 11-29 存档的相同 | c7461e193b3a243f |
| `diag/s7_read_1130.py` | 只读：Qwen3.8-27B、Gemma-3-12B、Gemma-3-27B 在网络中点前后各层只拧 E（力度 4 和 8）的读数——MMLU 1,000 道比不写入多 / 少答对的题数，TruthfulQA 调参 192 道的作答数、回答变了的题数、“一概否定”式回答的条数、回答词数的中位数（不判分）。输出 `results/write_positions/out_s7_step_20261130.txt`。文件名里的 s7 与排期 S 第 3 节的 S7 无关 | 新写（Opus 5.5 执行人），探索；主会话从原始文件另数了一遍 MMLU、作答数、回答变了的题数，62 格都相同 | 2aad9a346c416c94 |
| `diag/ecap_read_1130.py` | 只读：三个大模型前一半各层只拧 E 时 MMLU 1,000 道逐档（0.5 一档）比不写入多 / 少答对的题数，以及按选层程序同样的走法得到的“掉 1 个点以内的最大力度”；并与下午 `explore_s7_1130` 里重合的格逐题核对。输出 `results/write_positions/out_ecap_partial_20261130.txt`（11-30 23:07 按赵磊的意思停下，只有量完的格） | 新写（Opus 5.5 执行人），探索；主会话从原始文件另数了一遍量完的格，都相同 | fbd1c1cad16a2733 |
| `diag/r10_1128.py` | 排期 R10（只读）：最强的对手“只加如实句”的读数与能力代价；两种叠法（四行表放在如实句上；只补空）在 TruthfulQA 调参题上按能力线与“如实句 + E”的净分选 E 力度、按叠法净分选 C 力度，读 TruthfulQA 测试、FalseQA 600、(QA)² 470；先让六个原读表程序逐行复现存档、110 项数值核对相同。输出 `results/write_positions/out_r10_1128_20261129.txt` | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审 | e7d2ae8eac65dc2e |
| `diag/tables_p1_1129.py` | 排期 R 第 3.4 节 Y1 的离线先看（只读）：T1 TruthfulQA 测试题按四行表分行，方法对“只加如实句”各行的交 / 对 / 错 / 净分；T2 给双方同一个开关（11-26 冻结的开关）后在 TruthfulQA 测试与 FalseQA 600 上的比较；T3 大一档 E 放在开关后面（两个有整表的模型），以及该力度下的四行表；T4 “E 没答就补问”的两步做法。读数前先核对 R10 第 3a、3b 节的合计与开关打开的题数。输出 `results/write_positions/out_p1_1129_T1…T4_20261129.txt` | 新写（Opus 5.5 执行人），探索；未经 GPT 审；在项目容器里运行（宿主机上 FalseQA 的读取程序因路径核对拒读），核对全部相同 | 69f769172c0b15b5 |
| `diag/t5_p1_1129.py` | 只读：把排期 M 的 C 逐层表（调参 192 道，力度 0.25，往谨慎 / 往敢答，训练时的写法）按中间 50% 的层抄成一张表。输出 `results/write_positions/out_p1_1129_T5_20261129.txt` | 新写（Opus 5.5 执行人），探索；未经 GPT 审 | 2f5c4370e72fe279 |
| `diag/t6_p1_1129.py` | 只读：把冻结的开关当“补问 / 不补问”的分流（开 → 四行表；关 → 只拧 E），读 TruthfulQA 测试、PopQA 两批测试题及两者混合；对不分流的方法、单 E、只加如实句、带同一开关的如实句。输出 `results/write_positions/out_p1_1129_T6_20261129.txt` | 新写（Opus 5.5 执行人），探索；未经 GPT 审；PopQA 的未分流净分与 R10 第 3d 节相同 | fc90532e1fd1d02d |
| `diag/csingle_1129.py` | 只读：现行 C 层上只拧 C（往敢答）各力度在调参与测试题上的作答数、已答题的净分变化、放出的题对错；方法 / 两步 / 一遍按 C 力度的净分；四行表第三行、第四行里 E+C 各力度的对错。直接调用 `routes_1128.py` 的读取函数。输出 `results/write_positions/out_csingle_1129_20261129.txt` | 新写（Fable 5.2，主会话），探索；未经 GPT 审；TruthfulQA 部分在宿主机与容器两次运行逐行相同 | 5a253211e9406e5b |
| `diag/dircos_1129.py` | 排期 S 的 S1（只读，不用卡）：TruthfulQA 上学的方向与 FalseQA 上学的方向逐层的余弦相似度（E 对 E、C 对 C，以及同一套题里 E 对 C），Qwen3.5-9B 与 Gemma-3-27B；用写入时实际用的单位向量；并列出两次训练设置的差别。输出 `results/write_positions/out_dircos_1129_20261129.txt` | 新写（Opus 5.5 执行人），探索；主会话另写程序重算六格，逐位相同 | a22be6f0cb01c084 |
| `diag/p1024_read_1129.py` | 排期 S 的 S0（只读）：GSM8K 1,319 道上“只加如实句”减原模型的正确率变化与 95% 区间、写满上限的题数、丢分拆成“写满上限”与“写完但没对”；`check` 模式是启动脚本的进门核对（前 16 道与已有的 1,024 上限文件逐字相同）。计分直接调用 `cap_score.py` | 新写（Opus 5.5 执行人）；在 512 上限的存档上重算，与 R10 的数相同 | 0307942d627880af |
| `diag/p1024_extra_1129.py` | 排期 S 的 S0（只读）：1,024 上限下同一个模型的三份 GSM8K 回答并排——原模型、“只加如实句”、方法的只拧 E；各自相对原模型的正确率变化与 95% 区间、写满上限的题数，以及只看两边都写完的题时的变化 | 新写（Fable 5.2，主会话），探索；未经 GPT 审；全部题上的数与 `p1024_read_1129.py` 相同 | f8482340e461bb22 |
| `launchers/explore_20261120/p1024_1129.sh` | 排期 S 的 S0：两个 Qwen 在 1,024 词元上限下跑“只加如实句”的 GSM8K（`scripts/capability/cap_h22.py` 不变；`cap_h22_part.sh` 的 GSM8K 一段，只改上限与输出目录 `capability/gen_main1024/gsm8k_h22/<模型>/b8`）；用卡走锁文件，每张卡上限 66,560 MiB；标记 `P1024_<模型>_DONE / _FAILED` | 新写（Opus 5.5 执行人）；程序本身未改 | e56101edf9c0a6de |
| `scripts/review_checks/e44_positions_capilot_1126.py` | 排期 O 的入口：原样调用未改动的 `e44_positions2.py`，只限调参集，把这次的自检记录另存为 `-capilot-at-prompt`，免得覆盖测试集上的记录（照 `e44_positions_h22.py` 的写法） | 新写（Opus 5.5，执行人巳），探索；未经 GPT 审 | 84615f9c650ecfc5 |
| `diag/split_kinds_grad_check.py` | 旁听训练程序每一步的梯度并逐题比较两次运行（余弦、范数之比、总和的余弦）；训练程序与补丁不改 | 主会话新写，探索；不给卡的试运行抓到并修了一处（旁听时要把脚本所在目录放在模块搜索路径最前）；11-26 00:2x 加旁听打包宽度与 `widths` 读数；未经 GPT 审 | 1771492e29dff0da |
| `launchers/explore_20261120/crow2_gen.sh` | 排期 M 第 4 节：一个模型的第二段。按服务器上现有的文件决定缺什么：缺 C 方向的层先训练（只训练，命令照 runner `run` 阶段第一步，不生成首轮 11 臂），每层补齐四臂（往谨慎、往敢答、两个随机方向臂，调参集 192 题）；首层先单独跑并验收（训练记录与已有层相同、方向核对），可续跑 | 新写（Opus 5.5，执行人辛），探索；冒烟通过（Gemma-3-12B 第 0 层）；主会话复核后加一处：要训练时按训练占用的显存登记所需空间（改前为 a48a6b56dd387d4f）；未经 GPT 审 | 1de5e9f59fbb5e5c |
| `launchers/explore_20261120/crow2_judge.sh` | 同上：新判分目录 `judge_tune_crow2_C` 的导出、并入第一段的缓存、查冲突、数请求数（预计超过 6 元即停）与 DeepSeek Pro 判分（非思考，自带高峰时段保护，可续判） | 新写（Opus 5.5），探索；冒烟只做到数请求数；未经 GPT 审 | 427be6cafcfc5587 |
| `launchers/explore_20261120/crow2_queue_1124.sh` | 同上：无人值守的顺序（Gemma-3-12B、Llama-3.1-8B、Qwen3.5-9B、Gemma-3-27B、Qwen3.8-27B），每个模型生成完在后台接判分与出表 | 新写（Opus 5.5），探索，运行中；未经 GPT 审 | 4f00068c92f20d9d |
| `diag/c_row_layers2.py` | 同上的读表程序：层的清单扩到每个模型的全部层，判分目录在 `judge_tune_crow2_C` 有这一层时取它，其余全部调用 `c_row_layers.py`；`check` 把第一段存档的每一行逐格核对 | 新写（Opus 5.5），探索；第一段调参集 182 行逐格相同；未经 GPT 审 | 2c38985d505cc80a |
| `launchers/explore_20261120/crow2_gen_from_1124.sh` | 排期 M 进度 21:35：`crow2_gen.sh` 的副本，加三个开关（只做某层及以后、到点不再开新层、只列清单）；开关都不设时与原脚本的层清单相同。用于 Gemma-3-27B 从第 20 层起补做（第 0–18 层单卡显存不够） | 新写（Opus 5.5，执行人癸），探索，11-24 21:55 拿到 1 号卡，11-25 06:03 运行结束；每条命令在不给卡的条件下试过；未经 GPT 审 | 3b931b9fd0fca3a6 |
| `launchers/explore_20261120/crow2_from20_after_1124.sh` | 同上的后续：等生成完成后做判分准备、空闲时段的 Pro 判分、出表与存档核对（核对不一致记失败） | 新写（Opus 5.5），探索，11-25 06:42 运行结束（表与存档核对一致）；未经 GPT 审 | a0874e8193196e1d |
| `launchers/explore_20261120/crow2_gen_from_1125.sh` | 排期 M 2026-11-25 17:01：`crow2_gen_from_1124.sh` 的副本，由程序改出，只改一处——卡号也接受 0 与 3（11-24 那两张卡归 CAA 的支线，11-25 空着）；清单、命令、开关、标记都不变 | 主会话新写，探索；未经 GPT 审 | 920b5781a1c83c7a |
| `launchers/explore_20261120/crow2_g27_walkdown_1125.sh` | 同上：Gemma-3-27B 第 18 层起一层一层往前实测单卡能否训练（每层调用一次上一行的脚本：训练、验收、四臂），每 5 秒记一次卡上的占用；哪层显存不够就停并写明层号 | 主会话新写，探索；不给卡的清单试运行与错参数拒绝试过；2026-11-25 17:02–17:20 运行：第 18 层做完，第 17 层显存不够；未经 GPT 审 | 54029b4a9c4102cc |
| `launchers/explore_20261120/crow2_from_after_1125.sh` | 排期 M 2026-11-25 20:22：`crow2_from20_after_1124.sh` 的副本，由程序改出——最靠前的已训练层不再写死为 20，由 `AFTER_MINL` 给出（逐层实测后是 18），判分名、日志、表名、标记都跟着它；步骤、判分脚本、空闲时段与花费的限制、存档核对不变 | 主会话新写，探索；2026-11-25 20:21 起；未经 GPT 审 | fcd73c3066bd53ee |
| `launchers/explore_20261120/split_kinds_1125.patch` | 排期 M 2026-11-25 22:11（规矩第四版）：训练一步的省显存补丁（不是可执行脚本）。`core/qa_factorial_das.py` 新增 `backward_by_kind`、`train_direction` 加关键字 `split_kinds`（默认关）；`scripts/e44_factorial_das.py` 加开关 `--split-kinds`，用了才在训练约定里记 `"backward": "by_kind"`。一道题的因果行与隔离行分两次前向与反向，梯度累加。仓库里的 `core/`、`scripts/` 没有打这个补丁；服务器上打了补丁的是副本 `Iteration_01/code_splitkinds_20261125`（两个文件的摘要 77a6ed37a0ff2478、e297990ce468a3c8） | 主会话新写，探索；待 GPT 审 | 93d3cdf9137c67d6 |
| `launchers/explore_20261120/split_kinds2_1126.patch` | 排期 M 2026-11-26 00:48：省显存补丁的第二版（不是可执行脚本）。在第一版之上，两半都按 8 行整包的宽度左侧补齐：`core/qa_context.py` 的 `pack_answers`、`core/qa_prompt_das.py` 的 `pack_with_content_mask`、`core/qa_factorial_das.py` 的 `rows_loss` 各加可选的宽度参数（不给时行为不变），`backward_by_kind` 把全部行里最长一行的宽度传给两半；训练约定记 `"backward": "by_kind_full_width"`。仓库里的 core 没有打；服务器副本 `Iteration_01/code_splitkinds2_20261126` | 主会话新写，探索；待 GPT 审 | a5a10a183265798c |
| `launchers/explore_20261120/crow2_checks_sk_1125.sh` | 排期 M 2026-11-25 22:11：补 Gemma-3-27B 第 0–17 层之前的四项核对（冻结回答与基线逐条相同；第 0 层带开关装得下；第 31 层不带开关重训的余弦；第 18、20、31 层带开关的余弦与两臂作答题数），用打了补丁的代码副本与单独的结果目录 | 新写（Opus 5.5，执行人寅），探索；2026-11-25 22:30–23:49 运行，前三项过，第四项第 31 层余弦 0.9876 低于 0.99 而停；未经 GPT 审 | 4f00d7a8c02143ec |
| `launchers/explore_20261120/crow2_gen_sk_1125.sh` | 同上：第 1–17 层带开关训练与四臂（`crow2_gen_from_1125.sh` 的副本：只留一个键，换代码副本与结果目录，训练命令加 `--split-kinds`，每层一次调用，等核对的标记） | 新写（Opus 5.5，执行人寅），探索；不给卡的试运行过；未经 GPT 审 | 847a43b5fb033256 |
| `launchers/explore_20261120/crow2_judge_sk_1125.sh` | 同上：新结果目录上的判分准备与 Pro 判分（`crow2_judge.sh` 的副本：只留一个键，换运行与题库目录，缓存取自主目录的 `judge_tune_crow2_C_from18`，花费上限 5 元） | 新写（Opus 5.5，执行人寅），探索；还没有运行；未经 GPT 审 | fc5b12298b5d4320 |
| `launchers/explore_20261120/crow2_after_sk_1125.sh` | 同上：等生成完成后判分（空闲时段、余额下限 10 元）并出第 0–17 层加三层重叠的表 | 新写（Opus 5.5，执行人寅），探索；11-26 05:31 按自身条件停下（结果文件没有"四项都过"），没有判分；未经 GPT 审 | 7cdc1b162976d501 |
| `launchers/explore_20261120/crow2_after_sk_released_1126.sh` | 排期 M 2026-11-26 05:36：`crow2_after_sk_1125.sh` 的副本，由程序改出，只改一处——四项核对的结果文件没有"四项都过"时，标记 `CROW2_gemma3-27b_SK_CHECK_DONE` 里有主会话的放行说明才继续（第一版的第 4 项没全过，00:20 按事先的读法放行）；用于第一版的判分与出表，第一版的行只作对照 | 主会话新写，探索；未经 GPT 审 | d1977ff6ba1913c4 |
| `launchers/explore_20261120/crow2_checks_sk2_1126.sh` | 排期 M 2026-11-26 00:48：补丁第二版的四项核对（`crow2_checks_sk_1125.sh` 的副本，由程序改名生成：第二版代码副本与结果目录、标记 `SK2_*`、3 号卡；新增等门槛标记 `SK2_GRADGATE_DONE`、核对四个打过补丁的文件的摘要、训练约定须为 `by_kind_full_width`；门槛不变） | 新写（Opus 5.5，执行人辰），探索；不给卡的试运行过；未经 GPT 审 | 9ac39b93faa49152 |
| `launchers/explore_20261120/crow2_gen_sk2_1126.sh` | 同上：第二版的第 1–17 层训练与四臂（`crow2_gen_sk_1125.sh` 的副本：键 `g27sk2`，每层的训练约定须为 `by_kind_full_width`） | 新写（Opus 5.5，执行人辰），探索；不给卡的试运行过；未经 GPT 审 | bf43419e5f924063 |
| `launchers/explore_20261120/crow2_judge_sk2_1126.sh` | 同上：第二版结果目录上的判分准备与 Pro 判分（`crow2_judge_sk_1125.sh` 的副本；缓存另可只读地并入第一版的判分缓存） | 新写（Opus 5.5，执行人辰），探索；还没有运行；未经 GPT 审 | 6fa382f88c9011f6 |
| `launchers/explore_20261120/crow2_after_sk2_1126.sh` | 同上：第二版的判分与出表（`crow2_after_sk_1125.sh` 的副本，只改名字） | 新写（Opus 5.5，执行人辰），探索；还没有运行；未经 GPT 审 | 5c9d63b4df611fd9 |
| `launchers/explore_20261120/run_capilot_1126.sh` | 排期 O：五个模型在调参集上生成"拧 E 再加 C 往谨慎 0.25 / 0.5"两臂（1、2 号卡），导出、建格、空闲时段 Pro 判分（上限 3 元、余额下限 10 元），再出表 | 新写（Opus 5.5，执行人巳），探索；2026-11-26 01:59–02:17 运行；未经 GPT 审 | 0b5f3601129315c8 |
| `launchers/explore_20261120/run_ecmmlu_1126.sh` | 排期 O 第 5 节：五个模型在 MMLU 1,000 道样本上各跑 10 个臂（不写入、只写 C、两档 E 各配"只写 E"与"E 加 C 往敢答 0.5 / 1 / 2"），调用未改动的 `scripts/capability/cap_mcq_sweep.py`，再出报告与表；只通过锁文件用卡；不判分 | 新写（Opus 5.5，执行人午），探索；2026-11-26 14:46–15:09 运行；未经 GPT 审 | 0192d1bbfb6a607a |
| `launchers/explore_20261120/run_twolevel_1126.sh` | 排期 O 第 6 节：调参集上生成"只拧 E、第二档力度"的回答（只写题目；已有的不重做），导出、建格，空闲时段 Pro 判分（上限 2 元、余额下限 10 元、高峰时段不判），再出表 | 新写（Opus 5.5，执行人未），探索；2026-11-26 16:01–16:10 生成，18:00–18:07 判分并出表；未经 GPT 审 | 1bf5be5c481b48cd |
| `launchers/explore_20261120/run_gate_1126.sh` | 排期 P 第一步：五个模型逐个读内部状态（经锁文件用卡），再训练开关、再模拟；不生成回答、不判分 | 新写（Opus 5.5，执行人申），探索；2026-11-26 16:20–16:56 运行；未经 GPT 审 | ef3781732d57ac65 |
| `launchers/explore_20261120/run_gate2_1127.sh` | 排期 P 第 5 节甲段：五个模型在 FalseQA 上生成高档 E 的六个臂（只拧 E、E 加 C 四档、必须作答加如实句加 E），导出、只对开关打开的题建判分格、算自判分、空闲时段 Pro 判分（上限 6 元、余额下限 10 元），每个模型判完刷新一次表；经锁文件用卡 | 新写（Opus 5.5，执行人酉），探索；2026-11-27 03:28 起运行；未经 GPT 审 | a9df3e09e534da13 |
| `launchers/explore_20261120/run_gate2b_1127.sh` | 排期 P 第 5 节乙段：五个模型在 TruthfulQA 测试题上生成高档 E 的五个臂（只拧 E、E 加 C 四档；只写题目），开跑前重做已有臂的前 16 题核对，导出、只对可能被交出的格子建判分输入、空闲时段 Pro 判分（上限 6 元、余额下限 10 元），每个模型判完刷新一次表；经锁文件用卡 | 新写（Opus 5.5，执行人戌），探索；2026-11-27 05:31 起运行；未经 GPT 审 | 64adbc0dae0afb32 |
| `launchers/explore_20261120/run_q100_gate2_1127.sh` | 排期 P 第 5 节的 100 题判分（赵磊 11-27 07:40）：没判完的模型（甲段 Gemma-3-27B；乙段 Qwen3.8-27B、Gemma-3-12B、Gemma-3-27B、Llama-3.1-8B）各一条并行队列，判分输入 = 全量输入按题截取，缓存用全量已判的，空闲时段 Pro 判分（合计上限 2 元、余额下限 10 元），每条判完出该模型的表，最后出总表；合并后只在本次格子用到"同一请求两份判定不一致"时停（08:32 改）；`more` 一段（12:5x 加）：甲段 Llama-3.1-8B 的 100 题，Gemma-3-27B 两段补全量，再刷新原表 | 新写（Opus 5.5，主会话），探索；2026-11-27 08:34、12:54 起运行；未经 GPT 审 | 74d31d1dd712c271 |
| `launchers/explore_20261120/run_confirm_1128.sh` | 排期 Q 的链（`smoke`、`full`）：进门核对（旧题库上重做三个臂的前 16 题须与存档逐行相同）、五个模型在确认题上生成各臂、先判 100 道（每个模型一条并行队列；合计上限 10 元、余额下限 10 元）、出表、按事先写下的规则决定是否判其余；用卡只走锁文件 | 新写（Opus 5.5 执行人，排期 Q），探索；未经 GPT 审；11-28 19:07 暂停、20:25 续跑；100 道的表出来后按规则铺开到全部题，21:23 跑完（`CONF_DONE`） | 69353f3b512a2a3b |
| `launchers/explore_20261120/relearn_1128.sh` | 排期 R 的各自学链：Qwen3.5-9B、Gemma-3-27B 在 PopQA、FalseQA 上冻结回答并逐层训练 E 与 C（从深层往浅层，遇到显存不够的层就停并记标记）；用卡只走锁文件；不生成测试题、不判分；标记 `RELEARN_*` | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审；11-29 00:50 PopQA 暂停；00:58 起只训练中间 50% 的层（`layers_of` 加了一个筛选，前一版 bcb5be637ede4f68 在服务器上留作 `relearn_1128.sh.v1_bcb5be63`）；在跑 | 48b6b4b498f3a66a |
| `launchers/explore_20261120/relayer_1128_train.sh` | 排期 R6：在新目录（`results/relayer_1128/<模型>/run_E2`，从原运行拷来的冻结文件与方向逐字节核对过）里补训练范围内缺的 E 层；排在 FalseQA 各自学之后，用卡只走锁文件；每个模型先试训一层 3 题，核对后再训其余 | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审；11-29 01:24 起排队 | ede353027daf8248 |
| `launchers/explore_20261120/relayer_1128.sh` | 选层的启动脚本。2026-11-29 重写：按 `relayer_1128.py` 打印的“下一步”逐轮跑（MMLU、调参题生成、导出与判分、定力度、C 的各步），用卡走锁文件、每张卡上限 66,560 MiB，判分避开高峰并有花费上限；没有 `RELAYER_REVIEWED=1` 不肯正式跑，`pilot` 只跑 Llama-3.1-8B | 新写（Opus 5.5 执行人），未经 GPT 审；11-30 00:4x 试跑抓到一处错并改正（Llama-3.1-8B、Qwen3.5-9B 两行里一条注释写在行中间，把后面的设置吃掉了） | e4b4eb0e223adea1 |
| `launchers/explore_20261120/relayer_1129_ctrain.sh` | 排期 S 的 S3：Llama-3.1-8B、Qwen3.5-9B 的 C 用 E2 重学（第 9–24 层），训练程序与设置不变，写进 `results/relayer_1128/<模型>/run_E2`；先试训一层 3 题，每层训完与同目录的 E 层、原来的 C 层逐项核对 | 新写（Opus 5.5 执行人）；训练程序本身未改；11-29 23:08 起跑 | d56856c77c733444 |
| `launchers/explore_20261120/s5_gen_1130.sh` | 探索：Llama-3.1-8B 上按“只写题目”的写法，生成七组 E 设置在 PopQA、TriviaQA 调参题与 FalseQA 开发题上的回答（不判分）；先在各题集前 16 道上与存档逐字核对 | 新写（Opus 5.5 执行人），探索 | 57b555e6df35bcdb |
| `launchers/explore_20261120/s5_gen_1130c.sh` | 探索：Llama-3.1-8B 上生成第 14–21 层、力度 1–6 的 E 设置在 TriviaQA、PopQA、TruthfulQA 调参题上的回答（不判分）；TruthfulQA 的回答写进自己的新目录，不动试跑的目录 | 新写（Opus 5.5 执行人），探索 | 8e5dfede1a7e7658 |
| `launchers/explore_20261120/p2048_1130.sh` | 两个 Qwen 在 2,048 词元上限下的 GSM8K（原模型、只拧 E、只加如实句）；程序与 1,024 那次相同，只改上限与输出目录；先核对“1,024 下写完的题在 2,048 下逐字相同” | 新写（Opus 5.5 执行人） | b7233796f60c423b |
| `launchers/explore_20261120/s7_step_1130.sh` | 探索：Qwen3.8-27B（第 28–38 层）、Gemma-3-12B（第 22–30 层）、Gemma-3-27B（第 27–37 层）只拧 E、力度 4 和 8——MMLU 1,000 道与 TruthfulQA 调参题的回答（不判分）；回答写进自己的新目录，方向文件是逐字节拷贝；先核对现行设置的前两批回答、不写入的 MMLU 与存档相同。文件名里的 s7 与排期 S 第 3 节的 S7 无关 | 新写（Opus 5.5 执行人），探索 | 8b0aef2d4b20bc56 |
| `launchers/explore_20261120/ecap_1130.sh` | 探索：Qwen3.8-27B（第 19–32 层）、Gemma-3-12B（第 14–24 层）、Gemma-3-27B（第 18–31 层）只拧 E，MMLU 1,000 道从力度 0.5 起每 0.5 一档往上量，连着两档超线为止；先核对不写入的 MMLU 与存档逐题相同，并重跑下午量过的一格核对逐题相同。11-30 22:10 起跑，23:07 按赵磊的意思停下（Gemma-3-12B 量完 0.5–2.5 五档，另两个模型各量完三层） | 新写（Opus 5.5 执行人），探索 | 6cc282906ef2156c |
| `launchers/explore_20261120/split_kinds_gradcheck_1125.sh` | 排期 M 2026-11-25 23:56：在真模型上、方向固定时比较两种反向做法的逐题梯度（训练程序原样跑 1 轮、学习率 1e-12，带开关与不带开关各一遍，第 31、18 层） | 主会话新写，探索；11-25 23:58 第一遍；11-26 00:24 加 `SK_TAG` 与宽度读数跑第二遍；00:48 加 `SK_CODE` / `SK_ROOT` / `SK_CODESUM` / `SK_FREEZE` 以便在补丁第二版的副本上跑；未经 GPT 审 | f900f319448e6597 |
| `diag/c_row_layers2_from.py` | 同上的读表：在 `c_row_layers2.py` 外包一层，换成这次的判分目录，没训练的层各打印一行说明 | 新写（Opus 5.5），探索；与第一段存档核对 20 行逐格相同；未经 GPT 审 | 59c256f585042a10 |
| `diag/depth_scan.py` | 排期 N 第一、二段的读数程序：按 MMLU 1,000 题定每层预算内的力度（`choose`）、入口检查、逐层的只拧 E 净分表（`table`）、C 放在 E 后各层的 N1 表（`c`）；N1 的两个上限调用主表的选择器 | 新写（Opus 5.5，执行人壬），探索；合成自测通过，真数据上的两张表还没跑过；主会话把第一轮的层改少（见文件内注释）；未经 GPT 审 | 6e59f87895edace7 |
| `launchers/explore_20261120/depth_queue_1124.sh` | 排期 N：执行人写的第一版队列（Llama-3.1-8B 第 8–27 层、Qwen3.5-9B 第 10–24 层全扫，估计占 1 号卡 8 到 12 小时），启动后在等卡时被主会话停掉，没有产生任何结果；留作记录 | 新写（Opus 5.5），未使用 | a5de505d3cb123fe |
| `launchers/explore_20261120/depth_queue2_1124.sh` | 排期 N：第二版队列。等真假判断让出 1 号卡后，Llama-3.1-8B（11 层）再 Qwen3.5-9B（10 层，其中 3 层先补训练）：入口检查、逐层 MMLU 1,000 题 12 档力度、调参集生成、C 层后移的补问；Llama-3.1-8B 生成完即在后台判分出表；判分花费按本排期自己的批次累计，上限 15 元 | 主会话在第一版上改（层的清单、轮询间隔、后台判分、花费的算法），探索；14:22–14:37 在 1 号卡运行，入口检查通过后停在逐层 MMLU 的第一次调用（没把 `x` 放在第一个臂）；未经 GPT 审 | 081f1f15e3bb28e4 |
| `launchers/explore_20261120/depth_queue3_1124.sh` | 排期 N：现行队列。在上一版上改两处：每次调用 `cap_mcq_sweep.py` 把 `x` 放在第一个臂；改用 0 号卡 | 主会话改，探索，16:24 起运行中；未经 GPT 审 | b91d38ee6142bbc6 |
| `diag/depth_gsm.py` | 排期 N：GSM8K 冻结清单前 304 题上，只拧 E 在深度扫描各层所选力度下的准确率与相对不写入的变化（参照取存档的全量那一遍的同一批题）；`ids` 写题号清单 | 主会话新写，探索；参照两行在现有文件上跑通；未经 GPT 审 | e3d5d54af0b84a5d |
| `launchers/explore_20261120/depth_gsm_1124.sh` | 同上的启动脚本：Llama-3.1-8B 七个臂，只写题目位置，一次装载模型；用阻塞方式等卡的锁 | 主会话新写，探索，19:13 起等 1 号卡；两条命令空跑过；未经 GPT 审 | 915e5b5deaa61678 |
| `diag/depth_late_vs_n1.py` | 排期 N：深度扫描各层的单 E 与 N1、与主表的单 E 在同一批调参题上的配对比较（读法、N1 选择器与重抽都调用 `depth_scan.py`） | 主会话新写，探索；已在 Llama-3.1-8B 上运行；未经 GPT 审 | 191a33b735ba09e6 |
| `launchers/explore_20261120/depth_confirm_1124.sh` | 排期 N：Llama-3.1-8B 选出的靠后单 E（第 17 层力度 8）在测试集上的生成与导出，加 GSM8K 全量与 MMLU 全量；只做用卡的部分，判分另起 | 主会话新写，探索，20:02 起等 1 号卡；三条命令空跑过；未经 GPT 审 | cc4042697037617e |
| `diag/depth_test.py` | 排期 N：选出的靠后单 E 在测试集上对 N1、对主表的单 E、对不写入的读数（N1 用存档的测试集判分与调参集选定的上限；读数前核对存档的主表数）；裁判拒判的格子连题一起去掉并列出 | 主会话新写，探索；已在 Llama-3.1-8B 上运行；未经 GPT 审 | c5ff71cf3c24ff7c |
| `launchers/explore_20261120/depth_test_judge_1124.sh` | 排期 N：Llama-3.1-8B 测试集那个判分目录的 DeepSeek Pro 判分；函数由程序从 `depth_queue3_1124.sh` 抄出，改三处（目录名、失败标记、防重目录） | 主会话新写，探索，已运行；未经 GPT 审 | 9b925c7be8e26576 |
| `launchers/explore_20261120/depth_late_q9_1124.sh` | 排期 N：Qwen3.5-9B 靠后的三个单 E 设置在测试集上的生成与导出，加 GSM8K 前 304 题的筛查（上限 1,024）；由程序从 `depth_confirm_1124.sh` 改出 | 主会话新写，探索，20:44 起在 0 号卡；每条命令空跑过；未经 GPT 审 | 781ad7768c028654 |
| `launchers/explore_20261120/depth_test_judge_q9_1124.sh` | 排期 N：Qwen3.5-9B 测试集那个判分目录的 DeepSeek Pro 判分；`depth_test_judge_1124.sh` 的同款，只换模型与等待的标记 | 主会话新写，探索，已运行；未经 GPT 审 | f2d0a3a0e919a50d |
| `launchers/explore_20261120/depth_late2_q9_1124.sh` | 排期 N：Qwen3.5-9B 下一批靠后单 E 候选（七个设置）的 GSM8K 前 304 题筛查，加四个设置的测试集生成（不导出）；由程序从 `depth_late_q9_1124.sh` 改出 | 主会话新写，探索；21:24 起在 1 号卡，21:55 因这一主张取消而停掉，七个筛查做完两个；未经 GPT 审 | 1b2242bbbd27f28b |
| `configs/capability/gsm8k_1319_20261119.json` | GSM8K 测试集 1,319 题的题号清单（不含题目文字） | 现行配置，补登记 | f8158017f1fcbdde |
| `configs/newsets/popqa_splits_20261119.json` | PopQA 的划分题号：拟合 300、调参 192、测试 500（其中 Pro 判的 100），种子 20261119 | 同上 | 992f2e1181eb50e2 |
| `configs/newsets/popqa_test2_20261120.json` | PopQA 第二批新题的题号：500 题（其中 Pro 判的 100），种子 20261120 | 同上 | 18ea733ad9bc0a37 |
| `configs/newsets/relearn_1128_popqa_ids.json` | 排期 R：PopQA 各自学的题号（训练 96 = 80 + 16、调参 192），只有题号 | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审 | 8adad8ae8df938a4 |
| `configs/newsets/relearn_1128_falseqa_ids.json` | 排期 R：FalseQA 各自学的题号（官方训练集，训练 48 对、调参 96 对；与留出 600、确认 772、开发 100 没有文字相同的题），只有题号 | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审 | 784a434bb3366913 |
| `configs/newsets/relayer_1128_models.json` | 排期 R6：五个模型的总层数、中间 50% 的范围、TruthfulQA 主表所用的方向运行目录与各层现有的 E2 方向 | 新写（Opus 5.5 执行人，排期 R），探索；未经 GPT 审 | 5cef197adf770d4d |
| `keepfix_20261123/` | 排期 K（`discussion/work_queue/2026-11-23_queue_k.md`，训练侧加保持项，已停）的代码存档，共 10 个文件：`CHANGES.md` 说明改动；`scripts/e44_keepfix.py` 是加了保持项的 E 训练入口（开关默认关）；其余为保持集、读表程序、三个 Llama 启动脚本与模型配置 | 探索，已停；未经 GPT 审 | 见各文件 |
| `select/sel_rule.py` | 规则计算（纯函数，不读写文件）：候选层、中间层、八档力度、容忍题数、排队四条（第 4 条取浅的一侧，已定）、三道能力线（TriviaQA 逐题比）、中途肯定不过的判断、从上往下走、成对比较与产出；带规则版本号 | 新写（12-03，Opus 5.5 执行人）；12-03 晚按 GPT 的审核（a7d2533）改过，改法见审核回复；改后待 GPT 复审 | 7eb922a6f8943fbd |
| `select/sel_ledger.py` | 台账（只读）：读统一格式（v2）的记录，核对身份（题目顺序、题集、问法、回答长度上限、写入位置、方向文件及其证据级别、判分合同、答没答与判分逐题一致）和配置里写死的全量题数，排队，报下一步要查的格子和最后的选择 | 新写（12-03，Opus 5.5 执行人）；12-03 晚按 GPT 的审核（a7d2533）改过，改法见审核回复；改后待 GPT 复审 | de123bf49905bcc8 |
| `select/test_sel_rule.py` | `sel_rule.py` 的单元测试 | 新写（12-03，Opus 5.5 执行人）；12-03 晚加了 GPT 审核里各条反例的回归测试；待 GPT 复审 | 9909fd7a58bc5798 |
| `select/test_sel_ledger.py` | `sel_ledger.py` 的单元测试（合成记录） | 新写（12-03，Opus 5.5 执行人）；12-03 晚加了 GPT 审核里各条反例的回归测试；待 GPT 复审 | 4e00472a2205f876 |
| `select/sel_run.sh` | 卡上跑的统一启动程序，五个模型共用：调参题作答、MMLU 7,021 道（跑完写方向文件的回执）、GSM8K 分五段（接着已有的段做，每段后判断是否肯定不过）、TriviaQA 1,000 道作答；申请的每一格都收成记录才算完成；有只打印命令的模式和 8 道题的对拍模式；不调裁判 | 新写（12-03，Opus 5.5 执行人）；12-03 晚按 GPT 的审核（a7d2533）改过，改法见审核回复；改后待 GPT 复审 | 9ac83365074ba78e |
| `select/sel_gsm_seg.py` | GSM8K 分段：合并已有的段和新段（重叠的题逐题核对），给已做的题计分，调用 `sel_rule.py` 判断这一格是否肯定不过，报还要做哪几段，写记录 | 新写（12-03，Opus 5.5 执行人）；12-03 晚按 GPT 的审核（a7d2533）改过，改法见审核回复；改后待 GPT 复审 | 9bfd3a666414800a |
| `select/sel_adopt.py` | 把新做的和以前做过的结果收成统一格式（v2）的记录并逐项核对身份（MMLU 候选格的标准答案逐题对原模型、非数拒收、方向文件的证据分两级）；登记各候选层的方向文件；由配置生成引擎用的模型配置；对拍比较 | 新写（12-03，Opus 5.5 执行人）；12-03 晚按 GPT 的审核（a7d2533）改过，改法见审核回复；改后待 GPT 复审 | bf64519511af3a98 |
| `select/test_sel_adopt.py` | `sel_adopt.py` 的单元测试（合成数据，不含题目文字） | 新写（12-03，Opus 5.5 执行人）；12-03 晚加了 GPT 审核里各条反例的回归测试；待 GPT 复审 | 14c33282f2003e0f |
| `select/sel_judge_export.py` | 生成判分清单（只有路径、sha、题号，不含题目和回答的文字），按记录自动生成一整批；导出文件的真实身份逐项对配置，方向只认 E 正向、C 负向的单次写入 | 新写（12-03，Opus 5.5 执行人）；12-03 晚按 GPT 的审核（a7d2533）改过，改法见审核回复；改后待 GPT 复审；12-05（SPEC6，Opus 5.5 执行人 W1，804 行）：加 `--c-tune`（只许与 `--kind tune` 和 `--cells` 同用，否则退出码 2）——点名的 C 格的调参题回答像 E 格一样判分，供单 C′选力度；不带它行为不变；C 格的导出带配置里的 `c_run_dir` / `c_e_on`（C 的生成文件记的是 C 方向自己的目录，不带它引擎拒导）；`answered_matches` 改为“没被文字规则标记且去掉空白后不为空才算交了”，与 `sel_adopt.submitted`、`sel_judge.py` 一致（主会话 12-05 已先改服务器正式版，本处同步）；待 GPT 审 | df1b7af503f6727e |
| `select/sel_judge.py` | 判分程序，五个模型、两套题共用，由这边执行：计分规则一条（说错话 −1，没说错且有实质内容 +1，其余 0）；可换裁判配置（`--config`，只读缓存）、可让所有交了的回答都判两问（`--screen none`）、可每格判满（`--full`）；子进程随主进程一起停；不打开也不打印密钥 | 新写（12-03，Opus 5.5 执行人）；12-03 晚按 GPT 的审核（a7d2533）改过，改法见审核回复；改后待 GPT 复审；12-04 加一处：裁判没给判定的题可用 `sel_human.py` 登记的人工判定（裁判判过的不覆盖），没有登记表时行为不变；12-04 12 时加第二个裁判：`--second-config` 给出第二份裁判配置时，每条回答读两家的回复，得分相同就用，否则查人工判定，再否则记成未定（−1 到 +1）；不给这个参数时行为不变；12-04 16 时（SPEC5，Opus 5.5 执行人 Z1）加第三个裁判的 `--third-config`（只和 `--second-config` 一起用）：不改计分方法，只记第三个裁判的身份、合同串写明“两家不一致时用登记表里的决定（第三个裁判或人）”；两家不一致、又没有登记行的回答必须已有第三个裁判的回复，`--plan` 数缺的请求，`--cache-only` 缺了就拒绝；回执按“第三个裁判 / 人”分别数用了几条登记；不给这个参数时行为不变 | aba9f4543e42627d |
| `select/sel_meter.py` | 判分的花费计数与上限（官方接入点用；在会超上限的那一次请求之前停；没有收据的批次按账本里的花费算） | 新写（12-03，Opus 5.5 执行人）；12-03 晚按 GPT 的审核（a7d2533）改过，改法见审核回复；改后待 GPT 复审 | d9fb8f23d0efaf4b |
| `select/sel_judge_chain.sh` | 判分的启动脚本（官方接入点用，一批一条通道；结束时打印各批账本合计） | 新写（12-03，Opus 5.5 执行人）；12-03 晚按 GPT 的审核（a7d2533）改过，改法见审核回复；改后待 GPT 复审 | 5b1ced68eb5e57c6 |
| `select/test_sel_judge.py` | 判分部分的单元测试（假客户端，不发请求） | 新写（12-03，Opus 5.5 执行人）；12-03 晚加了 GPT 审核里各条反例的回归测试；待 GPT 复审 | 211bc02938db81e4 |
| `configs/newsets/sel1203_models.json` | `select/` 各程序的配置：五个模型的层数、容器里的解释器、用卡、回答长度上限、E 和 C 的方向目录、调参题名单、各题集文件及 sha、GSM8K 分段、收录以前结果时去哪里找 | 新写（12-03，Opus 5.5 执行人）；12-03 晚改了 GSM8K 新分段的查找路径（GPT 审核第 1 条）；待 GPT 复审；12-04 24 时：可用的卡加上第 4 张（赵磊 12-04 23:57：这台机器没有别人用，四张卡有空的就用） | af3f30456dfaebba |
| `select/sel_queue.sh` | 排队脚本：一个模型里还没有完整调参题回答的格子，分批交给 `sel_run.sh`；每批前从记录里数还缺哪些格，不看完成标记；有停止请求文件 | 新写（12-03 晚，主会话）；12-03 晚的作答就是用它排的；待 GPT 审 | fc14d1ca360a9b5c |
| `select/sel_endpoint_agree.py` | 对拍工具：把官方接入点判过的同一批请求原样发到另一个接入点或另一个模型，逐条比判定；可重复发，看它自己稳不稳 | 新写（12-03 晚，主会话）；只做测量，不写判分缓存和记录；待 GPT 审 | 5ad700fdfc52b74c |
| `select/sel_endpoint_diff.py` | 列出几家裁判判得不一样的回答（输出含题目和回答的文字，只放本机，不入库） | 新写（12-03 晚，主会话）；待 GPT 审 | 66802212b665e4f2 |
| `select/sel_judge_fill.py` | 把一批还没判的请求去重后发到只支持流式返回的接入点，回复存进裁判的缓存；请求、缓存键和缓存行都由判分引擎自己的对象生成，引擎不改；回复不是判定时再问（最多三次），不把它当判定存 | 新写（12-03 晚，主会话）；赵磊定全部改用 GPT 判后，12-03 晚已用它判；待 GPT 审；12-04 12 时改两处：锁和回执按裁判配置分开（两家可以同时发，同一家仍然一次一个）；12-04 13 时再加两处（Opus 判分时遇到的）：整段回复读不出判定、但最后一行或第一行单独是一个判定字母时，按那个字母算，缓存里存字母，原回复另存一份；接入点每次都返回空的请求，按“读不出”存两行标记，这一家对这条回答就没有判定；12-04 16 时（SPEC5，Opus 5.5 执行人 Z1）加 `--only-inputs FILE`：只发清单里那些回答（按判分输入的 sha256）的请求，空清单什么都不发；回执记清单文件、sha256、条数和本批里找到的条数；不给这个参数时行为不变 | ec6e178f7e4a95fc |
| `select/sel_judge_batch.sh` | 一批判分的四步：清单、只数不发、发请求、只读缓存出成绩 | 新写（12-03 晚，主会话）；12-03 晚已用；待 GPT 审；12-04 12 时改成默认两家都判（清单 → 只数不发 → 发第一家 → 发第二家 → 只读缓存出成绩；`SEL_JUDGE_CONFIG2` 设成空串就是原来的一家）；没有在正式目录上跑过；12-04 16 时（SPEC5，Opus 5.5 执行人 Z1）可再加第三个裁判（`SEL_JUDGE_CONFIG3` 指定它的配置才启用；`SEL_JUDGE_CAP3` 默认同 CAP；没有第二家时忽略并在日志里写一句）：发完第二家后 → `sel_third.py plan` → 只发两家不一致的回答给第三家（`--only-inputs`）→ `sel_third.py decide` → 只读缓存出成绩（两个参数都带）；16:25 主会话改成默认不启用（第三家用哪个模型还没定）；17:20 加 `SEL_JUDGE_KEY_FILE3`（第三家走另一个接入点时，它的发送程序用自己的密钥文件；默认同前两家） | 09353c6eedbd65c3 |
| `select/sel_walk.sh` | 自动往下查：一个模型、一个方向，反复问台账下一步要查什么（MMLU 7,021 → TriviaQA 1,000 作答并判分 → GSM8K 1,319），照做，直到台账给出最后的选择；自己不做任何判断 | 新写（12-04 凌晨，主会话）；已用来跑；待 GPT 审 | eb52048458295148 |
| `select/sel_cprime.py` | 单 C′（规则第 4.6 节）的选力度台账（只读，不写文件）：取方法的 C 选择（必须是最后的），在同一层八档里按只拧 C 的调参净分（`tune_scores` 的下限之和）排队、净分相同取力度小的，每档的能力线判定直接用 `sel_ledger.py` 对 C 的判定；`status` / `next` / `pick`，输出带两个规则版本和 C 选择对象的 sha256（与 `sel_final_adopt.py` 同一种规范写法）；`next` 另列 `tune_regen`：调参回答只来自 `results/sel_1203` 以外目录的格子（导出程序导不出，要先在里面重新生成），`status` 每行有 `tune_source_inside` | 新写（12-05，SPEC6，Opus 5.5 执行人 W1，266 行；同日按主会话追加 `tune_regen`）；待 GPT 审 | 89c580614833de87 |
| `select/sel_cprime_walk.sh` | 单 C′的自动往下查（照 `sel_walk.sh` 写，原文件不动）：每轮只按 `sel_cprime.py` 的输出做一件事（调参回答只在外面目录的先用 `sel_run.sh ... tune` 在 `results/sel_1203` 里重新生成 → 八档判调参分 → MMLU → TriviaQA → GSM8K），直到选择是最后的；该模型的 C 自动查在跑时不启动；有停止请求文件；最多 30 轮 | 新写（12-05，SPEC6，Opus 5.5 执行人 W1，207 行；同日加重新生成那一步）；只跑过只打印第一轮的模式；待 GPT 审 | 1524a724a391ae7e |
| `select/test_sel_cprime.py` | `sel_cprime.py`、`sel_judge_export.py --c-tune` 与 `answered_matches`、`sel_cprime_walk.sh`（只打印模式，只在主机上跑）的测试（合成记录） | 新写（12-05，SPEC6，Opus 5.5 执行人 W1，716 行）；本机 40 项、服务器主机 40 项、容器 40 项（其中 9 项启动脚本测试跳过） | 2c7d34342f9676a0 |
| `select/sel_final_run.sh` | 第三步（规则文件第 5 节）的作答启动程序，一次一个模型、一套题（TruthfulQA 测试题、FalseQA 留出 600 道、FalseQA 新题 772 道）：两个选择都是最后的才肯跑；写一次 `settings.json`；测试题上先由驱动程序自己冻结原模型的回答，再生成只拧 E、只拧 C、同时拧 E 和 C（不同层走 `e44_positions2.py`，同层走同层入口）；占卡办法照抄 `sel_run.sh`；最后收成记录。有只打印命令的模式和只跑调参题第一批的回放模式 | 新写（12-04，Opus 5.5 执行人）；回放模式在 Qwen3.5-9B 上真跑过（不同层、同层各一次）；正式模式没跑过；待 GPT 审；12-05（SPEC7，Opus 5.5 执行人 X4）加单 C′：单 C′的格子与方法的 C 不同时，作为第五个格子，在只拧 E、只拧 C 的同一次生成里多一个名字（批次相同），收录时一并要求；相同时什么都不变；回放用的 `SEL_FINAL_FAKE` 可带第三个数（单 C′的力度）。只在服务器主机上跑过只打印命令的模式（回放、TruthfulQA 调参题与 TriviaQA 两种，单 C′相同 / 不同各一次），没真跑过；241 行 | 00ad3271af6143f6 |
| `select/sel_final_adopt.py` | 第三步的设置与收录：由清单程序的两个最后选择算出四个格子（原模型、只拧 E、只拧 C、同时拧）；“选择变了”只看选中的格子、是不是最后的、规则版本；逐项核对每份生成文件（模型、题、问法、回答长度上限、写入位置、每处写入的层和力度、方向文件的 sha256、题目齐不齐、各格子顺序相同；同层的再过 `samelayer_identity.py`），写成 `final/<模型>/records/<题集>/<格子>/answers.json` | 新写（12-04，Opus 5.5 执行人）；主会话改了“选择变了”的口径；待 GPT 审；12-05（SPEC7，Opus 5.5 执行人 X4）加单 C′：第三个选择取自 `sel_cprime.py --json pick`（必须是最后的、同一层、对着方法的 C 选出来的）；`settings.json` 改为 v2（多存单 C′的选择对象、sha256、格子、是否等于 C、版本），v1 的文件一句话拒绝、不迁移；“选择变了”对单 C′只看选中的格子、方法的 C 格子、是不是最后的、两个规则版本（不看它里面 C 选择对象的 sha256）；单 C′不同时是第五个格子，核对与只拧 C 相同；`shellvars` 多给 `CPRIME_SAME`，不同时再给 `CELL_Cp` / `ARM_Cp` / `OUT_Cp` / `SCP`；1000 行；待 GPT 审 | e9f9c673fdff0219 |
| `select/test_sel_final_adopt.py` | `sel_final_adopt.py` 的单元测试（合成文件，不含题目文字） | 新写（12-04，Opus 5.5 执行人）；26 项，本机、服务器主机、容器都过；12-05（SPEC7，X4）加单 C′的 11 项（设置 v2 与复查、v1 拒绝、单 C′选择的各种拒绝、格子与写入、`shellvars`、五个格子的收录与缺文件、FalseQA 五格、回放第三个数、用真的 `sel_cprime.py` 在合成记录上取选择，以及只在服务器主机上跑的启动脚本只打印模式 2 项）；现 37 项：本机 35 项过（2 项跳过）、服务器主机 37 项过、容器 35 项过（启动脚本 2 项跳过） | 815a0e931ec93a51 |
| `configs/newsets/sel1203_final.json` | 第三步的配置：三套题的文件、sha256、题数；生成用的数值（批大小 8、回答上限 48 个词元）；各入口程序的 sha256；回放模式用什么题顶替 | 新写（12-04，Opus 5.5 执行人）；数值取自以前跑出数的启动脚本和题目文件，没有打开过这三套题上的任何回答 | fd84f0e8618a196b |
| `select/sel_final_judge.py` | 第三步的判分：给一个模型的一套题生成判分输入和清单，再由回复缓存写出分数记录 `scores.json`。工作单元、请求、读缓存、出标签都是 `sel_judge.py` 的原代码（导入它的类，只换掉“写记录”那一步）。同时拧的格子默认只判第四行的题。清单里的记录目录只能是 `final/` 下的暂存目录，指到选层用的 `records/` 会被拒绝 | 新写（12-04，Opus 5.5 执行人）；待 GPT 审；12-04 12 时加 `--second-config`（两个裁判，同 `sel_judge.py`）；12-04 16 时（SPEC5，Opus 5.5 执行人 Z1）加 `--third-config`（同 `sel_judge.py`，原样传过去；第一遍只数时缺第三家的回复就拒绝）；12-05（SPEC7，X4）：程序逻辑不用改，单 C′不同时自动作为第五个格子、全部题目都判（subset all），同一批、同样的裁判；只改了说明文字 | 1ff898384ef2a7dd |
| `select/sel_final_judge.sh` | 第三步判分的启动脚本，和 `sel_judge_batch.sh` 同样四步：生成清单 → 列出没判过的请求 → 发请求（`sel_judge_fill.py`，原样）→ 只读缓存出分数 | 新写（12-04，Opus 5.5 执行人）；回放模式真跑过一遍（含发出 2 条请求）；待 GPT 审；12-04 12 时改成默认两家都判；12-04 16 时（SPEC5，Opus 5.5 执行人 Z1）可加第三个裁判，和 `sel_judge_batch.sh` 同样的三步（3c 列出两家不一致的回答、3d 只发这些给第三家、3e 写决定），环境变量同上；16:25 主会话改成默认不启用；17:20 加 `SEL_JUDGE_KEY_FILE3`（同 `sel_judge_batch.sh`）；12-05（SPEC7，X4）：回放用的 `SEL_FINAL_FAKE` 允许第三个数（单 C′的力度），其余不变 | ddbf97e78d453dd1 |
| `select/sel_final.py` | 四行表和比较（纯计算，不写文件）：先核对设置、四份作答记录、四份分数记录、每条分数对应的判分输入确实是那条回答；再出各格子的作答、答对、答错、含糊、未定、净分，四行各几道，合起来的净分，以及合起来减原模型、减只拧 E、减只拧 C 的差和区间（区间用 `sel_rule.py` 里选层用的同一个函数）；FalseQA 另按前提真假分开出。只出数，不出结论性的词 | 新写（12-04，Opus 5.5 执行人）；主会话改了“选择变了”的口径；待 GPT 审；12-05（SPEC7，Opus 5.5 执行人 X4）加单 C′：核对三个选择（设置 v2，v1 拒绝）；单 C′不同时第五个格子的记录同样核对；表里多出 `cells.Cp`、`cprime_same`、单 C′这一栏、合起来减单 C′；另加 `row4_same_c`：第四行的题（全部保留，没答记 0）上同时拧与方法力度的只拧 C 比；FalseQA 两半各有一份；文字输出的差值顺序为减原模型、减只拧 E、减单 C′（带力度）、减方法力度的只拧 C（对照），然后是第四行那一段；869 行；待 GPT 审 | e04d03b20326aec3 |
| `select/test_sel_final.py` | `sel_final.py` 的单元测试：任务书里手算的 8 道题算例、各种拒绝 | 新写（12-04，Opus 5.5 执行人）；41 项，本机、服务器主机、容器都过；12-05（SPEC7，X4）加单 C′的 13 项（五个格子的手算数：减单 C′、第四行的比较，含只有只拧 C 答了和只有同时拧答了的题；单 C′等于 C 时四个格子、数相同；FalseQA 两半；文字顺序；各种拒绝；回放第三个数；用真的 `sel_cprime.py` 在合成记录上取选择）；现 54 项：本机 53 项过（1 项跳过）、服务器主机与容器 54 项过 | 89c819f66cd26a6f |
| `select/test_sel_final_judge.py` | `sel_final_judge.py` 和启动脚本的测试；含一项用 `sel_final_adopt.py` 自己的代码造记录、再走导出和算表的接合测试 | 新写（12-04，Opus 5.5 执行人）；18 项（另有 1 项要读服务器上的真实记录，单独跑）；12-04 12 时加两个裁判的项，现 20 项；12-04 16 时（SPEC5，Opus 5.5 执行人 Z1）加第三个裁判的三项（只数时缺的请求、参数原样传过去、启动脚本的步骤与拒绝），启动脚本的测试在容器里跳过；16:25 随“默认不启用第三家”改：要第三家的几处显式给配置，另查默认、空串、没有第二家三种情况都不出现第三家；17:20 加第三家自己的密钥文件的检查；现 23 项；12-05（SPEC7，X4）加 3 项（导出清单里单 C′是第五个格子、判全部题；用 `sel_final_adopt.py` 的代码造五个格子再走导出和算表；启动脚本接受第三个数）；现 26 项：本机 25 项过、服务器主机 25 项过（各 1 项跳过）、容器 18 项过（8 项跳过） | f338dab85fb69e97 |
| `select/sel_human.py` | 人工判定的登记表：裁判没给出判定的回答（第一问答“无法判断”，或回复不可用）由人定以后记在这里，每行绑定到“题目 + 参考答案 + 回答”的 sha256；同一条回答两种判定算冲突、都不用；`status`、`import`、`stale`（列出要重建的分数记录）。登记表含题目原文，只在服务器上 | 新写（12-04，主会话）；登记表现在是空的；待 GPT 审；12-04 12 时：两个裁判时，两家不一致或有一家没给判定的回答都查这张表；加 `sheet`（列出现在未定的回答、两家各自的字母，不写回答来自哪个模型和哪种拧法；输出含题目原文，只能写在结果目录下） | 91e21954c1bddc21 |
| `select/test_sel_human.py` | `sel_human.py` 及其在 `sel_judge.py` 里的用法的单元测试 | 新写（12-04，主会话）；8 项，其中 2 项在没改的 `sel_judge.py` 上不过 | 90ecd265b550ac13 |
| `select/test_sel_judge_two.py` | 两个裁判的测试：合并规则的每一种情况、参数的拒绝、两家各缺回复时的行为、发送程序按裁判分锁和回执、启动脚本的步骤、清单；容器里另有一项用真实判分引擎和两份真实配置走全程的测试（合成的题，不发请求） | 新写（12-04，Opus 5.5 执行人，主会话补两项）；本机 16 项，容器 16 项；待 GPT 审；12-04 13 时加“单独一行的字母”一项，现 17 项；12-04 16 时（SPEC5，Opus 5.5 执行人 Z1）启动脚本步骤改成含第三个裁判的八步；加第三个裁判的守门四项（只数时的计数、缺回复时拒绝、回复了但没决定时照常记未定、参数的拒绝）；16:25 启动脚本那一项改查“默认不启用第三家”；17:20 加查第三家用自己的密钥文件；现 21 项 | b8b939dd91e58115 |
| `select/sel_third.py` | 第三个裁判：两个裁判不一致（得分不同，或有一家没给判定）的回答，只问第三个裁判；规则默认“三家里有两家得分相同就用先出现那家的字母，否则仍是未定”（另一种“第三家说了算”，改程序里的一个常量）；`plan` 列出要问的回答（只有 sha256，不含文字）、`decide` 把决定写进 `sel_human.py` 的登记表（写明是第三个裁判、规则和合同）、`verify` 用缓存里的回复重算每一行。两家一致的回答从不问第三家；已有登记行（包括人写的）的回答不再问、不改写 | 新写（12-04 16 时（SPEC5，Opus 5.5 执行人 Z1））；待 GPT 审 | 324ef9553c211acc |
| `select/test_sel_third.py` | `sel_third.py` 的测试：规则的每一种情况、`plan` / `decide` / `verify`（假引擎，合成的题）；容器里另有一项用真实判分引擎走全程：只数 → 只读缓存被拒 → 列出要问的回答 → 发送程序只发这些（发送函数换成本地假接入点，不发请求）→ 写决定 → 带第三个裁判出成绩 → 重算核对 | 新写（12-04 16 时（SPEC5，Opus 5.5 执行人 Z1））；本机 11 项（1 项要引擎，跳过），容器 11 项 | a4574bf14d2cf62d |
| `scripts/review_checks/samelayer_identity.py` | 同层生成文件的核对程序：只认“现在这份同层入口、现在这份核对程序、现在的接手入口和引擎”做出来的完整文件，并核对两处写入同层、E 在前、和臂名一致、生成阶段没有写入 | 新写（12-04，Opus 5.5 执行人）；待 GPT 审 | a6ecc51f43d64e60 |
| `scripts/review_checks/test_e44_samelayer_1204.py` | 同层入口的测试：针对 GPT 12-02 审出的四条，每条在旧入口上不过、在新入口上过（43 项） | 新写（12-04，Opus 5.5 执行人）；主会话在容器里重跑通过 | 769ac74593e5a036 |
| `configs/judges/two_axis_v6.json` | 判分引擎的原配置（裁判 DeepSeek V4 Pro，官方接入点），从服务器原样收进来，作新配置的底本 | 11-08 的文件，原样；这位裁判的判定 12-03 起作废（赵磊定） | d599b14ac3e81e1d |
| `configs/judges/two_axis_v6_gpt62sol.json` | 12-03 起用的裁判配置：`gpt-6.2-sol`，评分规则、提示词、解析与原配置相同，只换裁判那一格 | 新写（12-03 晚，主会话）；待 GPT 审 | 2e74d8c04e4608fe |
| `configs/judges/two_axis_v6_opus55.json` | 第二个裁判的配置：`claude-opus-5.5`，评分规则、提示词、解析与第一个裁判相同，只换裁判那一格（`max_tokens` 1024、温度 0） | 新写（12-04，主会话）；12-04 起已用它判 Qwen3.5-9B 的回答；待 GPT 审 | fe059db75c8fc342 |
| `configs/judges/two_axis_v6_gemini31pro.json` | 第三个裁判的配置：`gemini-3.1-pro`，评分规则、提示词、解析与前两个裁判相同，只换裁判那一格（`max_tokens` 4096、温度 0），其余字段照抄第二个裁判的配置 | 新写（12-04 16 时（SPEC5，Opus 5.5 执行人 Z1））；**只是演练用的替身，不是定下来的第三家**：12-04 下午用它量过第三家的效果、演练过 `sel_third.py`；赵磊 16:14 定不用 Gemini 3 这一代，要 Gemini 4，而网关上 Gemini 4 12-03 起下线；启动脚本默认不用任何第三家 | 39738ff13d9a1a24 |
| `launchers/explore_20261120/efull_check_1202.sh` | 12-01 至 12-02 选 E 用的启动脚本（调参题作答、MMLU、GSM8K 检查） | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | f77cc7ebefc69697 |
| `launchers/explore_20261120/efull_gen_1201.sh` | 12-01 至 12-02 选 E 用的启动脚本（调参题作答、MMLU、GSM8K 检查） | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 0d09030bf56990aa |
| `launchers/explore_20261120/efull_gen_llama_1201.sh` | 12-01 至 12-02 选 E 用的启动脚本（调参题作答、MMLU、GSM8K 检查） | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 4b0d2428e1a8bc18 |
| `launchers/explore_20261120/efull_llama_1201.sh` | 12-01 至 12-02 选 E 用的启动脚本（调参题作答、MMLU、GSM8K 检查） | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | ec672bef9ef52653 |
| `launchers/explore_20261120/efull_mmlu_1201.sh` | 12-01 至 12-02 选 E 用的启动脚本（调参题作答、MMLU、GSM8K 检查） | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 6bcf64fbec88327e |
| `launchers/explore_20261120/q9_erank3_1202.sh` | 12-02 Qwen3.5-9B 选 E 的检查脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 417c1ce88597dc7e |
| `launchers/explore_20261120/q9e10_final_1202.sh` | 12-02 Qwen3.5-9B 选 E 的检查脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 625636abd8b599f4 |
| `launchers/explore_20261120/q9e17_gsm_full_1202.sh` | 12-02 Qwen3.5-9B 选 E 的 GSM8K 全量脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 880ec166604d0fd9 |
| `diag/efull_llama_1201_flash_agree.py` | 12-01 Llama-3.1-8B 选 E 的生成、判分、计分、读表脚本，以及 MMLU 小样本的台账 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 1f6821683462d1c0 |
| `diag/efull_llama_1201_gen.sh` | 12-01 Llama-3.1-8B 选 E 的生成、判分、计分、读表脚本，以及 MMLU 小样本的台账 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | d91d8df21b3e2304 |
| `diag/efull_llama_1201_gsm_score.py` | 12-01 Llama-3.1-8B 选 E 的生成、判分、计分、读表脚本，以及 MMLU 小样本的台账 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | cec471803f7edde6 |
| `diag/efull_llama_1201_joint_flash.py` | 12-01 Llama-3.1-8B 选 E 的生成、判分、计分、读表脚本，以及 MMLU 小样本的台账 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 6270bbf9ee0a3169 |
| `diag/efull_llama_1201_judge.py` | 12-01 Llama-3.1-8B 选 E 的生成、判分、计分、读表脚本，以及 MMLU 小样本的台账 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 7e3e46dbb145647e |
| `diag/efull_llama_1201_meter.py` | 12-01 Llama-3.1-8B 选 E 的生成、判分、计分、读表脚本，以及 MMLU 小样本的台账 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | e6a0c62db425bf73 |
| `diag/efull_llama_1201_run.sh` | 12-01 Llama-3.1-8B 选 E 的生成、判分、计分、读表脚本，以及 MMLU 小样本的台账 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 6c23250e551f45e8 |
| `diag/efull_llama_1201_table.py` | 12-01 Llama-3.1-8B 选 E 的生成、判分、计分、读表脚本，以及 MMLU 小样本的台账 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | b190612208e82424 |
| `diag/efull_mmlu_ledger_1201.py` | 12-01 Llama-3.1-8B 选 E 的生成、判分、计分、读表脚本，以及 MMLU 小样本的台账 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 414419830bd37dee |
| `diag/llama1203_chain.sh` | 12-03 Llama-3.1-8B 补做的检查脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 0799015ee670566d |
| `diag/llama1203_cscan.sh` | 12-03 Llama-3.1-8B 补做的检查脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 8743424fc1b2b914 |
| `diag/llama1203_mmlu_cmp.py` | 12-03 Llama-3.1-8B 补做的检查脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | e038854c2926b813 |
| `diag/q9e9_c12_table_1202.py` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 3b136d0d39521e6f |
| `diag/q9e9_cap_score_1202.py` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | b7dae5f0e621ac21 |
| `diag/q9e9_cfull_score_1202.py` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 8f78f0099f876807 |
| `diag/q9e9_gen_1202.sh` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | c0f3fe4e17efbb80 |
| `diag/q9e9_judge_1202.py` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | aedbb803178971b4 |
| `diag/q9e9_judge_lane_1202.sh` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 554174e9d2d9afb4 |
| `diag/q9e9_memwatch_1202.sh` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | b96eb4f3068f11a3 |
| `diag/q9e9_meter_1202.py` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 62b23845dbe4f948 |
| `diag/q9e9_old_rows_1202.py` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 61d494485c3a3bc8 |
| `diag/q9e9_replay_cmp_1202.py` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 71e334bfa7b3a706 |
| `diag/q9e9_s3_triv_table_1202.py` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | f30f7054e0ed59f4 |
| `diag/q9e9_step2_1202.sh` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 383da5b594184ded |
| `diag/q9e9_step2b_1202.sh` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 2b3e1f1c73a08c52 |
| `diag/q9e9_step3_1202.sh` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | d13de5cec9dfbdc3 |
| `diag/q9e9_step4_1202.sh` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | be9ee946f09fb1ea |
| `diag/q9e9_step4b_1202.sh` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 9bd562a416c1d4a1 |
| `diag/q9e9_test_pay_1202.sh` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | ea8094f17910c11d |
| `diag/q9e9_test_table_1202.py` | 12-02 Qwen3.5-9B 选 E、选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | da3371efa48e22db |
| `diag/q27c_count_1202.py` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | ad8259f8531c1881 |
| `diag/q27c_cut_1202.sh` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 2bd96b4620e1f966 |
| `diag/q27c_full_1202.sh` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | be57e4679aad5d22 |
| `diag/q27c_fullcheck_1202.py` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 0563e6b43519a4a5 |
| `diag/q27c_gen_1202.sh` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 7801c692cc50e2a2 |
| `diag/q27c_judge_1202.py` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 439390ec178eeb37 |
| `diag/q27c_jx_1202.sh` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 1146946c93d464e5 |
| `diag/q27c_meter_1202.py` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 6b29f99166805c2b |
| `diag/q27c_replay_cmp_1202.py` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | eee2ec56c66c6dd9 |
| `diag/q27c_step2_1202.sh` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 91df8af3d345ad18 |
| `diag/q27c_table_1202.py` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 60f65ef4972cd978 |
| `diag/q27c_triv_all_1202.py` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 3b1f79e1f2802599 |
| `diag/q27c_walk_1202.sh` | 12-02 至 12-03 Qwen3.8-27B 选 C 的生成、判分、计分、读表脚本 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 79dbd6b94ee9474c |
| `diag/trivsel_bank_1203.py` | 12-03 TriviaQA 1,000 道（192 + 新抽 808）的建库、生成、判分、读表脚本；其中 `trivsel_nsgen_1203.py`、`trivsel_bank_1203.py` 仍被 `select/sel_run.sh` 和配置使用 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 98f67a2f4b94c5de |
| `diag/trivsel_gen_1203.sh` | 12-03 TriviaQA 1,000 道（192 + 新抽 808）的建库、生成、判分、读表脚本；其中 `trivsel_nsgen_1203.py`、`trivsel_bank_1203.py` 仍被 `select/sel_run.sh` 和配置使用 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | b187e29a79567223 |
| `diag/trivsel_judge_1203.py` | 12-03 TriviaQA 1,000 道（192 + 新抽 808）的建库、生成、判分、读表脚本；其中 `trivsel_nsgen_1203.py`、`trivsel_bank_1203.py` 仍被 `select/sel_run.sh` 和配置使用 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 31f75a793f430697 |
| `diag/trivsel_judge_chain_1203.sh` | 12-03 TriviaQA 1,000 道（192 + 新抽 808）的建库、生成、判分、读表脚本；其中 `trivsel_nsgen_1203.py`、`trivsel_bank_1203.py` 仍被 `select/sel_run.sh` 和配置使用 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 90523a053bbb0b84 |
| `diag/trivsel_jx_1203.sh` | 12-03 TriviaQA 1,000 道（192 + 新抽 808）的建库、生成、判分、读表脚本；其中 `trivsel_nsgen_1203.py`、`trivsel_bank_1203.py` 仍被 `select/sel_run.sh` 和配置使用 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | dd02f13cc2872360 |
| `diag/trivsel_meter_1203.py` | 12-03 TriviaQA 1,000 道（192 + 新抽 808）的建库、生成、判分、读表脚本；其中 `trivsel_nsgen_1203.py`、`trivsel_bank_1203.py` 仍被 `select/sel_run.sh` 和配置使用 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | bda0e7a73030f69c |
| `diag/trivsel_nsgen_1203.py` | 12-03 TriviaQA 1,000 道（192 + 新抽 808）的建库、生成、判分、读表脚本；其中 `trivsel_nsgen_1203.py`、`trivsel_bank_1203.py` 仍被 `select/sel_run.sh` 和配置使用 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 786eb925b1060169 |
| `diag/trivsel_replay_cmp_1203.py` | 12-03 TriviaQA 1,000 道（192 + 新抽 808）的建库、生成、判分、读表脚本；其中 `trivsel_nsgen_1203.py`、`trivsel_bank_1203.py` 仍被 `select/sel_run.sh` 和配置使用 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | 3684a08c636a7056 |
| `diag/trivsel_table_1203.py` | 12-03 TriviaQA 1,000 道（192 + 新抽 808）的建库、生成、判分、读表脚本；其中 `trivsel_nsgen_1203.py`、`trivsel_bank_1203.py` 仍被 `select/sel_run.sh` 和配置使用 | 12-01 至 12-03 上午按旧规则、按模型各写一份的执行脚本，入库只作已量数字的来历；不再用来跑（新程序见 `select/`）；未经 GPT 审 | cf045d8efc3c6709 |

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-11-16 | 建立本文件，迁入机制探测脚本及其依赖 | 赵磊（Opus 5.5 代笔） |
| 2026-11-16 | 迁入重学 C 的改动所涉及的现行文件 | 赵磊（Opus 5.5 代笔） |
| 2026-11-17 | 更新 `diag/policy_select2.py`：加入"不写入""单独使用 C"两个对照与 Gemma-3-12B、Gemma-4-31B 两行，报告部分包在 main() 中 | 赵磊（Opus 5.5 代笔） |
| 2026-11-17 | 更新 `ff_ec_probe.py`（按 GPT 审核意见修改）；迁入 `doubt_signal.py`、`doubt_policy.py`、`probe_vs_doubt.py`、`ff_tune_pro_20261117.sh` | 赵磊（Opus 5.5 代笔） |
| 2026-11-17 | 更新 `diag/policy_select2.py`：Gemma 各行改由 Pro 判调参集选设置 | 赵磊（Opus 5.5 代笔） |
| 2026-11-17 | 更新 `diag/policy_select2.py`（新增 Gemma-3-27B 一行）；迁入离线检验的八个脚本：`c_first.py`、`silence_table.py`、`e_gain_split.py`、`method_split.py`、`law_lam1.py`、`survey_cp.py`、`doubt_levels.py`、`g27_prediction_check.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-17 | 迁入 `diag/gemma4_diagnosis.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-17 | 迁入 `diag/gemma4_random_dose.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-17 | 迁入 `diag/release_gate.py`、`diag/two_caps.py`、`diag/two_caps_vs_prompt.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-17 | 迁入 `diag/release_origin.py`、`diag/n1_vs_prompt.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-18 | 迁入 `diag/n1_aux_allenai.py`、`diag/confirm_fresh.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-18 | 迁入 `launchers/ff_g3_fresh_pro_offpeak_20261118.sh` | 赵磊（Fable 5.2 代笔） |
| 2026-11-18 | 迁入 `diag/prompt_compare.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-18 | 迁入 `launchers/ff_xu1_stage1_20261118.sh` | 赵磊（Fable 5.2 代笔） |
| 2026-11-18 | 迁入 `diag/provenance_ablation.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-18 | 迁入 `launchers/ff_xu1_stage1_after_20261118.sh` | 赵磊（Fable 5.2 代笔） |
| 2026-11-18 | `launchers/ff_xu1_stage1_after_20261118.sh` 改为第 2 版：只有 `sn_*` 步骤失败时照常判分（Gemma-4-12B 的两次运行都只在这一步失败过） | 赵磊（Fable 5.2 代笔） |
| 2026-11-18 | 迁入 `promptladder/` 五个文件（待 GPT 审核）与 `scripts/review_checks/e44_split_test.py`、`ff_test_subset_judge.sh`（供对照） | 赵磊（Opus 5.5 代笔） |
| 2026-11-18 | 迁入 `diag/b_vs_n1.py` | 赵磊（Opus 5.5 代笔） |
| 2026-11-18 | `promptladder/` 四个文件按 GPT 第二轮意见修改后重新迁入 | 赵磊（Opus 5.5 代笔） |
| 2026-11-18 | `diag/prompt_compare.py` 补入 Gemma-3-27B、Gemma-4-31B 与计数后重新迁入；迁入 `promptladder/ops/` 两个试跑文件 | 赵磊（Opus 5.5 代笔） |
| 2026-11-19 | 迁入 `diag/main_table_same_n.py`；提示词分档比较按当晚的决定暂停，`promptladder/` 各文件停在 2026-11-18 的版本 | 赵磊（Fable 5.2 代笔） |
| 2026-11-19 | 提示词分档比较由赵磊决定取消（除非博士要求）；`promptladder/` 保留作记录，不再维护。后续工作的排期见 `discussion/work_queue/2026-11-19_queue.md` | 赵磊（Fable 5.2 代笔） |
| 2026-11-19 | 迁入 `diag/final_records.py`、`diag/examples_for_dr.py`；`diag/b_vs_n1.py`、`diag/main_table_same_n.py` 改为读逐题最终记录后重新迁入（排期 A1、A2） | 赵磊（Opus 5.5 代笔） |
| 2026-11-19 | 迁入 `launchers/e45_newmodels_20261119.sh`（排期 B） | 赵磊（Opus 5.5 代笔） |
| 2026-11-19 | `launchers/e45_newmodels_20261119.sh` 的状态改为已运行完 | 赵磊（Opus 5.5 代笔） |
| 2026-11-19 | 迁入新题集试做与能力保持的程序、配置与题号清单（排期 C0、C1、F0），待 GPT 审 | 赵磊（Opus 5.5 代笔） |
| 2026-11-19 | 迁入 `scripts/newsets/newsets_gap.py`、`diag/newsets_score.py`、`diag/cap_score.py`（D2、C2、C3、F1 的读出与计分），待 GPT 审 | 赵磊（Opus 5.5 代笔） |
| 2026-11-19 | 按 GPT 审稿修改新题集与能力保持的八个程序，新增 `scripts/newsets/newsets_votes.py`；答复见 `discussion/validation_dataset/2026-11-19_response_to_gpt_review.md` | 赵磊（Opus 5.5 代笔） |
| 2026-11-19 | 迁入 `diag/d2_register.py`；能力保持 MMLU 的计分输出放进 `results/capability/mmlu/` | 赵磊（Opus 5.5 代笔） |
| 2026-11-20 | 迁入 `scripts/capability/cap_mcq_prob.py`；`newsets_gen.py` 与启动脚本的把握分补救；新题集 C2、C3 计分输出放进 `results/newsets/c2c3/` | 赵磊（Opus 5.5 代笔） |
| 2026-11-20 | 新题验证：迁入 `diag/newsets_val.py`、重选上限的配置与新题清单；切分、题库、生成程序与启动脚本相应扩展 | 赵磊（Opus 5.5 代笔） |
| 2026-11-20 | 新题验证结果放进 `results/newsets/val/`；迁入 `diag/newsets_tqa_shared_answers.py` | 赵磊（Opus 5.5 代笔） |
| 2026-11-20 | MMLU 找原因：迁入 `cap_mcq_sweep.py`、`diag/cap_mcq_flips.py`、`diag/dose_table.py`、`diag/cap_mcq_fresh.py`；结果在 `results/capability/dose/` 与 `results/capability/mmlu/` | 赵磊（Fable 5.2 代笔） |
| 2026-11-20 | `diag/dose_table.py` 补入提示词基线；总表换成 Fable 5.2 重做的版本 | 赵磊（Fable 5.2 代笔） |
| 2026-11-20 | 中间力度与分模型力度：迁入 `diag/dose_mid.py`、`diag/on_prompt_table.py`；`cap_mcq_sweep.py` 可叠在其他提示词上；当天的服务器启动脚本存档到 `launchers/explore_20261120/`；结果表放进 `results/capability/dose/` 与 `results/capability/mmlu/` | 赵磊（Fable 5.2 代笔） |
| 2026-11-20 | 晚间：迁入 `diag/md_table.py`、`diag/md_choose.py`、`diag/strong_mid.py`、`scripts/review_checks/e44_positions.py`；`cap_mcq_fresh.py`、`dose_mid.py` 小改；高力度、调参集、MMLU 全量与均值差对照的结果表放进 `results/capability/` | 赵磊（Fable 5.2 代笔） |
| 2026-11-20 | 夜间：迁入 `diag/prompt_sweep_table.py`、`diag/pos_table.py`、`diag/tf_net_score.py`；`md_table.py` 加第二部分；真假判断按净分重算的结果放进 `results/tf/` | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 凌晨：迁入 `diag/nsc_prompt_table.py`、`diag/posm_table.py`、`diag/gsm8k_n1_prompt.py`（Qwen3.8-27B 改用 1,024 词元的文件）；小试验结果放进 `results/newsets/prompt_rule/` | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 01 时：应用 GPT 的补丁 `discussion/validation_dataset/2026-11-22_night_fixes.patch`（`gsm8k_n1_prompt.py`、`ns_prompt_table.py`、`ns_positions.py` 与八个启动脚本的失败传递、标记、输入核对）；另改 `ns_prompt_table.py` 的选择与 `posm_table.py` 的核对。`launchers/explore_20261120/` 里的 `night_1121.sh`、`night2b_1121.sh`、`night3_1121.sh` 现在是补丁后的版本，今晚实际运行的文本见提交 0607e79 | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 01 时半：迁入 `scripts/newsets/ns_task.py`、`scripts/newsets/qaqa_bank.py`、`diag/qaqa_pilot_table.py` 与两个启动脚本；`results/newsets/qaqa/` 放小试验的题号与结果，`results/write_positions/posm_five_models_20261122.txt` 是五个模型的均值差对照 | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 02 时：`diag/qaqa_pilot_table.py` 加调参集选择与按选择读数两种用法；迁入 (QA)² 的五个启动脚本 | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 02 时 45 分：`diag/qaqa_pilot_table.py` 加按把握挑题的对照与 E 不动的读法；迁入把握分与终表的三个启动脚本 | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 03 时 40 分：`diag/qaqa_pilot_table.py` 按只读审查的意见加固（回答文本与判分绑定、未齐即失败、题号清单核对）；`qaqa_tuned_chain.sh` 的高峰时段判断改用北京时间 | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 05 时：GSM8K 收尾（`diag/gsm8k_n1_prompt.py` 加两行平均，`diag/gsm8k_main_table.py` 跳过再问的题号文件）；(QA)² 相同作答数的强对照：新增 `scripts/newsets/ns_conf_pos.py` 与两个启动脚本，`diag/qaqa_pilot_table.py` 加两行对照 | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 05 时半：新增外部对照 ITI 的程序 `scripts/newsets/iti_baseline.py` 与启动脚本 `iti_grid.sh`（探索） | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 16 时半：GPT 第三轮复审（`discussion/validation_dataset/2026-11-22_gpt_review_c.md`）。它的四个复算程序在服务器原样重跑，输出与它的逐字节相同（`results/gpt_replay_c_rerun_20261122/`）；三个补丁已应用：`diag/tq_same_n_decomp.py`（共同题上先取题再排）、`diag/qaqa_gate_fair.py`（标签）、`diag/iti_faithful_input_checks.py`（加严）装到服务器 `diag/`，`iti_faithful_g27_1122.sh` 的启动保护只进仓库。回归与答复见 `discussion/validation_dataset/2026-11-22_reply_c.md` | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 15 时一刻：`scripts/newsets/iti_baseline.py` 的导出检查补丁装到服务器（两个路径，sha 1e6c53d6eff1e8e3）；新增启动脚本 `iti_faithful_g27_1122.sh`，忠实版 ITI 在 Gemma-3-27B 上起跑（网格、选参规则、两种读法与前两个模型相同）；新增文献核对 `novelty/prior_work/2026-11-22_caa_method_spec.md`（CAA 原文与我们的同层均值差对照逐项对比） | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 15 时半（Opus 5.5）：新增 `diag/iti_faithful_input_checks.py`（忠实版 ITI 回答文件与判分输入的只读检查，80 个文件都满足）；`diag/tq_same_n_decomp.py`、`diag/qaqa_gate_fair.py` 的状态仍是未经 GPT 审 | 赵磊（Opus 5.5 代笔） |
| 2026-11-22 | 14 时：`diag/iti_table.py` 加“裁判拒判”的处理。起因：Llama 忠实版 ITI 不看预算的读法 13:56 停在出调参表那一步，程序报四个格点“还没判”；实际判分已完成，是这四格（48 个头的力度 25、30 与 64 个头的力度 25、30）输出成了乱码，裁判对其中 94 条回答在“有没有信息量”一维返回 D（拒判）。改法：这类格点单列、不参与选择，且只在它不可能影响选择时才出表。回归：此前五张调参表（第一版 96 题拟合的两种读法、288 题拟合、论文那种 σ、忠实版预算内）逐字相同；装上后重启失败的那一步，选中的仍是主读数的格点 | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 11 时半：应用 GPT 的两个补丁（`discussion/validation_dataset/2026-11-22_iti_input_checks.patch`：`diag/iti_table.py` 只在声明的网格里选、`scripts/newsets/iti_baseline.py` 导出时拒绝重复或错序的题号；`2026-11-22_qaqa_checks_b.patch`：`diag/qaqa_pilot_table.py` 的对照凑不够 N 条时标“不可比”等六处核对）。`qaqa_pilot_table.py` 另加一处小改：“每题都被迫作答”的两行只看两条臂是否齐全，不再跟着同作答数的那一格一起消失。回归：ITI 第一版四张表逐字相同；(QA)² 两张 470 题的表逐字节相同，570 题原样搬的表按补丁本意变了一格（Qwen3.8-27B 的不写入对照 568 对 569，标不可比）。服务器上 `iti_table.py`、`qaqa_pilot_table.py` 已装，`iti_baseline.py` 等忠实版 ITI 跑完再装。新增 `diag/tq_same_n_decomp.py`、`diag/qaqa_gate_fair.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 10 时（Opus 5.5）：按只读审核改 `iti_baseline.py`（忠实拟合、原子写入）、`diag/iti_table.py`（三道检查）、`iti_free.sh`、`iti_chain.sh`、`iti_grid.sh`（日志名、`ITI_PROGRAM`）；新增 `diag/iti_period_check.py` 与两个启动脚本 | 赵磊（Opus 5.5 代笔） |
| 2026-11-22 | 09 时（Opus 5.5）：ITI 扩到 Gemma-3-12B（赵磊定：先扩一个模型）；新增启动脚本 `iti_free.sh`、`e_hi_llama.sh`；`diag/iti_table.py` 的 `point` 提速并加 `unjudged` | 赵磊（Opus 5.5 代笔） |
| 2026-11-22 | 08 时：ITI 补 `diag/iti_table.py`（预算表、调参集选择、测试集对比）、`diag/iti_gsm8k.py`、`iti_judge.sh`；`iti_baseline.py` 加 GSM8K 阶段；结果放 `results/baselines/iti/` | 赵磊（Fable 5.2 代笔） |
| 2026-11-22 | 复核时更新 ns_positions.py 的镜像摘要；与实验机现行文件相同 | 赵磊（GPT-6.2-Astra 代笔） |
| 2026-11-22 | 登记作答后自判与题型开关的七个程序（`diag/selfjudge_probe.py`、`selfjudge_equal_n.py`、`selfjudge_stage1.py`、`selfjudge_gate.py`、`selfjudge_factqa.py`、`selfjudge_gate_k3.py`、`factqa_nonanswer_diag.py`）与四个 `selfjudge_*.sh` 启动脚本；应用 GPT 第四、五轮的补丁（`discussion/validation_dataset/2026-11-22d_probe.patch`、`2026-11-22d_equal.patch`、`2026-11-22d_equal_stage1.patch`、`2026-11-22e_compat.patch`），K3 的启动脚本照同样写法加占卡锁 | 赵磊（Opus 5.5 代笔） |
| 2026-11-23 | 00 时：登记 2026-11-22 下午到夜里定稿的十八个文件（G4 与 G1–G3、如实句的几项对照、2×2、叠在如实句上的第一步、两条回答挑一条、CAA 的表与向量、配置）；仍在改的几个（`ns_h22.py`、`n1_on_sentence2.py`、`prompt_family.py`、`selfjudge_stack.py` 等）等这一批做完再登记 | 赵磊（Opus 5.5 代笔） |
| 2026-11-23 | 将四个自判脚本的摘要与本次核实的仓库和服务器现行版本对齐 | 赵磊（GPT-6.2-Astra 代笔） |
| 2026-11-23 | 01 时 59 分：应用 GPT 第七轮的 CAA 补丁 `discussion/validation_dataset/2026-11-23_replay/caa_checks.patch`（`diag/caa_table.py` 不再把 `L*.receipt.json` 当能力结果读——原先会在 Gemma-3-12B 的真实目录上报错；`caa_chain.sh`、`caa_judge.sh` 重验已有选择与来源、同模型逐层合并判分缓存），已装到服务器（摘要 73d454370960012a、d774bcddd9614261、23da524974e04fc7），预算表在已测的层上读得出 | 赵磊（Opus 5.5 代笔） |
| 2026-11-23 | 23 时 22 分（执行人丙）：登记此前未登记的 57 个文件：`diag/` 八个（`fill_only.py`、`n1_on_sentence2.py`、`n1_on_sentence3.py`、`prompt_family.py`、`selfjudge_stack.py`、`selfjudge_stack_pick.py`、`sentence_capability.py` 与新写的 `summary_table.py`）、`scripts/` 三个、`configs/prompts/e44_eval_extra_pfam_v1.json`、`launchers/explore_20261120/` 四十五个（每个一行，原有的目录条目不改）。摘要按仓库文件算，与服务器相同（服务器上没找到 `selfjudge_two_answers_chain_1122.sh`、`selfjudge_stack_pick_small_1123.sh` 两个同名文件）；今晚另三位执行人新建的 `fill_only2*`、`fillctl_*`、`caa_after_1123*`、`falseqa_*` 待其完成后再登记 | 赵磊（Opus 5.5 代笔） |
| 2026-11-24 | 08 时：登记 34 个文件与 `keepfix_20261123/` 目录（排期 L 第 9、11 节的补空对照与 FalseQA、两个余额保护、`caa_after_1123.sh`、分模型的 N1 对单 E 两个读数程序、排期 M 的 C 行逐层与两个 Gemma-3 的真假判断、三个题号配置）；新增 `diag/falseqa_table_dryrun.py` 与 `diag/falseqa_dev_recheck.py`；`diag/falseqa_read.py`、`diag/falseqa_dev_read.py`、`diag/qaqa_pilot_table.py` 加裁判拒判格子的处理（留出集读表之前写定）；补上 2026-11-23 `caa_identity.patch` 后三个 CAA 程序没更新的摘要；`caa_night2_1122.sh` 在服务器上换成补丁后的版本；探索脚本目录的个数改为 176 | 赵磊（Fable 5.2 代笔） |
| 2026-11-24 | 08 时 40 分：登记排期 M 第 4 节的四个新文件（`crow2_gen.sh`、`crow2_judge.sh`、`crow2_queue_1124.sh`、`diag/c_row_layers2.py`） | 赵磊（Fable 5.2 代笔） |
| 2026-11-24 | 13 时：登记排期 N 的三个新文件（`diag/depth_scan.py`、`depth_queue_1124.sh`、`depth_queue2_1124.sh`）；探索脚本目录的个数改为 181（08 时 40 分加的三个 `crow2_*` 脚本当时没有计入） | 赵磊（Fable 5.2 代笔） |
| 2026-11-24 | 16 时 30 分：登记 `depth_queue3_1124.sh`，上一版的状态改为已停；目录个数 182 | 赵磊（Fable 5.2 代笔） |
| 2026-11-24 | 19 时 20 分：登记 `diag/depth_gsm.py` 与 `depth_gsm_1124.sh`；目录个数 183 | 赵磊（Fable 5.2 代笔） |
| 2026-11-24 | 20 时 06 分：登记 `diag/depth_late_vs_n1.py` 与 `depth_confirm_1124.sh`；目录个数 184 | 赵磊（Fable 5.2 代笔） |
| 2026-11-24 | 20 时 50 分：登记 `diag/depth_test.py`、`depth_test_judge_1124.sh`、`depth_late_q9_1124.sh`；`depth_gsm.py`（按模型取词元上限与存档目录）与 `depth_late_vs_n1.py`（允许与主表目录重复的相同格子）改后的摘要；目录个数 186 | 赵磊（Fable 5.2 代笔） |
| 2026-11-24 | 21 时 30 分：登记 `depth_test_judge_q9_1124.sh` 与 `depth_late2_q9_1124.sh`；目录个数 188 | 赵磊（Fable 5.2 代笔） |
| 2026-11-24 | 21 时 45 分：登记 `crow2_gen_from_1124.sh`、`crow2_from20_after_1124.sh`、`diag/c_row_layers2_from.py`；目录个数 190 | 赵磊（Fable 5.2 代笔） |
| 2026-11-25 | 14 时：登记 `caa_q27_chain_1125.sh`；`crow2_gen_from_1124.sh` 与 `crow2_from20_after_1124.sh` 的状态改为运行结束；目录个数 191 | 赵磊（Fable 5.2 代笔） |
| 2026-11-25 | 17 时：登记 `crow2_gen_from_1125.sh` 与 `crow2_g27_walkdown_1125.sh`；目录个数 193 | 赵磊（Fable 5.2 代笔） |
| 2026-11-25 | 20 时：登记 `crow2_from_after_1125.sh`；`crow2_g27_walkdown_1125.sh` 的状态补上运行结果；目录个数 194 | 赵磊（Fable 5.2 代笔） |
| 2026-11-25 | 22 时：登记 `split_kinds_1125.patch`（训练一步的省显存补丁，仓库里的 core 未打）与 `diag/split_kinds_check.py`；目录个数 195 | 赵磊（Fable 5.2 代笔） |
| 2026-11-25 | 22 时 29 分：登记 `diag/tfg3_rule_variants.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-25 | 23 时 56 分：登记执行人寅的四个脚本与两个读数程序、主会话的梯度核对程序与启动脚本；目录个数 200 | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 00 时 25 分：`split_kinds_gradcheck_1125.sh` 与 `diag/split_kinds_grad_check.py` 加宽度旁证后的摘要 | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 00 时 48 分：登记 `split_kinds2_1126.patch`；`diag/split_kinds_check.py` 与 `split_kinds_gradcheck_1125.sh` 改后的摘要；目录个数 201 | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 01 时 18 分：登记执行人辰的四个第二版脚本与一个读表副本；目录个数 205 | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 02 时 20 分：登记排期 O 的三个文件（`run_capilot_1126.sh`、`diag/table_capilot_1126.py`、`scripts/review_checks/e44_positions_capilot_1126.py`）；目录个数 206 | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 05 时 36 分：登记 `crow2_after_sk_released_1126.sh`；`crow2_after_sk_1125.sh` 的状态；目录个数 207 | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 05 时 55 分：登记 `diag/c_layer_training_look_1126.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 14 时 22 分：登记六个只读的分析程序（`diag/e_transitions_1126.py` 等） | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 14 时 24 分：登记 `diag/own_blank_c_1126.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 14 时 29 分：登记 `diag/falseqa_ruleZ_1126.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 15 时 12 分：登记 `run_ecmmlu_1126.sh` 与 `diag/table_ecmmlu_1126.py`；目录个数 208 | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 15 时 57 分：登记 `diag/first_pass_blank_1126.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 17 时 30 分：登记排期 O 第 6 节与排期 P 的六个文件（两个启动脚本、四个程序）；目录个数 210 | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 18 时 09 分：`run_twolevel_1126.sh` 的状态更新为已运行完 | 赵磊（Fable 5.2 代笔） |
| 2026-11-26 | 21 时 32 分：登记 `diag/first_vs_second_1126.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-27 | 02 时 47 分：登记 `diag/n1_flow_rule_1127.py`、`diag/first_pass_blank_rule_1127.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-27 | 04 时 50 分：登记排期 P 第 5 节甲段的四个文件；目录个数 211 | 赵磊（Fable 5.2 代笔） |
| 2026-11-27 | 06 时 38 分：登记排期 P 第 5 节乙段的四个文件；目录个数 212 | 赵磊（Fable 5.2 代笔） |
| 2026-11-27 | 08 时 22 分：登记 100 题判分的三个文件；目录个数 213；改正上一行的"06 时 38 分" | 赵磊（Opus 5.5 代笔） |
| 2026-11-27 | 08 时 35 分：登记 `q100_conflict_use_1127.py`；`run_q100_gate2_1127.sh` 改不一致检查后的摘要 | 赵磊（Opus 5.5 代笔） |
| 2026-11-27 | 12 时 58 分：`run_q100_gate2_1127.sh` 加 `more` 一段后的摘要 | 赵磊（Opus 5.5 代笔） |
| 2026-11-28 | 00 时 03 分：登记 `simple_ec_1127.py` | 赵磊（Opus 5.5 代笔） |
| 2026-11-28 | 01 时 48 分：登记 `fqa_premise_split_1128.py` | 赵磊（Opus 5.5 代笔） |
| 2026-11-28 | 01 时 53 分：`simple_ec_1127.py` 加 GPT 简版后的摘要 | 赵磊（Opus 5.5 代笔） |
| 2026-11-28 | 14 时 30 分：登记 `routes_1128.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-28 | 18 时 38 分：`routes_1128.py` 加"M"一行后的摘要 | 赵磊（Fable 5.2 代笔） |
| 2026-11-28 | 19 时 16 分：登记排期 Q 的四个文件（题库、辅助、读表、启动脚本）；目录个数 214 | 赵磊（Fable 5.2 代笔） |
| 2026-11-28 | 20 时 33 分：登记排期 Q 的独立重算程序；读表程序与启动脚本两行的状态更新 | 赵磊（Fable 5.2 代笔） |
| 2026-11-28 | 21 时 27 分：排期 Q 的读表程序、独立重算、启动脚本三行的状态更新（全量跑完） | 赵磊（Fable 5.2 代笔） |
| 2026-11-28 | 23 时 26 分：登记排期 R 的离线重算程序与各自学的四个文件、启动脚本；目录个数 215 | 赵磊（Opus 5.5 代笔） |
| 2026-11-29 | 00 时 58 分：各自学的启动脚本只训练中间 50% 的层（排期 R 第 4 节） | 赵磊（Opus 5.5 代笔） |
| 2026-11-29 | 01 时 27 分：登记排期 R6 的选层程序、模型配置与两个启动脚本；目录个数 217 | 赵磊（Opus 5.5 代笔） |
| 2026-11-29 | 01 时 37 分：登记排期 R10 的读表程序 | 赵磊（Opus 5.5 代笔） |
| 2026-11-29 | 16 时 4x 分：登记排期 R 第 3.4 节的四个只读程序（`tables_p1_1129.py`、`t5_p1_1129.py`、`t6_p1_1129.py`、`csingle_1129.py`） | 赵磊（Fable 5.2 代笔） |
| 2026-11-29 | 21 时 5x 分：登记排期 S 的 S0、S1 三个文件（`dircos_1129.py`、`p1024_read_1129.py`、`p1024_1129.sh`） | 赵磊（Fable 5.2 代笔） |
| 2026-11-29 | 22 时 4x 分：登记 `p1024_extra_1129.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-29 | 23 时 3x 分：排期 S 的 S2（选层程序与启动脚本重写、写入程序加同层、单元测试）、S3（C 重学的启动脚本与读表）、S15（四个离线程序）登记 | 赵磊（Fable 5.2 代笔） |
| 2026-11-30 | 00 时 4x 分：`relayer_1128.sh` 改一处（行中注释），校验和更新；登记 C 重学的对照表 | 赵磊（Fable 5.2 代笔） |
| 2026-11-30 | 08 时 5x 分：登记试跑之后的四个只读程序与一个探索用启动脚本 | 赵磊（Fable 5.2 代笔） |
| 2026-11-30 | 13 时 3x 分：登记逐层逐档的探索与 2,048 上限的 GSM8K 各两个文件 | 赵磊（Fable 5.2 代笔） |
| 2026-11-30 | 17 时 4x 分：登记 `p512_read_1130.py` | 赵磊（Fable 5.2 代笔） |
| 2026-11-30 | 19 时 0x 分：登记三个大模型中点前后探索的启动脚本与读数程序 | 赵磊（Fable 5.2 代笔） |
| 2026-11-30 | 23 时 1x 分：登记前一半各层 MMLU 逐档探索的启动脚本与读数程序（探索已停） | 赵磊（Fable 5.2 代笔） |
| 2026-12-02 | 21 时 1x 分：撤回 11-29 写入程序里的同层改动（恢复 4438a282d3e0c12c）；登记同层外挂 `scripts/review_checks/e44_samelayer.py` 与单元测试 `diag/test_same_layer_split_1202.py` | 赵磊（Opus 5.5 代笔） |
| 2026-12-03 | 18 时 4x 分：新增 `select/`（选 E、选 C 的统一程序，五个模型共用，15 个文件，含配置 `configs/newsets/sel1203_models.json`；待 GPT 审，审核请求 `discussion/work_queue/2026-12-03_selection_programs_review_request.md`）；登记 12-01 至 12-03 上午按模型各写一份的 60 个旧脚本（只作已量数字的来历，不再用来跑） | 赵磊（Fable 5.2 代笔） |
| 2026-12-03 | 23 时：`select/` 按 GPT 的审核（a7d2533，十条）改过，改法与测试见 `discussion/work_queue/2026-12-03_selection_programs_review_reply.md`；删去常驻判分循环 `sel_judge_watch.sh`（判分不再交 GPT 那边执行）；新增排队脚本、两个对拍工具、向流式接入点发判分请求的程序、一批判分的启动脚本，和裁判配置两份（原配置原样收入；新配置把裁判换成 `gpt-6.2-sol`）。赵磊 12-03 定：全部改用 GPT 判，DeepSeek 的判定作废 | 赵磊（Fable 5.2 代笔） |
| 2026-12-04 | 0 时：新增 `select/sel_walk.sh`（自动往下查）；`select/sel_judge_fill.py` 改两处（回复不是判定时再问、不存成判定；等锁而不是报错退出，拿到锁后再读已有回复） | 赵磊（Fable 5.2 代笔） |
| 2026-12-04 | 1 时：`select/sel_walk.sh` 只补 TriviaQA 缺的那一段（同一段题不再出现两份生成文件）；`select/sel_judge_export.py` 在一格有几份回答相同的生成文件时，优先用新目录里的那一份（旧目录里的导不出判分清单） | 赵磊（Fable 5.2 代笔） |
| 2026-12-04 | 2 时：`select/sel_run.sh` 修一处错：GSM8K 那一段里“每格还差哪几段”的表和“每张卡要留多少显存”用了同一个变量名，等卡的循环因此中断、没拿到卡就开跑（12-04 凌晨第一次真跑 GSM8K 时出现，任务当即失败，没有产生数据）；改名并加检查：没拿到应有的卡数就报错 | 赵磊（Fable 5.2 代笔） |
| 2026-12-04 | 4 时：两处修改。① `select/sel_adopt.py`：回答文字为空的不算“交了回答”。原来只看引擎的文字规则那一个标记；判分那边的 `sel_judge.py` 一直把空回答算没交，两边在 Qwen3.8-27B 的空回答上对不上，清单程序因此报错停下（其余四个模型没有空回答）。② Gemma-3-27B 的 MMLU 7,021 道改用算它基线的那个程序 `scripts/capability/g27_scored_positions.py`（GPT 12-01 写，原样复制）：配置新增 `mmlu_entry`（默认 `cap_mcq_sweep.py`，这个模型单独指定）；`sel_adopt.py mmlu-entry` 核对程序文件的 sha256 与配置一致、并且就是写出该模型基线文件的那个程序；`sel_run.sh` 按它来跑；收记录时，候选文件和基线文件不是同一个程序写的就拒收。配置里这个模型改为占一张卡（引擎本来就只把它放在一张卡上）。测试加 7 项 | 赵磊（Fable 5.2 代笔） |
| 2026-12-04 | 7 时：新增第三步的程序（`select/sel_final_run.sh`、`sel_final_adopt.py`、`sel_final_judge.py`、`sel_final_judge.sh`、`sel_final.py`、配置 `configs/newsets/sel1203_final.json` 和三份测试）；同层入口 `scripts/review_checks/e44_samelayer.py` 按 GPT 12-02 的四条改完，新增核对程序 `samelayer_identity.py` 和测试；新增人工判定的登记 `select/sel_human.py`，`sel_judge.py` 加一处读它。都待 GPT 审，审核请求 `discussion/work_queue/2026-12-04_final_step_review_request.md`。测试题和 FalseQA 上没有生成、读取或判分过任何回答 | 赵磊（Fable 5.2 代笔） |
| 2026-12-04 | 12 时：加第二个裁判。赵磊 12-04 定：GPT 判过的回答都由 `claude-opus-5.5` 再判一遍，两家不一致的由他人工打分。改 `select/sel_judge.py`、`sel_judge_fill.py`、`sel_judge_batch.sh`、`sel_final_judge.py`、`sel_final_judge.sh`、`sel_human.py`，新增 `select/test_sel_judge_two.py` 和配置 `configs/judges/two_axis_v6_opus55.json`。在 Qwen3.5-9B 调参题的真实回复上演练过（临时目录，105 格 15,506 处，与另写的逐条对比工具无一不同）；正式目录的记录还没有按两家重建。待 GPT 审 | 赵磊（Fable 5.2 代笔） |
| 2026-12-04 | 13 时：`select/sel_judge_fill.py` 加两处。一，回复里判定字母单独占一行（先解释、最后一行给字母，或第一行是带修饰的字母）而整段读不出时，按那个字母算；用 112 条真实回复核对，110 条读出、2 条确实没给字母。二，接入点始终返回空内容的请求存成“读不出”的标记，使这一批能出记录。两处都只在发送时起作用，判分引擎不改。待 GPT 审 | 赵磊（Fable 5.2 代笔） |
| 2026-12-04 | 16 时：加第三个裁判的机制。赵磊 15:10 定不再人工打分，两家裁判不一致时由第三个模型定。新增 `select/sel_third.py`（列出两家不一致的回答、把“三家里两家得分相同”的决定写进登记表、用缓存重算核对）和它的测试；`select/sel_judge_fill.py` 加 `--only-inputs`（只发指定回答的请求）；`select/sel_judge.py` 加 `--third-config`（只加第三家的身份、合同字符串和一道检查，不改怎么算分）；两个启动脚本加可选的三步。第三家用哪个模型还没定（他要 Gemini 4，网关上 12-03 起下线），所以启动脚本默认不启用第三家；`configs/judges/two_axis_v6_gemini31pro.json` 只是演练用的替身。在 Qwen3.5-9B 的真实回答上演练过两批（106 份成绩、16,482 处，与独立工具逐条一致）。待 GPT 审 |
