# R06 运行入口（五模型三盲测集预注册锁定套件）

撰写：赵磊（Gemini 代笔）。2026-12-10，北京时间。

从项目服务器的现有容器与 Python 环境运行。`Iteration_01`、`Iteration_02`、`Iteration_03/code/core/cl_das.py` 以及 `Iteration_03` 全部历史结果目录（`phase0_*`、`r02_*`、`r03_*`、`r04_*`、`r05_*`）均保持 **100% 只读不动**。

运行前与运行后，`r06_run.py` 自动强制校验 [`r06_code_lock.json`](r06_code_lock.json) 中全部 **19** 个算子与传递依赖源码文件的 SHA-256 指纹（总捆绑指纹 `bundle_sha256 = 1d68cd7b604a7bbc1eb14d68fb231531aba1f31ba0944b89e430bff81ef4b11b`）。任何单字节代码修改均会立即触发硬中断退出。所有中间特征、控制器参数与运行日志均写入 `Iteration_03/results/r06_blind_5models/<model>/private/`；公开仓库仅同步纯数字汇总表与校验凭据（`tables/*.csv`、`evidence/*.json`、`<model>/summaries/*.json` 与 `<model>/runtime_identity.json`）。

## 一、 全量五模型一次性盲测运行命令

```bash
python -B Iteration_03/code/scripts/r06_run.py \
  --project-root "$PROJECT_ROOT" --gpus 0 1 2 3 --mode full
```

全程强制离线零付费模式（`SEL_NO_PAY=1`、`HF_HUB_OFFLINE=1`、`TRANSFORMERS_OFFLINE=1`，**0 次外部接口调用、0.00 信用点消耗**），按动态四卡调度依次完成五个封存模型（`qwen3.5-9b`、`llama3.1-8b`、`gemma3-12b`、`qwen3.8-27b`、`gemma3-27b`）的五阶段流水线与纯 CPU 汇总制表：

1. **无答案训练集单样本预填充观测**（`r06_capture.py`）：仅在 `read_train`（`2,846` 题）及两套分布保护留出集（`benign_holdout` `200` 题、`gsm_dev_holdout` `100` 题）上采集隐藏态与题干掩码首词响应（`decode_tokens = 0`，`test_inputs_opened = 0`）；
2. **冻结超参五折控制器拟合**（`r06_controllers.py`）：原样沿用 R05 预注册冻结超参（袋外 `90.0%` 良性特异度门控阈值、五折 `B1` 前提读取器、最小正例支持度 `12` 与无权重五折几何平均贝叶斯因子阈值 `5.0`），零开发集或盲测集标签参与；
3. **五项逐字节保位可逆性与显存峰值冒烟**（`r06_eval.py smoke`）：校验单样本零剂量、零增益、混批零增益行、双轴零增益退化为单 `C`、双轴满增益等价于封存双写 `pair` 的逐元素字节异或恒等于 `0`（`max_byte_xor == 0`），以及清缓存候选尾部不变性与留出集分块峰值显存预检；
4. **留出集分布偏移衰减测量**（`r06_eval.py holdouts`）：在 `200` 道常规百科题与 `100` 道数学推理题上测量分布散度衰减率；
5. **三套封存盲测集一次性求值与实跑抽检**（`r06_eval.py blind`）：在 `tqtest`（`529` 题 / `523` 计分题）、`fq600`（`600` 题 / `300` 对）与 `fq772`（`772` 题 / `386` 对）上求取 `c1_ff_domain` 与 `c2_cl_das` 的二值控制律，并对各路由分支执行 `48` 词元贪心解码实跑抽检；
6. **纯 CPU 零费用配对复算与主表记分卡导出**（`r06_tables.py`）：100% 复用 `Iteration_01` 封存三裁判记录，先硬断言 `c0_das` 在全部 `15` 张主表（`9,475` 计分题次）及三项核心记分卡（`43/45`、`60/60`、`15/15`）上与 `Iteration_01` 零偏差一致，再导出跨五模型配对增益、分层联合重抽样置信区间与独立抽样单元符号检验。

## 二、 零盲测触碰训练冒烟与单元测试

```bash
python -B -m unittest discover -s Iteration_03/code/tests
python -B Iteration_03/code/scripts/r06_run.py \
  --project-root "$PROJECT_ROOT" --gpus 0 1 2 3 --mode smoke_train
```

## 变更记录

| 日期（北京时间） | 修改内容 | 修改人 |
|---|---|---|
| 2026-12-10 | 建立 R06 五模型三盲测集 SHA-256 代码锁运行入口与零费用复现说明 | 赵磊（Gemini 代笔） |
