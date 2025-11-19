# REER_DeepWriter 重现实验说明（复现步骤）

本文档用中文说明我在本次会话中执行的操作，以便你在本地复现实验并调试。包含所用工具、关键文件、逐步命令、健康检查与故障排查建议。

---

## 摘要

目标：使用本地 vLLM OpenAI-compatible API（generator + judge 两个服务器）运行仓库中的推理/合成管道 `synthesize_deep_reasoning/synthesize.py`，输入改为 `wholetest/input_wrapped_fixed.json`，并将输出文件前缀设置为 `wholetest/results/output_1`（即产生 `output_1_*` 文件）。

在本次复现中我遇到 judge vLLM 在初始化时和 PyTorch Inductor 相关的编译/探测（nvcc）问题。为了完成一次成功的端到端执行，我临时：
- 生成并使用 `wholetest/run_config_input2_1_no_judge.yaml`（禁用 judge）来先跑出 `output_1_*`，以便验证 pipeline 本身可运行。
- 同时保留 judge 启动日志，以便后续解决 judge 初始化问题后再用 judge 重跑。

---
export PYTORCH_NVFUSER_DISABLE=1

REER_DeepWriter — 实验记录与复现说明

简介
+ 本文档总结如何在本仓库中使用本地 vLLM 服务（generator + judge）运行 `synthesize_deep_reasoning/synthesize.py` 的实验流程、关键配置、常见问题与排查方法，便于复现和后续调参。

本次实验要点
+ 输入文件：`wholetest/input_wrapped_fixed.json`（JSON 数组，包含每项的 `index`、`question`、`solution` 等字段）。
+ Generator 模型（大模型）：`/mnt/nvme/quan/LLM-Models/qwen2-5-32b-instruct/`，作为 vLLM server，通常监听 `127.0.0.1:2233`。
+ Judge 模型（评分/后验）：`/mnt/nvme/quan/LLM-Models/qwen3-8b-base/`，作为 vLLM server，通常监听 `127.0.0.1:22233`。
+ 关键脚本/模块：`synthesize_deep_reasoning/synthesize.py`（主流水线）、`synthesize_deep_reasoning/model_utils.py`（LM 封装）、本次使用的 config：`wholetest/run_config_input2_2_with_judge.yaml`。

本次运行结果（示例）
+ 输出文件：
  - `wholetest/results/output_2_0_rk0_meta.jsonl`（完整 JSON 元数据，包含 thinking_traces、refinements、ppl 等）
  - `wholetest/results/output_2_0_rk0_thinking.txt`（人类可读的思维轨迹文本）
+ 重要日志：
  - `REER_DeepWriter-main/logs/gen_2233.log`（generator vLLM 启动日志）
  - `REER_DeepWriter-main/logs/judge_22233.log`（judge vLLM 启动日志）
  - `REER_DeepWriter-main/logs/synthesize_output2_with_judge.log`（本次 synth 运行日志）
+ 运行耗时参考：日志中显示 "Total time elapsed for 400 queries: 14.42 minutes"（实际耗时受模型、GPU 与输入长度影响）。

如何复现（步骤）
1) 启动 generator vLLM server（示例）
```bash
# 在虚拟环境中启动（GPU/参数按需调整）
nohup env /home/yuhan/work/REER_DeepWriter-main/.venv/bin/python -m vllm.entrypoints.openai.api_server \
  --model /mnt/nvme/quan/LLM-Models/qwen2-5-32b-instruct/ --port 2233 --disable-log-requests \
  --max-model-len 32000 -tp 1 --gpu-memory-utilization 0.4 --trust-remote-code \
  > REER_DeepWriter-main/logs/gen_2233.log 2>&1 &
```

2) 启动 judge vLLM server（示例）
```bash
# 推荐使用较空闲的 GPU，例如 GPU 6；并设置 PYTORCH_CUDA_ALLOC_CONF 以减少碎片问题
nohup env TORCH_COMPILE_DISABLE=1 PYTORCH_NVFUSER_DISABLE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
  CUDA_VISIBLE_DEVICES=6 /home/yuhan/work/REER_DeepWriter-main/.venv/bin/python -m vllm.entrypoints.openai.api_server \
  --model /mnt/nvme/quan/LLM-Models/qwen3-8b-base/ --port 22233 --disable-log-requests --max-model-len 16000 \
  -tp 1 --gpu-memory-utilization 0.6 --trust-remote-code > REER_DeepWriter-main/logs/judge_22233.log 2>&1 &
```

3) 检查 judge 健康（等待返回 200）
```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:22233/health
```

4) 运行 synth pipeline（示例：带 judge 的 config）
```bash
nohup env PYTHONPATH=/home/yuhan/work/REER_DeepWriter-main/REER_DeepWriter-main \
  /home/yuhan/work/REER_DeepWriter-main/.venv/bin/python -m synthesize_deep_reasoning.synthesize \
  --config_file wholetest/run_config_input2_2_with_judge.yaml \
  --model /mnt/nvme/quan/LLM-Models/qwen2-5-32b-instruct/ --posterior_model "" --port 2233 \
  --rank 0 --total-ranks 1 --num-cpus 4 > REER_DeepWriter-main/logs/synthesize_output2_with_judge.log 2>&1 &
```

文件命名规则
- 输出文件名由 config 中 `output.file_prefix` 决定，格式：
  - `{file_prefix}_{index}_rk{rank}_meta.jsonl`
  - `{file_prefix}_{index}_rk{rank}_thinking.txt`

常见问题与解决方法
- judge 无法启动或 engine 初始化失败：
  - KV cache 内存不足：增大 `--gpu-memory-utilization` 或减小 `--max-model-len`。
  - Inductor probe 需要 nvcc：设置 `TORCH_COMPILE_DISABLE=1 PYTORCH_NVFUSER_DISABLE=1`，或安装 CUDA toolkit。
  - CUDA 内存碎片/ OOM：设置 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 或换空闲 GPU。

- synth 报 ConnectionRefused：检查 judge `/health`、judge 日志的 EngineCore trace、以及端口占用。

可调参数速查
- 生成被截断：增加 generator 的 `model_args.max_tokens`（本次已 +20% 至 240）；judge 的 `max_tokens` 也可相应增加（本次 154）。

快速调试命令
```bash
curl -s -o /dev/null -w '%{http_code}\n' http://127.0.0.1:22233/health
tail -n 200 -f REER_DeepWriter-main/logs/judge_22233.log
tail -n 200 -f REER_DeepWriter-main/logs/synthesize_output2_with_judge.log
ls -lah wholetest/results/output_2* || true
pid=$(cat REER_DeepWriter-main/logs/synthesize_output2_with_judge.pid 2>/dev/null || true)
[ -n "$pid" ] && kill "$pid"
```

下一步建议
- 继续实验请用新的 `output` 前缀（如 `output_3`）以免覆盖结果；可选：备份当前输出、生成下一个 run_config、或并行运行多条输入。

备注
- 本 README 用于快速复现；如需依赖锁定、Dockerfile、或系统级 CUDA 安装步骤，我可以进一步补充。

文件位置
- 本文件：`/home/yuhan/work/REER_DeepWriter-main/REPRODUCE_README.md`
- 配置示例：`wholetest/run_config_input2_2_with_judge.yaml`

-- 结束 --
```bash
cd /home/yuhan/work/REER_DeepWriter-main/REER_DeepWriter-main
env TORCH_COMPILE_DISABLE=1 \
  /home/yuhan/work/REER_DeepWriter-main/.venv/bin/python -m synthesize_deep_reasoning.synthesize \
  --config_file /home/yuhan/work/REER_DeepWriter-main/wholetest/run_config_input2_1_no_judge.yaml \
  --model /mnt/nvme/quan/LLM-Models/qwen2-5-32b-instruct/ \
  --posterior_model "" \
  --port 2233 --rank 0 --total-ranks 1 --num-cpus 4  |& tee /home/yuhan/synthesize_run_no_judge.log
```

- 带 judge（在 judge 服务就绪后运行）

```bash
cd /home/yuhan/work/REER_DeepWriter-main/REER_DeepWriter-main
env TORCH_COMPILE_DISABLE=1 \
  /home/yuhan/work/REER_DeepWriter-main/.venv/bin/python -m synthesize_deep_reasoning.synthesize \
  --config_file /home/yuhan/work/REER_DeepWriter-main/wholetest/run_config_input2_1.yaml \
  --model /mnt/nvme/quan/LLM-Models/qwen2-5-32b-instruct/ \
  --posterior_model /mnt/nvme/quan/LLM-Models/qwen3-8b-base/ \
  --port 2233 --rank 0 --total-ranks 1 --num-cpus 4  |& tee /home/yuhan/synthesize_run_with_judge.log
```

说明：`--port 2233` 告诉 pipeline generator 在 2233；pipeline 会自动把 judge 的端口设为 `2<port>`（即 22233）。

7) 检查输出

```bash
ls -l wholetest/results
# 查看 thinking 文本
sed -n '1,200p' wholetest/results/output_1_0_rk0_thinking.txt
# 查看 meta JSON
jq . wholetest/results/output_1_0_rk0_meta.jsonl
```

---

## 常见问题与故障排查

1. vLLM 进程在启动时崩溃并在日志中看到 `PermissionError: [Errno 13] Permission denied: 'nvcc'` 或者找不到 `nvcc`：
   - 原因：PyTorch Inductor 在 probe/compile 时尝试调用 `nvcc`（CUDA 编译器），但系统没有 `nvcc` 或没有执行权限。
   - 解决：
     - 安装 CUDA Toolkit（包含 `nvcc`）并确保 `nvcc` 在 PATH，可执行；或
     - 以临时方式禁用 Torch 编译/Inductor：设置 `TORCH_COMPILE_DISABLE=1` 或 `PYTORCH_NVFUSER_DISABLE=1` 环境变量，或传递 vLLM 启动参数以禁用编译（但性能可能较差）。

2. judge 端口一直不返回 200：
   - 检查 `logs/judge_22233.log` 的尾部，看 engine 初始化是否完成（在日志中会出现 `Starting vLLM API server` 或类似的 `Started server process`），以及有没有 worker 抛错。
   - 如果日志中有 Inductor / nvcc 错误，按上面办法处理。

3. synthesize.py 抛 KeyError 或 JSON 解析错误：
   - 确认输入为 JSON 数组，且每个 entry 至少包含 `index`、`question`、`solution` 字段。我已生成 `wholetest/input_wrapped_fixed.json`，供你直接使用。

4. Ray 本地模式的警告（metrics/agent、磁盘使用等）：
   - 无需理会大多数非致命警告，但如果 `/tmp` 或 Ray session 目录磁盘空间不足，会影响运行，请清理或配置 Ray 的 spill 目录。

---

## 我所做的额外代码/调试说明（便于你审查）

- `debug_run_item.py`：一个调试脚本，它会把 `synthesize` 的模型加载和对第一个 item 的 `_process_item_impl` 调用串起来以便快速复现单条出错情况；路径：`/home/yuhan/work/REER_DeepWriter-main/debug_run_item.py`。
- 我在 `synthesize_deep_reasoning/synthesize.py` 中增加了对 vLLM server 返回结构（dict vs list）时的兼容处理，避免在解析 `rollout_offsets` 或 `rollout_logps` 时出现 `KeyError`。该修改是低风险的容错改动。

---

## 建议的调试顺序（当 judge 无法启动时）

1. 先单独启动 generator 并确认 `curl http://127.0.0.1:2233/health` 返回 200。
2. 使用 `run_config_input2_1_no_judge.yaml` 跑一次 pipeline，确认 pipeline 自身逻辑和输入/输出均正确（这一步已为你完成并生成 `output_1_*`）。
3. 同时观察 `logs/judge_22233.log`，如果 judge 在初始化时报错（尤其是和 `nvcc`、Inductor、permission 有关），先决定是否在系统层面安装 CUDA Toolkit。
4. judge 准备就绪后，用带 judge 的配置重跑以得到带 posterior/PPL 的输出。

---

## 需要你提供/确认的内容（如果要我继续帮你自动化）

- 如果你希望我继续等待 judge 完成并用 judge 重跑，请确认你同意：
  - 我会轮询 judge 的 `/health` 与日志，judge 一旦就绪我会重跑 `synthesize.py`（带 judge），并把新生成的 `output_1_*` 文件路径报告给你；或者
  - 你愿意自己安装 CUDA 工具链（nvcc）并告诉我何时完成（我将再尝试启动 judge）。

---

如果你愿意，我也可以把上面关键步骤写成一个小 shell 脚本（可选择：启动 generator、启动 judge、等待 judge 就绪并运行 synthesize），但 judge 启动的 nvcc/inductor 问题需要人工或管理员权限来解决（安装 CUDA）。

如果需要我现在把这些命令写成脚本或展示 `output_1_0_rk0_thinking.txt` 的内容，请回复我你想要的下一步。祝复现顺利！
