# CS336 Spring 2026 Assignment 5: Alignment

完整作业说明见：

- [cs336_spring2026_assignment5_alignment.pdf](./cs336_spring2026_assignment5_alignment.pdf)
- [cs336_spring2025_assignment5_supplement_safety_rlhf.pdf](./cs336_spring2025_assignment5_supplement_safety_rlhf.pdf)

## 当前完成情况

当前自动化测试覆盖的内容已经全部通过。

测试命令：

```sh
.venv/bin/python -m pytest -q
```

结果：

```text
33 passed
```


## 已完成

| 模块 | 完成内容 | 结果解释 |
|---|---|---|
| Prompting Baselines | 实现 GSM8K 数据读取、prompt 模板加载、vLLM 批量调用、答案评分流程 | 脚本已经具备跑 baseline 的完整流程；真实准确率需要在有 vLLM/GPU 环境下运行后记录 |
| Metrics | 实现 MMLU 选项解析和 GSM8K 数字答案解析 | 能从模型输出中提取可评分答案，无法解析时返回 `None` |
| Tokenization | 实现 prompt + response 拼接、右移 labels、response mask 和 padding | 输入、标签和 mask 能正确对齐，response 部分可单独计算 loss |
| Response Log Probs | 实现模型输出 token log-prob，并支持 token entropy | 能得到每个 label token 的条件概率，用于 GRPO、SFT、DPO 等训练目标 |
| Rollout Rewards | 实现 rollout response 的 reward、format reward、answer reward 汇总 | 能把奖励函数输出转成训练需要的 reward tensor，并记录平均奖励 |
| Group Normalized Rewards | 支持 GRPO / Dr.GRPO / RFT / MaxRL 相关的 baseline 和 advantage normalization | 能按 group 对 reward 做均值基线、标准差归一化、均值归一化或不归一化 |
| Policy Gradient Loss | 支持 on-policy、no-clip、GRPO clipping、GSPO sequence-level clipping | 能计算不同 RL 变体需要的逐 token policy gradient loss |
| Microbatch Loss Aggregation | 支持 `sequence` 和 `constant` 两种 loss normalization | 能正确处理不同作业变体里的 loss 缩放方式 |
| GRPO Train Step | 实现 tokenization、reward、advantage、log-prob、loss、反向传播、梯度累积、梯度裁剪和 optimizer step | 已能完成一个标准 GRPO 训练步，并支持测试中的 on-policy/off-policy 变体 |
| SFT Masked Normalize | 实现按 mask 求和并除以指定常数 | 用于只在 response token 上计算训练损失 |
| SFT Microbatch Train Step | 实现 SFT microbatch loss 和 backward | 能配合梯度累积正确缩放 loss |
| Packed SFT Dataset | 实现 Alpaca SFT 格式化、EOS 添加、定长 packing、`input_ids` / `labels` 构造 | 能把 jsonl 训练数据打包成固定长度语言模型训练样本 |
| Batch Iterator | 实现基于 `DataLoader` 的 batch 迭代 | 能按 batch size 输出训练批次，支持 shuffle |
| DPO Loss | 实现单样本 DPO loss | 能比较 chosen/rejected response 在 policy model 和 reference model 下的相对偏好差异 |


## 本地运行方法


```sh
uv run pytest -q
```

标准 on-policy GRPO 实验脚本：

```sh
.venv/bin/python -m cs336_alignment.train_grpo \
  --model_id allenai/OLMo-2-0425-1B \
  --prompt_path cs336_alignment/prompts/r1_zero.prompt \
  --train_path data/gsm8k/train.jsonl \
  --val_path data/gsm8k/test.jsonl
```

off-policy GRPO 实验示例：

```sh
.venv/bin/python -m cs336_alignment.train_grpo \
  --training_mode off_policy \
  --train_batch_size 8 \
  --gradient_accumulation_steps 1 \
  --importance_reweighting_method grpo \
  --cliprange 0.2
```

## 目录文件说明

| 文件 | 职责 |
|---|---|
| `cs336_alignment/prompting_baselines.py` | 跑 GSM8K prompting baseline |
| `cs336_alignment/tokenize_prompt_and_output.py` | 构造 `input_ids`、`labels`、`response_mask` |
| `cs336_alignment/get_response_log_probs.py` | 从模型 logits 中取 label token 的 log-prob |
| `cs336_alignment/compute_rollout_rewards.py` | 计算 rollout reward 和日志指标 |
| `cs336_alignment/compute_group_normalized_rewards_grpo.py` | 计算 group-normalized advantage |
| `cs336_alignment/compute_policy_gradient_loss_on_policy.py` | 计算 policy gradient loss |
| `cs336_alignment/aggregate_loss_across_microbatch_sequence.py` | 聚合 microbatch loss |
| `cs336_alignment/grpo_train_step_standard_on_policy.py` | 执行一个 GRPO 训练步 |
| `cs336_alignment/train_grpo.py` | 运行标准 on-policy GRPO 实验脚本 |
| `cs336_alignment/masked_normalize.py` | 按 mask 求和并归一化 |
| `cs336_alignment/sft_microbatch_train_step.py` | 执行 SFT microbatch 反向传播 |
| `cs336_alignment/packed_sft_dataset.py` | 构造 packed SFT dataset |
| `cs336_alignment/compute_per_instance_dpo_loss.py` | 计算单样本 DPO loss 需要的 response log-prob |
| `tests/adapters.py` | 把测试入口连接到自己的实现 |
