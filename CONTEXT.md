# CONTEXT

当前正在做：完成 `grpo_experiments_standard_on_policy` 标准 on-policy GRPO 实验脚本。

上次停在：已新增 `cs336_alignment/train_grpo.py`，脚本可按作业默认参数运行 OLMo-2-0425-1B 在 GSM8K 上的标准 on-policy GRPO 训练，并记录本地 jsonl / 可选 wandb 指标。

关键决定：训练脚本主流程集中在 `main()` 中，按“加载数据 -> 初始化模型和 vLLM -> 同步权重 -> 生成 rollout -> GRPO 更新 -> 验证和日志”顺序写清楚，步骤用中文注释；未实际跑 GPU/vLLM 大实验，只验证了代码入口和单元测试。

当前验证结果：`.venv/bin/python -m pytest -q` 通过，结果为 `33 passed`。
