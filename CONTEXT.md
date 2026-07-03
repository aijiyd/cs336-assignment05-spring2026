# CONTEXT

当前正在做：补齐 GRPO 实验脚本的 off-policy 训练逻辑。

上次停在：`cs336_alignment/train_grpo.py` 已支持 `--training_mode on_policy/off_policy`；off-policy 会在 rollout 后先保存旧策略 `old_log_probs`，再把同一批 rollout 切成多个 train batch 连续更新。

关键决定：off-policy 部分仍放在 `main()` 主流程中，并用中文注释明确标出；`grpo/gspo` clipping 会记录 `clip_fraction`，`grpo/gspo` 模式必须传 `--cliprange`。

当前验证结果：`.venv/bin/python -m pytest -q` 通过，结果为 `33 passed`。
