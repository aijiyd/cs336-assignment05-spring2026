from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import cast

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, PreTrainedTokenizerBase

from cs336_alignment.drgrpo_grader import r1_zero_reward_fn
from cs336_alignment.get_response_log_probs import get_response_log_probs
from cs336_alignment.grpo_train_step_standard_on_policy import grpo_train_step
from cs336_alignment.tokenize_prompt_and_output import tokenize_prompt_and_output
from cs336_alignment.vllm_utils import VLLMServer


def main() -> None:
    parser = argparse.ArgumentParser(description="Run GRPO on GSM8K.")
    parser.add_argument("--model_id", type=str, default="allenai/OLMo-2-0425-1B")
    parser.add_argument("--train_path", type=str, default="data/gsm8k/train.jsonl")
    parser.add_argument("--val_path", type=str, default="data/gsm8k/test.jsonl")
    parser.add_argument("--prompt_path", type=str, default="cs336_alignment/prompts/r1_zero.prompt")
    parser.add_argument("--output_dir", type=str, default="outputs/grpo_standard_on_policy")
    parser.add_argument("--run_name", type=str, default=None)

    parser.add_argument("--n_train_examples", type=int, default=6400)
    parser.add_argument("--n_val_examples", type=int, default=1024)
    parser.add_argument("--num_rollout_steps", type=int, default=200)
    parser.add_argument("--eval_every", type=int, default=10)
    parser.add_argument("--log_rollouts_every", type=int, default=40)

    parser.add_argument("--rollout_batch_size", type=int, default=256)
    parser.add_argument("--train_batch_size", type=int, default=256)
    parser.add_argument("--group_size", type=int, default=8)
    parser.add_argument("--gradient_accumulation_steps", type=int, default=32)
    parser.add_argument("--training_mode", type=str, choices=["on_policy", "off_policy"], default="on_policy")
    parser.add_argument(
        "--importance_reweighting_method",
        type=str,
        choices=["none", "noclip", "grpo", "gspo"],
        default="none",
    )
    parser.add_argument("--cliprange", type=float, default=None)

    parser.add_argument("--learning_rate", type=float, default=1e-5)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--sampling_temperature", type=float, default=1.0)
    parser.add_argument("--sampling_top_p", type=float, default=1.0)
    parser.add_argument("--sampling_max_tokens", type=int, default=512)
    parser.add_argument("--seed", type=int, default=0)

    parser.add_argument("--policy_device", type=str, default="cuda:0")
    parser.add_argument("--vllm_gpu", type=int, default=1)
    parser.add_argument("--vllm_host", type=str, default="127.0.0.1")
    parser.add_argument("--vllm_port", type=int, default=8000)
    parser.add_argument("--vllm_batch_size", type=int, default=64)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.9)

    parser.add_argument("--wandb_project", type=str, default=None)
    parser.add_argument("--wandb_entity", type=str, default=None)
    args = parser.parse_args()

    # 1. 先检查 GRPO 的关键约束，参数不对就尽早报错。
    if args.training_mode == "on_policy" and args.rollout_batch_size != args.train_batch_size:
        raise ValueError("standard on-policy GRPO requires rollout_batch_size == train_batch_size")
    if args.rollout_batch_size % args.group_size != 0:
        raise ValueError("rollout_batch_size must be divisible by group_size")
    if args.train_batch_size % args.group_size != 0:
        raise ValueError("train_batch_size must be divisible by group_size")
    if args.rollout_batch_size % args.train_batch_size != 0:
        raise ValueError("rollout_batch_size must be divisible by train_batch_size")
    if args.train_batch_size % args.gradient_accumulation_steps != 0:
        raise ValueError("train_batch_size must be divisible by gradient_accumulation_steps")
    if args.training_mode == "on_policy" and args.importance_reweighting_method != "none":
        raise ValueError("on-policy GRPO must use importance_reweighting_method='none'")
    if args.training_mode == "off_policy" and args.importance_reweighting_method in {"grpo", "gspo"}:
        if args.cliprange is None:
            raise ValueError("cliprange is required for off-policy clipped importance reweighting")

    # 2. 固定随机种子，保证同一配置下的数据抽样尽量可复现。
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # 3. 读取 GSM8K 数据，只保留题目和最终答案。
    train_examples = []
    with open(args.train_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            train_examples.append(
                {
                    "question": row["question"],
                    "answer": row["answer"].split("####")[-1].strip(),
                }
            )
    val_examples = []
    with open(args.val_path, "r", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            val_examples.append(
                {
                    "question": row["question"],
                    "answer": row["answer"].split("####")[-1].strip(),
                }
            )

    train_examples = train_examples[: args.n_train_examples]
    val_examples = val_examples[: args.n_val_examples]
    if len(train_examples) < args.rollout_batch_size // args.group_size:
        raise ValueError("not enough training examples for one rollout batch")
    if len(val_examples) == 0:
        raise ValueError("validation set is empty")

    # 4. 读取 r1_zero prompt 模板，并准备输出目录。
    prompt_template = Path(args.prompt_path).read_text(encoding="utf-8")
    run_name = args.run_name or f"{args.training_mode}_seed{args.seed}_lr{args.learning_rate:g}_{args.importance_reweighting_method}"
    run_dir = Path(args.output_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"
    rollouts_path = run_dir / "rollouts.jsonl"

    # 5. 初始化 tokenizer、策略模型和优化器。
    tokenizer = cast(PreTrainedTokenizerBase, AutoTokenizer.from_pretrained(args.model_id))
    if tokenizer.pad_token_id is None:
        if tokenizer.eos_token_id is None:
            raise ValueError("tokenizer must define eos_token_id when pad_token_id is missing")
        tokenizer.pad_token_id = tokenizer.eos_token_id
    policy = AutoModelForCausalLM.from_pretrained(
        args.model_id,
        torch_dtype=torch.bfloat16,
    ).to(args.policy_device)
    policy.train()
    optimizer = torch.optim.AdamW(
        policy.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.95),
        weight_decay=0.0,
    )

    # 6. 如果传入 wandb 项目，就把指标同步到 wandb；否则只写本地 jsonl。
    wandb_run = None
    if args.wandb_project is not None:
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project,
            entity=args.wandb_entity,
            name=run_name,
            config=vars(args),
        )

    # 7. 启动 vLLM，用它负责 rollout 和验证集生成。
    server = VLLMServer(
        model_id=args.model_id,
        host=args.vllm_host,
        port=args.vllm_port,
        gpu=args.vllm_gpu,
        seed=args.seed,
        gpu_memory_utilization=args.gpu_memory_utilization,
    )
    server.start()

    try:
        # 8. 建立训练模型到 vLLM 的权重同步通道。
        server.init_weight_sync(args.policy_device)

        # 9. 开始标准 on-policy GRPO：每轮先同步当前权重，再采样，再训练。
        for step in range(1, args.num_rollout_steps + 1):
            server.sync_policy_weights(policy)

            # 10. 抽取一批题目，每道题重复 group_size 次用于 group-relative reward。
            prompt_count = args.rollout_batch_size // args.group_size
            batch_examples = random.sample(train_examples, prompt_count)
            repeated_prompts = []
            repeated_answers = []
            for example in batch_examples:
                prompt = prompt_template.format(question=example["question"])
                for _ in range(args.group_size):
                    repeated_prompts.append(prompt)
                    repeated_answers.append(example["answer"])

            # 11. 用当前策略生成训练 rollout，r1_zero prompt 在 </answer> 处停止。
            sampling_params = {
                "temperature": args.sampling_temperature,
                "top_p": args.sampling_top_p,
                "max_tokens": args.sampling_max_tokens,
                "stop": ["</answer>"],
                "include_stop_str_in_output": True,
                "n": 1,
                "seed": args.seed + step,
            }
            completions = server.generate_completions(
                prompts=repeated_prompts,
                sampling_params=sampling_params,
                batch_size=args.vllm_batch_size,
            )
            rollout_responses = [completion.text for completion in completions]

            # 12. on-policy 部分：rollout_batch_size 等于 train_batch_size，只对当前 rollout 做一次更新。
            train_losses = []
            train_metadata_list = []
            if args.training_mode == "on_policy":
                policy.train()
                loss, train_metadata = grpo_train_step(
                    model=policy,
                    tokenizer=tokenizer,
                    optimizer=optimizer,
                    gradient_accumulation_steps=args.gradient_accumulation_steps,
                    max_grad_norm=args.max_grad_norm,
                    reward_fn=r1_zero_reward_fn,
                    repeated_prompts=repeated_prompts,
                    rollout_responses=rollout_responses,
                    repeated_ground_truths=repeated_answers,
                    group_size=args.group_size,
                    baseline="mean",
                    advantage_normalizer="std",
                    importance_reweighting_method="none",
                    old_log_probs=None,
                    cliprange=None,
                    loss_normalization="sequence",
                    normalization_constant=None,
                )
                train_losses.append(loss.detach())
                train_metadata_list.append(train_metadata)

            # 13. off-policy 部分：同一批 rollout 固定不变，切成多个 train batch 连续更新策略。
            else:
                old_log_probs_by_chunk: list[torch.Tensor | None] = []

                # off-policy 关键步骤：如果使用重要性重加权，必须先用“生成 rollout 的旧策略”计算 old_log_probs。
                if args.importance_reweighting_method != "none":
                    policy.eval()
                    with torch.no_grad():
                        for start in range(0, args.rollout_batch_size, args.train_batch_size):
                            end = start + args.train_batch_size
                            tokenized_chunk = tokenize_prompt_and_output(
                                repeated_prompts[start:end],
                                rollout_responses[start:end],
                                tokenizer,
                            )
                            old_input_ids = tokenized_chunk["input_ids"].to(args.policy_device)
                            old_labels = tokenized_chunk["labels"].to(args.policy_device)
                            old_log_probs = get_response_log_probs(policy, old_input_ids, old_labels)["log_probs"]
                            old_log_probs_by_chunk.append(old_log_probs.detach().cpu())
                else:
                    old_log_probs_by_chunk = [None] * (args.rollout_batch_size // args.train_batch_size)

                # off-policy 训练步骤：每个小 train batch 都来自同一个旧 rollout batch。
                for chunk_idx, start in enumerate(range(0, args.rollout_batch_size, args.train_batch_size)):
                    end = start + args.train_batch_size
                    policy.train()
                    loss, train_metadata = grpo_train_step(
                        model=policy,
                        tokenizer=tokenizer,
                        optimizer=optimizer,
                        gradient_accumulation_steps=args.gradient_accumulation_steps,
                        max_grad_norm=args.max_grad_norm,
                        reward_fn=r1_zero_reward_fn,
                        repeated_prompts=repeated_prompts[start:end],
                        rollout_responses=rollout_responses[start:end],
                        repeated_ground_truths=repeated_answers[start:end],
                        group_size=args.group_size,
                        baseline="mean",
                        advantage_normalizer="std",
                        importance_reweighting_method=args.importance_reweighting_method,
                        old_log_probs=old_log_probs_by_chunk[chunk_idx],
                        cliprange=args.cliprange,
                        loss_normalization="sequence",
                        normalization_constant=None,
                    )
                    train_losses.append(loss.detach())
                    train_metadata_list.append(train_metadata)

            # 14. 整理训练指标，所有 tensor 都转成普通数字，方便 jsonl 和 wandb 记录。
            response_token_lengths = [len(completion.token_ids) for completion in completions]
            metrics = {
                "step": step,
                "training_mode": args.training_mode,
                "importance_reweighting_method": args.importance_reweighting_method,
                "policy_updates_per_rollout": len(train_losses),
                "loss": sum(float(loss.cpu()) for loss in train_losses) / len(train_losses),
                "train_reward": sum(float(item["mean_reward"]) for item in train_metadata_list)
                / len(train_metadata_list),
                "train_format_reward": sum(float(item["mean_format_reward"]) for item in train_metadata_list)
                / len(train_metadata_list),
                "train_answer_reward": sum(float(item["mean_answer_reward"]) for item in train_metadata_list)
                / len(train_metadata_list),
                "train_avg_response_tokens": sum(response_token_lengths) / len(response_token_lengths),
            }
            metric_keys = set().union(*(item.keys() for item in train_metadata_list))
            for key in metric_keys:
                if key not in {"mean_reward", "mean_format_reward", "mean_answer_reward"}:
                    values = []
                    for item in train_metadata_list:
                        if key in item:
                            value = item[key]
                            values.append(float(value.detach().cpu()) if torch.is_tensor(value) else float(value))
                    metrics[key] = sum(values) / len(values)

            # 15. 定期同步新权重到 vLLM，并在验证集上看 reward 是否上升。
            if step == 1 or step % args.eval_every == 0:
                server.sync_policy_weights(policy)
                val_prompts = [
                    prompt_template.format(question=example["question"])
                    for example in val_examples
                ]
                val_completions = server.generate_completions(
                    prompts=val_prompts,
                    sampling_params={
                        "temperature": args.sampling_temperature,
                        "top_p": args.sampling_top_p,
                        "max_tokens": args.sampling_max_tokens,
                        "stop": ["</answer>"],
                        "include_stop_str_in_output": True,
                        "n": 1,
                        "seed": args.seed + 100000 + step,
                    },
                    batch_size=args.vllm_batch_size,
                )
                val_responses = [completion.text for completion in val_completions]
                val_scores = [
                    r1_zero_reward_fn(response, example["answer"])
                    for response, example in zip(val_responses, val_examples, strict=True)
                ]
                metrics.update(
                    {
                        "val_reward": sum(score["reward"] for score in val_scores) / len(val_scores),
                        "val_format_reward": sum(score["format_reward"] for score in val_scores) / len(val_scores),
                        "val_answer_reward": sum(score["answer_reward"] for score in val_scores) / len(val_scores),
                        "val_avg_response_tokens": sum(len(completion.token_ids) for completion in val_completions)
                        / len(val_completions),
                    }
                )

            # 16. 定期保存少量训练 rollout，后面可以人工检查回答是否变得更合理。
            if step == 1 or step % args.log_rollouts_every == 0:
                with open(rollouts_path, "a", encoding="utf-8") as f:
                    for idx in range(min(8, len(rollout_responses))):
                        f.write(
                            json.dumps(
                                {
                                    "step": step,
                                    "prompt": repeated_prompts[idx],
                                    "response": rollout_responses[idx],
                                    "answer": repeated_answers[idx],
                                    "reward": r1_zero_reward_fn(rollout_responses[idx], repeated_answers[idx]),
                                },
                                ensure_ascii=False,
                            )
                            + "\n"
                        )

            # 17. 写本地指标、打印指标，并按需同步到 wandb。
            with open(metrics_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(metrics, ensure_ascii=False) + "\n")
            print(json.dumps(metrics, ensure_ascii=False), flush=True)
            if wandb_run is not None:
                wandb_run.log(metrics, step=step)

    finally:
        # 18. 无论训练是否中断，都关闭 vLLM 进程和 wandb run。
        server.stop()
        if wandb_run is not None:
            wandb_run.finish()


if __name__ == "__main__":
    main()
