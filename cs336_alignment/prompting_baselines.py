from cs336_alignment.drgrpo_grader import r1_zero_reward_fn, question_only_reward_fn
from cs336_alignment.vllm_utils import VLLMServer
import json
from pathlib import Path


def main():
    # 读取数据集的 question 和 answer
    dataset_path = Path("data/gsm8k/test.jsonl")
    dataset = []
    with dataset_path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            dataset.append(
                {
                    "question": row["question"],
                    "answer": row["answer"].split("####")[-1].strip(),
                }
            )

    # 构造提示词
    # 只有问题提示
    question_only_prompt_path = Path("cs336_alignment/prompts/question_only.prompt")
    question_only_template = question_only_prompt_path.read_text(encoding="utf-8")
    question_only_prompts = [question_only_template.format(question=example["question"]) for example in dataset]

    # 零样本提示
    zero_shot_prompt_path = Path("cs336_alignment/prompts/r1_zero.prompt")
    zero_shot_template = zero_shot_prompt_path.read_text(encoding="utf-8")
    zero_shot_prompts = [zero_shot_template.format(question=example["question"]) for example in dataset]

    # 少样本提示
    three_shot_prompt_path = Path("cs336_alignment/prompts/r1_zero_three_shot_gsm8k.prompt")
    three_shot_template = three_shot_prompt_path.read_text(encoding="utf-8")
    three_shot_prompts = [three_shot_template.format(question=example["question"]) for example in dataset]

    # 调用模型
    server = VLLMServer(
        model_id="OLMo-2-0425-1B",
        gpu=0
    )
    server.start()
    question_only_answers = []
    zero_shot_answers = []
    three_shot_answers = []
    try:
        question_only_results = server.generate_completions(
            prompts=question_only_prompts,
            sampling_params={
                "temperature": 0.0,
                "max_tokens": 512,
                "n": 1,
                "seed": 0,
            },
            batch_size=64
        )
        question_only_answers = [result.text for result in question_only_results]

        zero_shot_results = server.generate_completions(
            prompts=zero_shot_prompts,
            sampling_params={
                "temperature": 0.0,
                "max_tokens": 512,
                "n": 1,
                "seed": 0,
                "stop": "</answer>",
                "include_stop_str_in_output": True,
            },
            batch_size=64
        )
        zero_shot_answers = [result.text for result in zero_shot_results]

        three_shot_results = server.generate_completions(
            prompts=three_shot_prompts,
            sampling_params={
                "temperature": 0.0,
                "max_tokens": 512,
                "n": 1,
                "seed": 0,
                "stop": "</answer>",
                "include_stop_str_in_output": True,
            },
            batch_size=64
        )
        three_shot_answers = [result.text for result in three_shot_results]
    finally:
        server.stop()

    # 提取模型回答答案与answer比对
    if len(question_only_answers) != len(dataset):
        raise ValueError("只有问题提示生成数量与题目数量不一致")
    if len(zero_shot_answers) != len(dataset):
        raise ValueError("零样本提示生成数量与题目数量不一致")
    if len(three_shot_answers) != len(dataset):
        raise ValueError("少样本提示生成数量与题目数量不一致")

    question_only_scores = [
        question_only_reward_fn(response, example["answer"])
        for response, example in zip(question_only_answers, dataset, strict=True)
    ]
    zero_shot_scores = [
        r1_zero_reward_fn(response, example["answer"])
        for response, example in zip(zero_shot_answers, dataset, strict=True)
    ]
    three_shot_scores = [
        r1_zero_reward_fn(response, example["answer"])
        for response, example in zip(three_shot_answers, dataset, strict=True)
    ]

    # 输出准确率
    print("只有问题提示准确率：")
    format_accuracy = sum(score["format_reward"] for score in question_only_scores) / len(question_only_scores)
    answer_accuracy = sum(score["answer_reward"] for score in question_only_scores) / len(question_only_scores)
    print(f"格式准确率: {format_accuracy}, 答案准确率: {answer_accuracy}")

    print("零样本提示准确率：")
    format_accuracy = sum(score["format_reward"] for score in zero_shot_scores) / len(zero_shot_scores)
    answer_accuracy = sum(score["answer_reward"] for score in zero_shot_scores) / len(zero_shot_scores)
    print(f"格式准确率: {format_accuracy}, 答案准确率: {answer_accuracy}")

    print("少样本提示准确率：")
    format_accuracy = sum(score["format_reward"] for score in three_shot_scores) / len(three_shot_scores)
    answer_accuracy = sum(score["answer_reward"] for score in three_shot_scores) / len(three_shot_scores)
    print(f"格式准确率: {format_accuracy}, 答案准确率: {answer_accuracy}")

if __name__ == "__main__":
    main()