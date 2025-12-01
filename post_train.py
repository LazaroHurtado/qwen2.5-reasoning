import os
import torch._dynamo
torch._dynamo.config.suppress_errors = True  # Fallback to eager mode on errors
# Or disable completely:
torch._dynamo.disable()

import torch
from unsloth import FastLanguageModel
from trl import GRPOTrainer
from datasets import load_dataset
from src.config import ANSWER_TEMPLATE, CONFIG, REASONING_START_TOKEN, REASONING_END_TOKEN, SYSTEM_PROMPT
from src.utils import extract_answer

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.mps.is_available():
    DEVICE = "mps"

# Median length: 261.0, Mean length: 291.4953918457031, Mode length: 235.0
# Min length: 54.0, Max length: 1232.0
REASONING_SCORE_MAPPING = {
    "low-reasoning": {
        "min_length": 0,
        "max_length": 235,
        "score": 0.5
    },
    "sufficient-reasoning": {
        "min_length": 236,
        "max_length": 515, # ~1.75 of mean
        "score": 1.0
    },
    "high-reasoning": {
        "min_length": 516,
        "max_length": 2400,
        "score": 1.5
    },
    "excessive-reasoning": {
        "min_length": 2401,
        "max_length": float('inf'),
        "score": 0.0
    },
}

class RewardFunction():
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def log_completions(self, completion_ids, **kwargs):
        completions = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=False)
        
        scores = []
        with open("completions_log.txt", "a") as f:
            for i, completion in enumerate(completions):
                f.write(f"Completion {i}:\n{completion}\n\n")
                scores.append(0.0)

        return scores

    def reasoning_tags_reward(self, completion_ids, **kwargs):
        completions = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=False)
        
        scores = []
        for completion in completions:
            has_start_token = REASONING_START_TOKEN in completion
            has_end_token = REASONING_END_TOKEN in completion

            if has_start_token and has_end_token:
                scores.append(2.0)
            elif has_start_token and not has_end_token:
                scores.append(-2.0)
            else:
                scores.append(-1.0)

        return scores

    def reasoning_length_reward(self, completion_ids, **kwargs):
        completions = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=False)
        
        scores = []
        for completion in completions:
            start_idx = completion.find(REASONING_START_TOKEN)
            end_idx = completion.find(REASONING_END_TOKEN)

            valid_reasoning_trace = start_idx != -1 and end_idx != -1 and end_idx > start_idx
            if not valid_reasoning_trace:
                scores.append(0.0)
                continue

            reasoning_trace = completion[start_idx + len(REASONING_START_TOKEN):end_idx].strip()
            length = len(reasoning_trace)

            reasoning_trace_score = 0.0
            for category, params in REASONING_SCORE_MAPPING.items():
                if params["min_length"] <= length <= params["max_length"]:
                    reasoning_trace_score = params["score"]
                    break
            scores.append(reasoning_trace_score)

        return scores

    def correctness_reward(self, completions, answer, **kwargs):
        scores = []
        for completion, answer in zip(completions, answer):
            expected_text = answer

            parsed_answer = extract_answer(completion)
            parsed_expected = extract_answer(expected_text, error_on_fail=True)

            score = 0.0
            if parsed_answer is None:
                score = -2.0
            elif parsed_answer == parsed_expected:
                score = 5.0
            else:
                try:
                    ratio = parsed_answer / parsed_expected
                    if   ratio >= 0.9 and ratio <= 1.1: score = 2.0
                    elif ratio >= 0.8 and ratio <= 1.2: score = 1.5
                    else: score = -2.5
                except:
                    score = -4.5
            scores.append(score)

        return scores

    def reasoning_and_output_consistency_reward(self, completion_ids, answer, **kwargs):
        completions = self.tokenizer.batch_decode(completion_ids, skip_special_tokens=False)
        
        scores = []
        for completion, answer in zip(completions, answer):
            start_idx = completion.find(REASONING_START_TOKEN)
            end_idx = completion.find(REASONING_END_TOKEN)

            valid_reasoning_trace = start_idx != -1 and end_idx != -1 and end_idx > start_idx
            if not valid_reasoning_trace:
                scores.append(-1.0)
                continue

            reasoning_trace = completion[start_idx + len(REASONING_START_TOKEN):end_idx].strip()
            final_answer_part = completion[end_idx + len(REASONING_END_TOKEN):].strip()

            parsed_reasoning_answer = extract_answer(reasoning_trace)
            parsed_final_answer = extract_answer(final_answer_part)

            if (parsed_reasoning_answer is None) or (parsed_final_answer is None):
                scores.append(-1.5)
            elif (parsed_reasoning_answer == parsed_final_answer):
                scores.append(0.25)
            else:
                scores.append(-1.5)

        return scores

def train(dataset_loader):
    max_seq_length = CONFIG.model.max_seq_length

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "Qwen/Qwen2.5-0.5B-Instruct",
        max_seq_length = max_seq_length,
        load_in_4bit = False,
        gpu_memory_utilization = 0.9,
        full_finetuning = False,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        **CONFIG.peft_config.__dict__,
    )
    FastLanguageModel.for_training(model)

    train_dataset = dataset_loader("train", tokenizer)
    # eval_dataset = dataset_loader("test", tokenizer).select(range(100))

    reward_function = RewardFunction(tokenizer)
    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=train_dataset,
        # eval_dataset=eval_dataset,
        args=CONFIG.grpo_config,
        reward_funcs=[
            # reward_function.log_completions,
            reward_function.reasoning_tags_reward,
            # reward_function.reasoning_length_reward,
            reward_function.correctness_reward,
            # reward_function.reasoning_and_output_consistency_reward,
        ]
    )
    trainer.current_gradient_accumulation_steps = trainer.args.gradient_accumulation_steps
    trainer.train()

    final_checkpoint = os.path.join(CONFIG.sft_config.output_dir, "checkpoint-final")
    trainer.save_model(final_checkpoint)

    return final_checkpoint

def preprocess_dataset(sample, tokenizer):
    question = f"{SYSTEM_PROMPT}\n\nProblem:\n{sample['question']}"
    messages = [
        # {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": question},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=False
    )

    answer = sample["answer"]
    hashes_idx = answer.find("#### ")
    
    if hashes_idx == -1:
        return None
    
    logic = answer[:hashes_idx].strip()
    if logic[-2:] == "\n":
        logic = logic[:-2]

    final_answer = answer[hashes_idx + 5 :].strip()
    formatted_answer = ANSWER_TEMPLATE.format(logic=logic, final_answer=final_answer)

    return {"prompt": prompt, "answer": formatted_answer}

def load_gsm8k(split: str, tokenizer = None):
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    dataset = dataset.map(lambda sample: preprocess_dataset(sample, tokenizer),
                          remove_columns=dataset.column_names,
                          load_from_cache_file=False)
    
    return dataset

if __name__ == "__main__":
    train(load_gsm8k)

