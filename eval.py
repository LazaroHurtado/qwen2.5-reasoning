import torch

from unsloth import FastLanguageModel
from src.datasets import load_gsm8k, load_omr_mini
from src.evaluator import Evaluator
from src.config import CONFIG, REASONING_START_TOKEN, REASONING_END_TOKEN

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
if torch.mps.is_available():
    DEVICE = "mps"

def evaluate(model_name: str, dataset, config) -> float:
    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = model_name,
        max_seq_length = config.model.max_seq_length,
        load_in_4bit = False,
        fast_inference=True,
        gpu_memory_utilization = 0.9,
    )
    FastLanguageModel.for_inference(model)
    
    tokenizer.add_special_tokens({
        "additional_special_tokens": [
            REASONING_START_TOKEN,
            REASONING_END_TOKEN,
        ]
    })

    evaluator = Evaluator(model, tokenizer, dataset)
    return evaluator.evaluate(batch_size=16)

if __name__ == "__main__":
    model_name = CONFIG.model.load_from
    if model_name is None:
        raise ValueError("No model specified for evaluation.")

    test_dataset = load_gsm8k("test")
    if CONFIG.dataset.test_samples is not None:
        test_dataset.dataset = test_dataset.dataset.select(range(CONFIG.dataset.test_samples))
    accuracy = evaluate(
        model_name,
        test_dataset,
        CONFIG
    )
    print(f"Final Accuracy: {accuracy * 100:.2f}%")