import torch
import os
import gc

from unsloth import FastLanguageModel, UnslothTrainer
from src.datasets import load_gsm8k, load_omr_mini
from src.config import CONFIG, REASONING_START_TOKEN, REASONING_END_TOKEN

DEVICE = "cuda:1" if torch.cuda.is_available() else "cpu"
if torch.mps.is_available():
    DEVICE = "mps"

def train(dataset_loader):
    max_seq_length = CONFIG.model.max_seq_length

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name = "Qwen/Qwen2.5-0.5B-Instruct",
        max_seq_length = max_seq_length,
        load_in_4bit = False,
        gpu_memory_utilization = 0.9,
        full_finetuning=True,
    )
    if CONFIG.model.use_peft:
        model = FastLanguageModel.get_peft_model(
            model,
            **CONFIG.peft_config.__dict__,
        )
    FastLanguageModel.for_training(model)

    dataset = dataset_loader("train", tokenizer)
    dataset = dataset.filter(lambda x: x["length"] <= max_seq_length)
    if CONFIG.dataset.train_samples is not None:
        n = min(CONFIG.dataset.train_samples, len(dataset))
        dataset = dataset.select(range(n))

    trainer = UnslothTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=dataset,
        args=CONFIG.sft_config,
    )
    trainer.train()

    final_checkpoint = os.path.join(CONFIG.sft_config.output_dir, "checkpoint-final")
    trainer.save_model(final_checkpoint)


if __name__ == "__main__":
    dataloader = [(load_gsm8k, "gsm8k"), (load_omr_mini, "omr_mini")]
    lora_ranks = [8, 16, 32]

    for load_dataset, dataset_name in dataloader:
        for rank in lora_ranks:
            CONFIG.peft_config.lora_r = rank
            CONFIG.peft_config.lora_alpha = rank * 2.0
            CONFIG.sft_config.output_dir = f"./outputs/{dataset_name}_lora_r{rank}/"
            train(load_dataset)

    # CONFIG.sft_config.output_dir = "./outputs/gsm8k/"
    # train(load_gsm8k)

