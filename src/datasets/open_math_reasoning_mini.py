import re
from src.config import SYSTEM_PROMPT
from datasets import load_dataset, Dataset

def preprocess_dataset(example):
    question = example["problem"]
    answer = example["generated_solution"]

    return {"question": question, "answer": answer}

def apply_chat_template(sample, tokenizer):
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": sample["question"]},
        {"role": "assistant", "content": sample["answer"]},
    ]
    prompt = tokenizer.apply_chat_template(
        messages,
        add_generation_prompt=False,
        tokenize=False
    )
    length = len(tokenizer.encode(prompt))
    
    return {"text": prompt, "length": length}

def load_omr_mini(split: str, tokenizer = None) -> Dataset:
    dataset = load_dataset("unsloth/OpenMathReasoning-mini", split="cot")
    dataset = dataset.map(preprocess_dataset, remove_columns=dataset.column_names)
    
    dataset = dataset.train_test_split(test_size=0.2, seed=42)
    if split == "train":
        dataset = dataset["train"]
    elif split == "test":
        dataset = dataset["test"]
    else:
        raise ValueError(f"Unknown split: {split}")
    
    if tokenizer is not None:
        dataset = dataset.map(
            lambda sample: apply_chat_template(sample, tokenizer),
            remove_columns=dataset.column_names
        )
    
    return OMRMini(dataset, tokenized = (tokenizer is not None))

class OMRMini:
    def __init__(self, dataset, tokenized=False):
        self.dataset = dataset
        self.tokenized = tokenized
        
    def sample(self, indices: list[int]) -> tuple[list[str], list[str] | None]:
        batch_data = [self.dataset[k] for k in indices]
        if self.tokenized:
            return ([data['text'] for data in batch_data], None)
        
        x = [data['question'] for data in batch_data]
        y = [data['answer'] for data in batch_data]
        return (x, y)

    def __getattr__(self, name):
        return getattr(self.dataset, name)
    
    def __len__(self):
        return len(self.dataset)