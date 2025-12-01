import re
from src.config import SYSTEM_PROMPT, ANSWER_TEMPLATE
from datasets import load_dataset, Dataset

def preprocess_dataset(example):
    question = example["question"]
    question = f"{SYSTEM_PROMPT}\n\nProblem:\n{question}"

    answer = example["answer"]
    hashes_idx = answer.find("#### ")
    
    if hashes_idx == -1:
        return None
    
    logic = answer[:hashes_idx].strip()
    if logic[-2:] == "\n":
        logic = logic[:-2]

    final_answer = answer[hashes_idx + 5 :].strip()
    formatted_answer = ANSWER_TEMPLATE.format(logic=logic, final_answer=final_answer)

    return {"question": question, "answer": formatted_answer}

def apply_chat_template(sample, tokenizer):
    messages = [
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

def load_gsm8k(split: str, tokenizer = None) -> Dataset:
    dataset = load_dataset("openai/gsm8k", "main", split=split)
    dataset = dataset.map(preprocess_dataset,
                          remove_columns=dataset.column_names,
                          load_from_cache_file=False) \
                    .filter(lambda x: x is not None)
    
    if tokenizer is not None:
        dataset = dataset.map(
            lambda sample: apply_chat_template(sample, tokenizer),
            remove_columns=dataset.column_names,
            load_from_cache_file=False,
        )
    
    return GSM8K(dataset, tokenized = (tokenizer is not None))

class GSM8K:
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