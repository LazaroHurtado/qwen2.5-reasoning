import torch
import logging

from tqdm import tqdm
from src.config import SYSTEM_PROMPT
from src.utils import extract_answer
    
fh = logging.FileHandler("evaluator.log", mode='w')
fh.setLevel(logging.INFO)

class Evaluator:
    LOGGER = logging.getLogger("Evaluator")
    LOGGER.setLevel(logging.INFO)
    LOGGER.addHandler(fh)
    LOGGER.propagate = False

    def __init__(self, model, tokenizer, dataset, device: str = "cuda"):
        self.model = model
        self.tokenizer = tokenizer
        self.dataset = dataset
        self.device = device

    @torch.inference_mode()
    def evaluate(self, batch_size: int = 4) -> float:
        correct = 0
        total = len(self.dataset)
        self.model.eval()

        pbar = tqdm(total=total, desc="Evaluating")
        for i in range(0, total, batch_size):
            batch_indices = range(i, min(i + batch_size, total))
            
            input_texts, expected_outputs = self.dataset.sample(indices = batch_indices)

            prompts = [
                self.tokenizer.apply_chat_template(
                    [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": input_text}
                    ],
                    add_generation_prompt=True,
                    tokenize=False
                ) for input_text in input_texts
            ]
            
            self.tokenizer.padding_side = "left"
            self.tokenizer.pad_token = self.tokenizer.eos_token
            inputs = self.tokenizer(
                prompts,
                padding=True,
                truncation=True,
                return_tensors="pt",
                add_special_tokens=False
            ).to(self.device)
            
            gen_kwargs = {
                "max_new_tokens": 2048,
                "do_sample": False,
                "pad_token_id": self.tokenizer.pad_token_id,
                "eos_token_id": self.tokenizer.eos_token_id,
            }
            output_ids = self.model.generate(**inputs, **gen_kwargs)

            generated_answers = []
            for idx, (input_ids, output_seq) in enumerate(zip(inputs['input_ids'], output_ids)):
                # num_padding = (output_seq == self.tokenizer.pad_token_id).sum().item()
                # input_len = (input_ids != self.tokenizer.pad_token_id).sum().item()
                generated_ids = output_seq
                generated_text = self.tokenizer.decode(generated_ids, skip_special_tokens=True)
                generated_answers.append(generated_text)

            for j, (input_text, expected, generated) in enumerate(zip(input_texts, expected_outputs, generated_answers)):
                parsed_answer = extract_answer(generated)
                parsed_expected = extract_answer(expected, error_on_fail=True)

                is_correct = False
                if (parsed_answer is not None) and (parsed_answer == parsed_expected):
                    is_correct = True

                self._log_sample(i + j, input_text, generated, expected, is_correct)
                correct += int(is_correct)

            pbar.update(len(batch_indices))
            pbar.set_postfix(accuracy=correct / (i + len(batch_indices)))

        accuracy = correct / total if total > 0 else 0
        return accuracy
    
    def _log_sample(self, idx: int, question: str, generated_answer: str, expected_answer: str, is_correct: bool):
        result = "CORRECT" if is_correct else "INCORRECT"
        
        self.LOGGER.info(\
            f"Question {idx}:\n\t{self._format_string(question)}\n" \
            f"Generated Answer:\n\t{self._format_string(generated_answer)}\n" \
            f"Expected Answer:\n\t{self._format_string(expected_answer)}\n" \
            f"Result: {result}\n\n")
    
    def _format_string(self, text: str) -> str:
        text = text.replace("\n", "\n\t").strip()

        start, end = 0, len(text) - 1
        while text[start] in [' ', '\n', '\t'] and start < end:
            start += 1
        while text[end] in [' ', '\n', '\t'] and end > start:
            end -= 1
        text = text[start:end+1].replace("\n", "\n\t")
        text = text.replace("\t\t", "\t").strip()

        return text