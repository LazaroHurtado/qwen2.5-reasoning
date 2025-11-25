import re

def extract_answer(answer: str, error_on_fail: bool = False) -> float:
    match = re.search(r'\\boxed\{([-0-9.,]+)\}', answer)
    
    try:
        if match:
            return float(match.group(1).replace(',', ''))
    except ValueError:
        if error_on_fail:
            raise ValueError("Answer in boxed format is not a valid number.")
    
    pattern = "-?\d*\.?\d+"
    pred = re.findall(pattern, answer.replace(",", ""))
    if len(pred) >= 1:
        pred = pred[-1]
        return float(pred)
    
    
    if error_on_fail:
        raise ValueError("Answer not found in boxed format.")
    return None