import yaml
from dataclasses import dataclass
from trl import SFTConfig, GRPOConfig

REASONING_START_TOKEN = "<think>"
REASONING_END_TOKEN = "</think>"

SYSTEM_PROMPT = \
f"""You are given a problem, think through the solution step-by-step.
Place your logic/reasoning between {REASONING_START_TOKEN} and {REASONING_END_TOKEN}.
Then, summarize your reasoning and provide the final answer in a boxed format like \\boxed{{final_answer}}."""

ANSWER_TEMPLATE = \
    f"{REASONING_START_TOKEN}\n" \
    "{logic}\n" \
    f"{REASONING_END_TOKEN}\n" \
    "\\boxed{{{final_answer}}}"

@dataclass
class ModelConfig:
    max_seq_length: int = 2048
    load_from: str | None = None
    use_peft: bool = False

@dataclass
class DatasetConfig:
    train_samples: int | None = None
    test_samples: int | None = None

@dataclass
class PEFTConfig:
    r: int
    target_modules: list[str]
    lora_alpha: int
    use_gradient_checkpointing: str
    random_state: int = 42

@dataclass
class Config:
    sft_config: SFTConfig
    peft_config: PEFTConfig | None = None
    grpo_config: GRPOConfig | None = None
    model: ModelConfig = ModelConfig()
    dataset: DatasetConfig = DatasetConfig()

    def __post_init__(self):
        self.sft_config = SFTConfig(**self.sft_config)
        self.model = ModelConfig(**self.model)
        self.dataset = DatasetConfig(**self.dataset)
        
        if self.peft_config is not None:
            self.peft_config = PEFTConfig(**self.peft_config)

        if self.grpo_config is not None:
            self.grpo_config = GRPOConfig(**self.grpo_config)

with open("config.yml", "r") as f:
    config_dict = yaml.load(f, Loader=yaml.FullLoader)
CONFIG = Config(**config_dict)