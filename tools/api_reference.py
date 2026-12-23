"""Record the public names and configuration options of the original TRL for test/api_test.rb.

Usage: python3 tools/api_reference.py test/fixtures

Needs the same packages as trl_reference.py.
"""
import dataclasses
import json
import os
import sys
from pathlib import Path

os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"

import trl
from trl import rewards
from trl.experimental.cpo import CPOConfig
from trl.experimental.gkd import GKDConfig
from trl.experimental.online_dpo import OnlineDPOConfig
from trl.experimental.orpo import ORPOConfig
from transformers import PreTrainedTokenizerFast, TrainingArguments
from tokenizers import Tokenizer, models

CONFIGS = [trl.SFTConfig, trl.DPOConfig, trl.KTOConfig, trl.RewardConfig, trl.GRPOConfig, trl.RLOOConfig,
           trl.DistillationConfig, GKDConfig, ORPOConfig, CPOConfig, OnlineDPOConfig]
CHATML = ("{% for message in messages %}{{ '<|im_start|>' + message.role + '\\n' + message.content }}"
          "{% if not (loop.last and continue_final_message is defined and continue_final_message) %}{{ '<|im_end|>\\n' }}"
          "{% endif %}{% endfor %}{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}")


def defaults(config):
    result = {}
    for field in dataclasses.fields(config):
        default = field.default
        if default is dataclasses.MISSING:
            default = field.default_factory() if field.default_factory is not dataclasses.MISSING else None
        result[field.name] = default if isinstance(default, (int, float, str, list, dict, type(None))) else str(default)
    return result


def options(config):
    """Options that TRL adds to TrainingArguments or whose default it changes."""
    inherited = defaults(TrainingArguments)
    return {name: value for name, value in defaults(config).items() if name not in inherited or inherited[name] != value}


def chat_examples():
    tokenizer = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"a": 0}, unk_token="a")))
    tokenizer.chat_template = CHATML
    user, first, second = ([{"role": role, "content": text}] for role, text in
                           (("user", "q"), ("assistant", "yes"), ("assistant", "yellow")))
    examples = [{"messages": user + first}, {"prompt": user}, {"prompt": user + first}, {"prompt": user, "completion": first},
                {"prompt": user, "chosen": first, "rejected": second}, {"chosen": user + first, "rejected": user + second},
                {"prompt": user, "completion": second, "label": False}]
    return [{"example": example, "result": trl.apply_chat_template(example, tokenizer)} for example in examples]


def main():
    result = {
        "names": sorted(trl.__all__),
        "rewards": sorted(name for name in dir(rewards) if name.endswith("reward") or name.startswith("get_")),
        "experimental": sorted(entry.name.removesuffix(".py") for entry in Path(trl.__file__).with_name("experimental").iterdir()
                               if not entry.name.startswith("_")),
        "options": {config.__name__: options(config) for config in CONFIGS}, "chat": chat_examples(),
    }
    (Path(sys.argv[1]) / "trl_api.json").write_text(json.dumps(result, indent=1) + "\n")


if __name__ == "__main__":
    main()
