"""Record results of the distillation and experimental trainers of the original TRL for test/experimental_parity_test.rb.

Usage: python3 tools/experimental_reference.py test/fixtures

Needs the same packages as trl_reference.py, whose models, tokenizer and data it shares.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

os.environ["TRL_EXPERIMENTAL_SILENCE"] = "1"

import torch
import trl
from datasets import Dataset
from transformers import LlamaForCausalLM
from trl.experimental.cpo import CPOConfig, CPOTrainer
from trl.experimental.gkd import GKDConfig, GKDTrainer
from trl.experimental.online_dpo import OnlineDPOConfig, OnlineDPOTrainer
from trl.experimental.orpo import ORPOConfig, ORPOTrainer
from trl.trainer.callbacks import BEMACallback

from trl_reference import PAIRS, arguments, build_tokenizer, config, grpo_completions, length_reward, remainder_reward, run, seeded

WATCHED = "model.layers.0.self_attn.q_proj.weight"
EOS = 1


def record(cases, build):
    results = {}
    for name, extra in cases.items():
        extra = {"warmup_steps": 0, **extra}
        results[name] = {"options": extra, **run(build(extra), WATCHED)}
    return results


def left_padded(tokenizer, prompts):
    tokenizer.padding_side = "left"
    encoded = tokenizer(prompts, return_tensors="pt", padding=True)
    return encoded["input_ids"], encoded["attention_mask"]


def record_distillation(directory, tokenizer, policy, reference, batches):
    split = {"per_device_train_batch_size": 3, "gradient_accumulation_steps": 2}
    cases = {"reverse": {}, "forward": {"beta": 0.0}, "mixed": {"beta": 0.3}, "temperature": {"beta": 0.5, "temperature": 1.7},
             "accumulated": split, "accumulated_mixed": {"beta": 0.6, "temperature": 0.8, **split}}
    rows = [{"prompt": row["prompt"]} for row in PAIRS] * 2

    def build(extra):
        args = trl.DistillationConfig(**{**arguments(directory), "per_device_train_batch_size": 6, "max_completion_length": 7,
                                         "shuffle_dataset": False, "pad_to_multiple_of": None, **extra})
        trainer = trl.DistillationTrainer(policy(), teacher_model=reference(), args=args,
                                          train_dataset=Dataset.from_list(rows), processing_class=tokenizer)
        generated = iter(batches)
        trainer._generate_single_turn = lambda *_, **__: next(generated)
        return trainer

    return {"rows": rows, "cases": record(cases, build)}


def record_gkd(directory, tokenizer, policy, reference):
    def collate(rows):
        """The batch of the ChatML collator for plain texts."""
        encoded = [(tokenizer(row["prompt"])["input_ids"], tokenizer(row["chosen"])["input_ids"] + [EOS]) for row in rows]
        width = max(len(prompt + answer) for prompt, answer in encoded)
        pad = lambda ids, value: ids + [value] * (width - len(ids))
        prompts, mask = left_padded(tokenizer, [row["prompt"] for row in rows])
        return {"input_ids": torch.tensor([pad(p + a, 0) for p, a in encoded]),
                "attention_mask": torch.tensor([pad([1] * len(p + a), 0) for p, a in encoded]),
                "labels": torch.tensor([pad([-100] * len(p) + a, -100) for p, a in encoded]),
                "prompts": prompts, "prompt_attention_mask": mask}

    cases = {"mixed": {}, "forward": {"beta": 0.0}, "reverse": {"beta": 1.0},
             "accumulated": {"beta": 0.2, "per_device_train_batch_size": 2, "gradient_accumulation_steps": 2}}

    def build(extra):
        args = GKDConfig(**{**arguments(directory), "lmbda": 0.0, **extra})
        trainer = GKDTrainer(policy(), teacher_model=reference(), args=args, data_collator=collate,
                             train_dataset=Dataset.from_list(PAIRS), processing_class=tokenizer)
        trainer._get_train_sampler = lambda *_: torch.utils.data.SequentialSampler(trainer.train_dataset)
        return trainer

    return record(cases, build)


def record_pairs(directory, tokenizer, policy, trainer_class, config_class, cases):
    def build(extra):
        return trainer_class(policy(), args=config_class(**{**arguments(directory), **extra}),
                             train_dataset=Dataset.from_list(PAIRS), processing_class=tokenizer)

    return record(cases, build)


def record_online_dpo(directory, tokenizer, policy, reference):
    """Every completion has 5 tokens, because the original also logs the padding. First the first completion of
    every prompt, then the second ones."""
    generator = torch.Generator().manual_seed(0)
    completions = torch.randint(3, len(tokenizer), (3, 6, 5), generator=generator)
    completions[:, ::2, -1] = EOS
    rows = [{"prompt": row["prompt"]} for row in PAIRS]
    cases = {"sigmoid": {}, "ipo": {"loss_type": "ipo", "beta": 0.6}, "penalty": {"missing_eos_penalty": 1.25, "beta": 0.5},
             "weights": {"reward_weights": [0.3, 1.5]}}

    def build(extra):
        args = OnlineDPOConfig(**{**arguments(directory), "per_device_train_batch_size": 3, "max_new_tokens": 5,
                                  "max_length": 64, **extra})
        trainer = OnlineDPOTrainer(policy(), ref_model=reference(), args=args, reward_funcs=[length_reward, digits_reward],
                                   train_dataset=Dataset.from_list(rows), processing_class=tokenizer)
        trainer._get_train_sampler = lambda *_: torch.utils.data.SequentialSampler(trainer.train_dataset)
        generated = iter(completions)

        def generate(_model, prompts, _images=None):
            ids, mask = left_padded(tokenizer, prompts)
            answers = next(generated)
            return ids.repeat(2, 1), mask.repeat(2, 1), answers, torch.ones_like(answers), None

        trainer._generate = generate
        return trainer

    return {"rows": rows, "completions": completions.tolist(), "cases": record(cases, build)}


def digits_reward(completion_ids, **kwargs):
    return [sum(ids) % 7 / 3 for ids in completion_ids]


def record_bema(directory, tokenizer, policy):
    cases = {"plain": {"update_freq": 1}, "every_second": {"update_freq": 2, "lag": 3, "multiplier": 0.5},
             "delayed": {"update_freq": 1, "update_after": 2, "ema_power": 0.7, "bias_power": 0.4, "min_ema_multiplier": 0.3}}
    results = {}
    for name, options in cases.items():
        callback = BEMACallback(**options)
        trainer = trl.SFTTrainer(policy(), args=trl.SFTConfig(**{**arguments(directory), "max_steps": 5}),
                                 train_dataset=Dataset.from_list([{"text": row["prompt"] + row["chosen"]} for row in PAIRS]),
                                 processing_class=tokenizer, callbacks=[callback])
        trainer.train()
        results[name] = {"options": options, "weight": dict(callback.running_model.named_parameters())[WATCHED].tolist()}
    return results


def main():
    out = Path(sys.argv[1])
    with tempfile.TemporaryDirectory() as directory:
        tokenizer = build_tokenizer(Path(directory) / "tokenizer.json")
        conf = config(len(tokenizer))
        policy, reference = (lambda: seeded(LlamaForCausalLM, conf, 1)), (lambda: seeded(LlamaForCausalLM, conf, 2))
        simpo = {"loss_type": "simpo"}
        result = {
            "distillation": record_distillation(directory, tokenizer, policy, reference, grpo_completions(len(tokenizer))),
            "gkd": record_gkd(directory, tokenizer, policy, reference),
            "orpo": record_pairs(directory, tokenizer, policy, ORPOTrainer, ORPOConfig,
                                 {"plain": {}, "beta": {"beta": 0.7}}),
            "cpo": record_pairs(directory, tokenizer, policy, CPOTrainer, CPOConfig, {
                "sigmoid": {}, "smoothing": {"label_smoothing": 0.2, "beta": 0.4}, "hinge": {"loss_type": "hinge"},
                "ipo": {"loss_type": "ipo"}, "simpo": simpo, "no_tuning": {**simpo, "cpo_alpha": 0.0, "simpo_gamma": 0.2},
                "alpha": {"loss_type": "alphapo", "alpha": 0.25}}),
            "online_dpo": record_online_dpo(directory, tokenizer, policy, reference),
            "bema": record_bema(directory, tokenizer, policy),
        }
    (out / "experimental_reference.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
