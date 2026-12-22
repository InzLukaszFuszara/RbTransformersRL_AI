"""Record LoRA training with the original TRL and PEFT for test/lora_parity_test.rb.

Usage: python3 tools/lora_reference.py test/fixtures/lora

Needs: pip install trl==1.20.0 peft==0.22.0. Models, data and options come from trl_reference.py. Every case writes the
adapter from before (initial) and after training (trained), saved by PEFT, and its logs go to lora_reference.json.
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

import peft
import torch
import trl
from datasets import Dataset
from peft import LoraConfig, get_peft_model
from transformers import LlamaForCausalLM, LlamaForSequenceClassification

from trl_reference import (COMPLETIONS, PAIRS, TEXTS, arguments, build_tokenizer, config, grpo_completions, length_reward,
                           remainder_reward, run, seeded)

LABELLED = [{"prompt": row["prompt"], "completion": row[key], "label": key == "chosen"}
            for row in PAIRS for key in ("chosen", "rejected")][:5]
ROLLOUTS = {"per_device_train_batch_size": 6, "num_generations": 3, "max_completion_length": 7, "shuffle_dataset": False,
            "pad_to_multiple_of": None, "warmup_steps": 0, "num_iterations": 2}
PLAIN = {"r": 4, "lora_alpha": 8}
# name: (trainer, rows, trainer options, LoRA options, does the model have a trained adapter before the trainer?)
CASES = {
    "sft": ("SFT", TEXTS, {}, PLAIN, False),
    "sft_all_linear": ("SFT", COMPLETIONS, {}, {**PLAIN, "target_modules": "all-linear", "use_rslora": True}, False),
    "sft_selected": ("SFT", TEXTS, {"weight_decay": 0.1}, {**PLAIN, "target_modules": ["q_proj", "mlp.up_proj", "o_proj"],
                                                           "exclude_modules": ["o_proj"], "layers_to_transform": [1]}, False),
    "sft_pattern": ("SFT", TEXTS, {}, {**PLAIN, "target_modules": ".*[.]0[.].*(k|gate)_proj", "modules_to_save": ["lm_head"]}, False),
    "dpo": ("DPO", PAIRS, {}, PLAIN, False), "dpo_trained": ("DPO", PAIRS, {}, PLAIN, True),
    "dpo_precomputed": ("DPO", PAIRS, {"precompute_ref_log_probs": True}, PLAIN, True),
    "kto": ("KTO", LABELLED, {}, PLAIN, False), "kto_trained": ("KTO", LABELLED, {}, PLAIN, True),
    "reward": ("Reward", PAIRS, {}, {**PLAIN, "task_type": "SEQ_CLS"}, False),
    "grpo": ("GRPO", PAIRS[:2], {**ROLLOUTS, "beta": 0.1}, PLAIN, False),
    "grpo_trained": ("GRPO", PAIRS[:2], {**ROLLOUTS, "beta": 0.1}, PLAIN, True),
    "rloo": ("RLOO", PAIRS[:2], {**ROLLOUTS, "beta": 0.1}, PLAIN, False),
    "rloo_trained": ("RLOO", PAIRS[:2], {**ROLLOUTS, "beta": 0.1}, PLAIN, True),
}


def randomize(model):
    generator = torch.Generator().manual_seed(4)
    with torch.no_grad():
        for name, parameter in model.named_parameters():
            if ".default." in name and "lora_" in name:
                parameter.normal_(0.0, 0.2, generator=generator)


def save(model, directory):
    model.save_pretrained(directory, selected_adapters=["default"])
    (directory / "README.md").unlink(missing_ok=True)


def record(name, out, scratch, tokenizer, conf):
    kind, rows, extra, options, trained = CASES[name]
    classifier = kind == "Reward"
    model = seeded(LlamaForSequenceClassification, conf, 3) if classifier else seeded(LlamaForCausalLM, conf, 1)
    lora = LoraConfig(**options)
    rollouts = kind in ("GRPO", "RLOO")
    parameters = {"processing_class": tokenizer, "args": getattr(trl, f"{kind}Config")(**{**arguments(scratch), **extra})}
    if rollouts:
        rows = [{"prompt": row["prompt"]} for row in rows]
        parameters["reward_funcs"] = [length_reward, remainder_reward]
    if trained:
        model = get_peft_model(model, lora)
        randomize(model)
        save(model, out / name / "initial")
    else:
        parameters["peft_config"] = lora
    trainer = getattr(trl, f"{kind}Trainer")(model, train_dataset=Dataset.from_list(rows), **parameters)
    if not trained:
        save(trainer.model, out / name / "initial")
    if rollouts:
        batches = iter(grpo_completions(len(tokenizer)))
        trainer._generate_single_turn = lambda *_: (next(batches), None, None) if kind == "GRPO" else next(batches)
    watched = next(key for key, value in trainer.model.named_parameters() if value.requires_grad)
    logs = run(trainer, watched)["logs"]
    save(trainer.model, out / name / "trained")
    trainer.model.eval()
    ids = torch.tensor([[3, 4, 5, 6, 7]])
    with torch.no_grad():
        logits = trainer.model(input_ids=ids).logits.flatten().tolist()
    return {"trainer": kind, "options": extra, "rows": rows, "lora": options, "trained": trained, "logs": logs, "logits": logits}


def main():
    out = Path(sys.argv[1])
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    # The gem shuffles with a different generator, so both sides train in the order of the rows.
    Dataset.shuffle = lambda dataset, **_: dataset
    with tempfile.TemporaryDirectory() as scratch:
        tokenizer = build_tokenizer(Path(scratch) / "tokenizer.json")
        cases = {name: record(name, out, scratch, tokenizer, config(len(tokenizer))) for name in CASES}
    result = {"versions": {"trl": trl.__version__, "peft": peft.__version__}, "input_ids": [[3, 4, 5, 6, 7]], "cases": cases}
    (out / "lora_reference.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
