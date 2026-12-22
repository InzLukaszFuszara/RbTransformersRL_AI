"""Record reference results of the original TRL for test/trl_parity_test.rb.

Usage: python3 tools/trl_reference.py test/fixtures

Needs: pip install trl==1.20.0. Nothing is downloaded: the models are random and tiny, the tokenizer is a word
level vocabulary written to tokenizer.json. Every dataset fits in one batch, so shuffling cannot change the results.
"""
import json
import sys
import tempfile
from pathlib import Path

import torch
import transformers
import trl
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification, PreTrainedTokenizerFast

TEXTS = [{"text": "the cat sat on the mat"}, {"text": "a dog ran"}, {"text": "the dog sat on a red mat by the door"}]
PAIRS = [
    {"prompt": "the sky is ", "chosen": "blue and clear", "rejected": "green"},
    {"prompt": "a cat ", "chosen": "sat", "rejected": "ran by the red door"},
    {"prompt": "the dog is on ", "chosen": "a red mat", "rejected": "the sky"},
]
COMPLETIONS = [{"prompt": row["prompt"], "completion": row["chosen"]} for row in PAIRS]
STEPS = 3


def build_tokenizer(path):
    words = sorted({w for row in TEXTS + PAIRS for text in row.values() for w in text.split()})
    vocab = {token: i for i, token in enumerate(["<pad>", "<eos>", "<unk>", *words])}
    tokenizer = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tokenizer.add_special_tokens(["<pad>", "<eos>", "<unk>"])
    tokenizer.save(str(path))
    return PreTrainedTokenizerFast(tokenizer_object=tokenizer, pad_token="<pad>", eos_token="<eos>", unk_token="<unk>")


def config(vocab_size):
    return LlamaConfig(vocab_size=vocab_size, hidden_size=16, intermediate_size=24, num_hidden_layers=2,
                       num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=64, rms_norm_eps=1e-6,
                       tie_word_embeddings=False, pad_token_id=0, eos_token_id=1, bos_token_id=None, num_labels=1)


def seeded(cls, conf, seed, scale=8.0):
    """Random model with weights large enough to give clearly different logits."""
    torch.manual_seed(seed)
    model = cls(conf).float()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.dim() > 1:
                parameter.normal_(0.0, 0.02 * scale)
    return model


def weights(model):
    return {name: value.tolist() for name, value in model.state_dict().items()}


def arguments(directory, **extra):
    return dict(output_dir=directory, use_cpu=True, bf16=False, report_to="none", save_strategy="no",
                logging_steps=1, max_steps=STEPS, per_device_train_batch_size=8, gradient_checkpointing=False,
                learning_rate=1e-2, warmup_steps=1, disable_tqdm=True, **extra)


def run(trainer, watched):
    trainer.train()
    logs = [{k: v for k, v in entry.items() if k != "epoch"} for entry in trainer.state.log_history if "loss" in entry]
    return {"logs": logs, "weight": dict(trainer.model.named_parameters())[watched].detach().tolist()}


def main():
    out = Path(sys.argv[1])
    out.mkdir(parents=True, exist_ok=True)
    tokenizer = build_tokenizer(out / "tokenizer.json")
    conf = config(len(tokenizer))
    policy, reference = (lambda: seeded(LlamaForCausalLM, conf, 1)), (lambda: seeded(LlamaForCausalLM, conf, 2))
    classifier = lambda: seeded(LlamaForSequenceClassification, conf, 3)
    result = {"versions": {"trl": trl.__version__, "transformers": transformers.__version__,
                           "torch": torch.__version__},
              "config": {k: getattr(conf, k) for k in ("vocab_size", "hidden_size", "intermediate_size",
                                                       "num_hidden_layers", "num_attention_heads",
                                                       "num_key_value_heads", "rms_norm_eps")},
              "texts": TEXTS, "pairs": PAIRS, "completions": COMPLETIONS,
              "policy": weights(policy()), "reference": weights(reference()), "classifier": weights(classifier())}

    ids = torch.tensor([[3, 4, 5, 6, 7], [8, 9, 10, 0, 0]])
    mask = torch.tensor([[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]])
    with torch.no_grad():
        result["forward"] = {"input_ids": ids.tolist(), "attention_mask": mask.tolist(),
                             "logits": policy()(ids, attention_mask=mask).logits.tolist(),
                             "rewards": classifier()(ids, attention_mask=mask).logits.squeeze(-1).tolist()}

    with tempfile.TemporaryDirectory() as directory:
        head, layer = "lm_head.weight", "model.layers.0.self_attn.q_proj.weight"
        result["sft"] = {}
        for name, rows, extra in [("text", TEXTS, {}), ("dft", TEXTS, {"loss_type": "dft"}),
                                  ("completion", COMPLETIONS, {}), ("keep_end", TEXTS, {"max_length": 4,
                                                                                       "truncation_mode": "keep_end"}),
                                  ("weight_decay", TEXTS, {"weight_decay": 0.1, "lr_scheduler_type": "cosine"})]:
            args = trl.SFTConfig(**arguments(directory, **extra))
            trainer = trl.SFTTrainer(policy(), args=args, train_dataset=Dataset.from_list(rows),
                                     processing_class=tokenizer)
            result["sft"][name] = {"options": extra, **run(trainer, head)}

        cases = {name: {"loss_type": [name]} for name in (
            "sigmoid", "hinge", "ipo", "nca_pair", "bco_pair", "sppo_hard", "aot_unpaired", "apo_zero", "apo_down",
            "discopop", "sft", "sigmoid_norm")}
        cases |= {name: {"loss_type": [name], "label_smoothing": 0.1} for name in ("exo_pair", "robust", "udpo", "aot")}
        cases |= {name: {"f_divergence_type": name} for name in ("forward_kl", "js_divergence", "alpha_divergence")}
        cases |= {"ld_alpha": {"ld_alpha": 0.3}, "wpo": {"use_weighting": True},
                  "mixed": {"loss_type": ["sigmoid", "bco_pair", "sft"], "loss_weights": [0.8, 0.2, 1.0]}}
        result["dpo"] = {}
        for name, extra in cases.items():
            args = trl.DPOConfig(**arguments(directory, **extra))
            trainer = trl.DPOTrainer(policy(), ref_model=reference(), args=args, train_dataset=Dataset.from_list(PAIRS),
                                     processing_class=tokenizer)
            result["dpo"][name] = {"options": extra, **run(trainer, layer)}

        result["reward"] = {}
        for name, rows, extra in [("plain", PAIRS, {}), ("centered", PAIRS, {"center_rewards_coefficient": 0.01}),
                                  ("margin", [{**row, "margin": 0.5} for row in PAIRS], {})]:
            args = trl.RewardConfig(**arguments(directory, **extra))
            trainer = trl.RewardTrainer(classifier(), args=args, train_dataset=Dataset.from_list(rows),
                                        processing_class=tokenizer)
            result["reward"][name] = {"options": extra, **run(trainer, "score.weight")}

    lengths = [(7 * i * i + 3 * i) % 13 for i in range(40)]
    rows = [{"input_ids": [100 * i + j for j in range(n)], "labels": [100 * i + j for j in range(n)]}
            for i, n in enumerate(lengths)]
    result["packing"] = {"rows": rows, "seq_length": 10, "packed": {
        strategy: trl.pack_dataset(Dataset.from_list(rows), 10, strategy).to_list()
        for strategy in ("bfd", "bfd_split", "wrapped")}}
    prompts = [{"chosen": "The sky is blue.", "rejected": "The sky is green."}, {"chosen": "ab", "rejected": "abc"},
               {"chosen": "xyz", "rejected": "abc"}]
    result["extract_prompt"] = [{"example": row, "result": trl.extract_prompt(row)} for row in prompts]
    (out / "trl_reference.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
