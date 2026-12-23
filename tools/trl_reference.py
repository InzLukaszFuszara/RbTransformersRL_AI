"""Record reference results of the original TRL for test/trl_parity_test.rb.

Usage: python3 tools/trl_reference.py test/fixtures

Needs: pip install trl==1.20.0. Nothing is downloaded: the models are random and tiny, the tokenizer is a word
level vocabulary written to tokenizer.json. Every dataset fits in one batch, so shuffling cannot change the results.
"""
import json
import math
import random
import sys
import tempfile
from pathlib import Path

import torch
import transformers
import trl
from trl import rewards
from trl.trainer import grpo_trainer, rloo_trainer
from datasets import Dataset
from tokenizers import Tokenizer, models, pre_tokenizers
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM, LlamaForSequenceClassification, PreTrainedTokenizerFast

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
    logs = [{k: v for k, v in entry.items() if k not in ("epoch", "step_time")} for entry in trainer.state.log_history if "loss" in entry]
    return {"logs": logs, "weight": dict(trainer.model.named_parameters())[watched].detach().tolist()}


def grpo_completions(vocab_size):
    """Fixed "generated" completions: 6 rows with distinct lengths, half of them ending with the eos token."""
    generator, batches = random.Random(0), []
    for _ in range(STEPS):
        lengths = generator.sample(range(2, 8), 6)
        batches.append([[generator.randrange(3, vocab_size) for _ in range(length - 1)] +
                        [1 if index % 2 else generator.randrange(3, vocab_size)]
                        for index, length in enumerate(lengths)])
    return batches


def length_reward(completion_ids, **kwargs):
    return [len(ids) / 2 for ids in completion_ids]


def remainder_reward(completion_ids, **kwargs):
    """No score for some completions and, now and then, for a whole prompt."""
    return [None if sum(ids) % 5 == 0 else sum(ids) % 7 / 3 for ids in completion_ids]


def record_grpo(directory, tokenizer, policy, reference, watched):
    # No warmup: with num_iterations the second step must see changed weights, or every ratio would be 1.
    twice = {"num_iterations": 2}
    cases = {f"{name}": {"loss_type": name, **twice} for name in (
        "grpo", "bnpo", "dr_grpo", "dapo", "cispo", "sapo", "luspo", "vespo")}
    cases |= {
        "once": {}, "kl": {"beta": 0.1, **twice}, "kl_uncorrected": {"beta": 0.1, "use_bias_correction_kl": False, **twice},
        "sync": {"beta": 0.1, "sync_ref_model": True, "ref_model_sync_steps": 1},
        "delta": {"delta": 1.3, "epsilon": 0.1, "epsilon_high": 0.4, **twice},
        "sequence": {"loss_type": "luspo", "importance_sampling_level": "sequence", **twice},
        "accumulated": {"per_device_train_batch_size": 3, "gradient_accumulation_steps": 2, **twice},
        "accumulated_grpo": {"loss_type": "grpo", "per_device_train_batch_size": 3, "gradient_accumulation_steps": 2,
                             "entropy_coef": 0.02},
        "truncated": {"mask_truncated_completions": True, **twice}, "quantile": {"top_entropy_quantile": 0.5, **twice},
        "entropy": {"entropy_coef": 0.05, "top_entropy_quantile": 0.6},
        "adaptive": {"use_adaptive_entropy": True, "entropy_target": 3.0, "entropy_coef": 0.1, "entropy_coef_delta": 0.03},
        "unscaled": {"scale_rewards": "none"}, "batch_scale": {"scale_rewards": "batch"},
        "normalized": {"multi_objective_aggregation": "normalize_then_sum", "reward_weights": [0.3, 1.5]},
        "temperature": {"temperature": 0.7, **twice}, "off_policy": {"off_policy_mask_threshold": 0.01, **twice},
    }
    batches = grpo_completions(len(tokenizer))
    prompts = [{"prompt": row["prompt"]} for row in PAIRS[:2]]
    result = {"completions": batches, "prompts": prompts, "cases": {}}
    # The original loads the reference model from the Hub by name; here it is a local random model.
    grpo_trainer.create_model_from_path = lambda *_, **__: reference()
    for name, extra in cases.items():
        args = trl.GRPOConfig(**{**arguments(directory), "per_device_train_batch_size": 6, "num_generations": 3,
                                 "max_completion_length": 7, "shuffle_dataset": False, "warmup_steps": 0, "pad_to_multiple_of": None, **extra})
        trainer = trl.GRPOTrainer(policy(), reward_funcs=[length_reward, remainder_reward], args=args,
                                  train_dataset=Dataset.from_list(prompts), processing_class=tokenizer)
        generated = iter(batches)
        trainer._generate_single_turn = lambda *_: (next(generated), None, None)
        result["cases"][name] = {"options": {"warmup_steps": 0, **extra}, **run(trainer, watched)}
    return result


def record_rloo(directory, tokenizer, policy, reference, watched, batches):
    twice = {"num_iterations": 2}
    cases = {
        "plain": {"beta": 0.0}, "kl": {}, "kl_strong": {"beta": 0.5, **twice}, "iterations": {"beta": 0.0, **twice},
        "clipped": {"beta": 0.0, "epsilon": 0.05, "epsilon_high": 0.3, **twice},
        "normalized": {"normalize_advantages": True, **twice}, "reward_clip": {"reward_clip_range": [1.5, 3.0]},
        "weights": {"reward_weights": [0.3, 1.5]}, "truncated": {"mask_truncated_completions": True, **twice},
        "temperature": {"temperature": 0.7, **twice}, "sync": {"sync_ref_model": True, "ref_model_sync_steps": 1},
        "accumulated": {"per_device_train_batch_size": 3, "gradient_accumulation_steps": 2, **twice},
    }
    rloo_trainer.create_model_from_path = lambda *_, **__: reference()
    results = {}
    for name, extra in cases.items():
        extra = {"warmup_steps": 0, **extra}
        args = trl.RLOOConfig(**{**arguments(directory), "per_device_train_batch_size": 6, "num_generations": 3,
                                 "max_completion_length": 7, "shuffle_dataset": False, "pad_to_multiple_of": None, **extra})
        trainer = trl.RLOOTrainer(policy(), reward_funcs=[length_reward, remainder_reward], args=args,
                                  train_dataset=Dataset.from_list([{"prompt": row["prompt"]} for row in PAIRS[:2]]),
                                  processing_class=tokenizer)
        generated = iter(batches)
        trainer._generate_single_turn = lambda *_: next(generated)
        results[name] = {"options": extra, **run(trainer, watched)}
    return results


def record_kto(directory, tokenizer, policy, reference, watched):
    labelled = [{"prompt": row["prompt"], "completion": row[key], "label": key == "chosen"}
                for row in PAIRS for key in ("chosen", "rejected")][:5]
    cases = {
        "kto": (labelled, {}), "beta": (labelled, {"beta": 0.7, "desirable_weight": 0.6, "undesirable_weight": 1.3}),
        "apo": (labelled, {"loss_type": "apo_zero_unpaired", "beta": 0.5}), "pairs": (PAIRS, {"beta": 0.5}),
        "precomputed": (labelled, {"precompute_ref_log_probs": True}), "truncated": (labelled, {"max_length": 6}),
        "desirable": ([row for row in labelled if row["label"]], {}), "batches": (labelled, {"per_device_train_batch_size": 3}),
        "sync": (labelled, {"sync_ref_model": True, "ref_model_sync_steps": 1}),
        "accumulated": (labelled, {"per_device_train_batch_size": 3, "gradient_accumulation_steps": 2}),
    }
    # The gem shuffles with a different generator, so both sides train in the order of the rows.
    shuffle, Dataset.shuffle = Dataset.shuffle, lambda dataset, **_: dataset
    results = {}
    for name, (rows, extra) in cases.items():
        extra = {"warmup_steps": 0, **extra}
        args = trl.KTOConfig(**{**arguments(directory), "pad_to_multiple_of": None, **extra})
        trainer = trl.KTOTrainer(policy(), reference(), args=args, train_dataset=Dataset.from_list(rows),
                                 processing_class=tokenizer)
        results[name] = {"options": extra, "rows": rows, **run(trainer, watched)}
    Dataset.shuffle = shuffle
    return results


def record_sampling():
    """Logits filtered by the original processors for a batch of two."""
    generator = torch.Generator().manual_seed(0)
    logits, ids = torch.randn((2, 12), generator=generator) * 3, torch.tensor([[1, 4, 4], [7, 0, 11]])
    cases = [{"temperature": 0.7}, {"top_k": 4}, {"top_p": 0.6}, {"min_p": 0.2}, {"repetition_penalty": 1.5}, {"top_p": 0.01},
             {"temperature": 1.4, "top_k": 6, "top_p": 0.8, "min_p": 0.05, "repetition_penalty": 1.2}]
    model = seeded(LlamaForCausalLM, config(12), 0)
    results = []
    for options in cases:
        generation = GenerationConfig(**{"do_sample": True, "temperature": 1.0, "top_k": 0, "top_p": 1.0, **options})
        processors = model._get_logits_processor(generation, input_ids_seq_length=3, encoder_input_ids=ids,
                                                 device="cpu", model_kwargs={})
        filtered = processors(ids, logits.clone())
        results.append({"options": options, "logits": [[None if math.isinf(v) else v for v in row]
                                                       for row in filtered.tolist()]})
    return {"logits": logits.tolist(), "ids": ids.tolist(), "cases": results}


def record_rewards():
    texts = ["<think>a</think>b", "<think>\na\nb</think>", "x<think>a</think>", "<think>a<think>b</think>", "<think>a", "",
             "\n<think>a</think>", "<think>a</think><think>b</think>"]
    ids = [[1, 2, 3, 4], [5] * 9, [1, 2, 1, 2, 1, 2], [1], list(range(8)), [3] * 12]
    return {
        "texts": texts, "think_format": rewards.think_format_reward([[{"content": text}] for text in texts]),
        "ids": ids, "repetition": rewards.get_repetition_penalty_reward(ngram_size=2, max_penalty=-0.5)(ids),
        "overlong": rewards.get_soft_overlong_punishment(max_completion_len=10, soft_punish_cache=4)(ids),
    }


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

        result["grpo"] = record_grpo(directory, tokenizer, policy, reference, layer)
        result["rloo"] = record_rloo(directory, tokenizer, policy, reference, layer, result["grpo"]["completions"])
        result["kto"] = record_kto(directory, tokenizer, policy, reference, layer)

    result["sampling"] = record_sampling()
    result["rewards"] = record_rewards()
    padded, visible = torch.tensor([[0, 0, 5, 9], [3, 4, 5, 6]]), torch.tensor([[0, 0, 1, 1], [1, 1, 1, 1]])
    generated = policy().generate(input_ids=padded, attention_mask=visible, max_new_tokens=12, do_sample=False)
    penalized = policy().generate(input_ids=padded[1:], max_new_tokens=12, do_sample=False, repetition_penalty=1.3)
    result["greedy"] = {"prompts": [[5, 9], [3, 4, 5, 6]], "completions": generated[:, 4:].tolist(),
                        "penalized": penalized[0, 4:].tolist()}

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
