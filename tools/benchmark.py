"""The measurements of tools/benchmark.rb with the original TRL.

Usage: OMP_NUM_THREADS=4 python3 tools/benchmark.py

Needs the same packages as trl_reference.py.
"""
import random
import statistics
import tempfile
import time

import torch
import trl
from datasets import Dataset
from tokenizers import Regex, Tokenizer, models, pre_tokenizers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast, TrainerCallback

STEPS, WARMUP, LENGTH = 12, 2, 128


class Clock(TrainerCallback):
    def __init__(self):
        self.times = []

    def on_step_end(self, *_, **__):
        self.times.append(time.perf_counter())

    def median(self):
        gaps = [(after - before) * 1000 for before, after in zip(self.times, self.times[1:])]
        return sorted(gaps[WARMUP - 1:])[len(gaps[WARMUP - 1:]) // 2]


def model():
    return LlamaForCausalLM(LlamaConfig(vocab_size=4096, hidden_size=256, intermediate_size=768, num_hidden_layers=4,
                                        num_attention_heads=8, num_key_value_heads=8, tie_word_embeddings=False)).float()


def tokenizer():
    """One token per letter, like the byte tokenizer of the gem."""
    vocab = {"<eos>": 0, "<unk>": 1, **{chr(97 + i): i + 2 for i in range(26)}}
    words = Tokenizer(models.WordLevel(vocab, unk_token="<unk>"))
    words.pre_tokenizer = pre_tokenizers.Split(Regex("."), "isolated")
    return PreTrainedTokenizerFast(tokenizer_object=words, eos_token="<eos>", pad_token="<eos>", unk_token="<unk>")


def training(trainer_class, config_class, rows, **options):
    clock = Clock()
    with tempfile.TemporaryDirectory() as directory:
        args = config_class(output_dir=directory, use_cpu=True, bf16=False, gradient_checkpointing=False, max_steps=STEPS,
                            per_device_train_batch_size=4, logging_steps=100, save_strategy="no", report_to="none",
                            max_length=LENGTH, disable_tqdm=True)
        trainer_class(model(), args=args, train_dataset=Dataset.from_list(rows), processing_class=tokenizer(),
                      callbacks=[clock], **options).train()
    return clock.median()


def generation():
    subject, prompts, times = model(), torch.randint(10, 4096, (4, 32)), []
    for _ in range(4):
        started = time.perf_counter()
        subject.generate(input_ids=prompts, attention_mask=torch.ones_like(prompts), max_new_tokens=64, min_new_tokens=64,
                         do_sample=False)
        times.append((time.perf_counter() - started) * 1000)
    return statistics.median(times[1:])


def main():
    numbers = random.Random(0)
    letters = lambda count: "".join(chr(numbers.randrange(97, 123)) for _ in range(count))
    rows = [{"input_ids": [numbers.randrange(10, 4096) for _ in range(LENGTH)]} for _ in range(48)]
    sft = training(trl.SFTTrainer, trl.SFTConfig, rows)
    pairs = [{"prompt": letters(64), "chosen": letters(63), "rejected": letters(63)} for _ in range(48)]
    dpo = training(trl.DPOTrainer, trl.DPOConfig, pairs, ref_model=model())
    print(f"SFT step: {sft:.0f} ms\nDPO step: {dpo:.0f} ms\nGeneration of 4 x 64 tokens: {generation():.0f} ms")
    with open("/proc/self/status") as status:
        peak = next(int(line.split()[1]) for line in status if line.startswith("VmHWM"))
    print(f"Peak memory of the process: {peak // 1024} MB")


if __name__ == "__main__":
    main()
