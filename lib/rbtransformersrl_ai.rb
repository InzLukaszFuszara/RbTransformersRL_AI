# frozen_string_literal: true

require 'rbtorch_ai'

# Trening modeli językowych metodami biblioteki TRL na tensorach RbTorch_AI.
module RbTransformersRLAI
  # Skrót używany wewnątrz gema.
  Torch = ::RbTorchAI
  private_constant :Torch

  # Etykieta pomijana przez funkcję straty.
  IGNORE_INDEX = -100

  # Błąd konfiguracji trenera lub danych.
  class ConfigurationError < ArgumentError; end
end

require_relative 'rbtransformersrl_ai/version'
require_relative 'rbtransformersrl_ai/config'
require_relative 'rbtransformersrl_ai/tensor_utils'
require_relative 'rbtransformersrl_ai/token_scores'
require_relative 'rbtransformersrl_ai/data/dataset'
require_relative 'rbtransformersrl_ai/data/formats'
require_relative 'rbtransformersrl_ai/data/packing'
require_relative 'rbtransformersrl_ai/data/tokenize'
require_relative 'rbtransformersrl_ai/jinja'
require_relative 'rbtransformersrl_ai/tokenization/chat_template'
require_relative 'rbtransformersrl_ai/tokenization/base'
require_relative 'rbtransformersrl_ai/tokenization/byte_tokenizer'
require_relative 'rbtransformersrl_ai/tokenization/hugging_face_tokenizer'
require_relative 'rbtransformersrl_ai/models/safetensors'
require_relative 'rbtransformersrl_ai/models/weight_files'
require_relative 'rbtransformersrl_ai/models/hugging_face_config'
require_relative 'rbtransformersrl_ai/models/rotary_embedding'
require_relative 'rbtransformersrl_ai/models/transformer_config'
require_relative 'rbtransformersrl_ai/models/gradient_checkpointing'
require_relative 'rbtransformersrl_ai/models/layers'
require_relative 'rbtransformersrl_ai/models/attention_mask'
require_relative 'rbtransformersrl_ai/models/pretrained_model'
require_relative 'rbtransformersrl_ai/models/generation'
require_relative 'rbtransformersrl_ai/models/causal_lm'
require_relative 'rbtransformersrl_ai/models/sequence_classifier'
require_relative 'rbtransformersrl_ai/models/reference'
require_relative 'rbtransformersrl_ai/math'
require_relative 'rbtransformersrl_ai/rewards'
require_relative 'rbtransformersrl_ai/trainer/training_config'
require_relative 'rbtransformersrl_ai/trainer/schedules'
require_relative 'rbtransformersrl_ai/trainer/optimization'
require_relative 'rbtransformersrl_ai/trainer/metrics'
require_relative 'rbtransformersrl_ai/trainer/callbacks'
require_relative 'rbtransformersrl_ai/trainer/checkpoint'
require_relative 'rbtransformersrl_ai/trainer/base_trainer'
require_relative 'rbtransformersrl_ai/trainer/sft_config'
require_relative 'rbtransformersrl_ai/trainer/sft_collator'
require_relative 'rbtransformersrl_ai/trainer/sft_preprocessor'
require_relative 'rbtransformersrl_ai/trainer/sft_trainer'
require_relative 'rbtransformersrl_ai/trainer/reference_model'
require_relative 'rbtransformersrl_ai/trainer/dpo_config'
require_relative 'rbtransformersrl_ai/trainer/dpo_collator'
require_relative 'rbtransformersrl_ai/trainer/dpo_preprocessor'
require_relative 'rbtransformersrl_ai/trainer/dpo_losses'
require_relative 'rbtransformersrl_ai/trainer/dpo_trainer'
require_relative 'rbtransformersrl_ai/trainer/reward_config'
require_relative 'rbtransformersrl_ai/trainer/reward_collator'
require_relative 'rbtransformersrl_ai/trainer/reward_preprocessor'
require_relative 'rbtransformersrl_ai/trainer/reward_trainer'
require_relative 'rbtransformersrl_ai/trainer/kto_config'
require_relative 'rbtransformersrl_ai/trainer/kto_preprocessor'
require_relative 'rbtransformersrl_ai/trainer/kto_collator'
require_relative 'rbtransformersrl_ai/trainer/kto_trainer'
require_relative 'rbtransformersrl_ai/trainer/rollout_config'
require_relative 'rbtransformersrl_ai/trainer/advantages'
require_relative 'rbtransformersrl_ai/trainer/reward_functions'
require_relative 'rbtransformersrl_ai/trainer/rollout_batches'
require_relative 'rbtransformersrl_ai/trainer/rollout'
require_relative 'rbtransformersrl_ai/trainer/rollout_metrics'
require_relative 'rbtransformersrl_ai/trainer/rollout_trainer'
require_relative 'rbtransformersrl_ai/trainer/grpo_config'
require_relative 'rbtransformersrl_ai/trainer/grpo_losses'
require_relative 'rbtransformersrl_ai/trainer/entropy_bonus'
require_relative 'rbtransformersrl_ai/trainer/grpo_trainer'
require_relative 'rbtransformersrl_ai/trainer/rloo_config'
require_relative 'rbtransformersrl_ai/trainer/leave_one_out'
require_relative 'rbtransformersrl_ai/trainer/rloo_trainer'
