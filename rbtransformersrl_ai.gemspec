# frozen_string_literal: true

require_relative 'lib/rbtransformersrl_ai/version'

Gem::Specification.new do |spec|
  spec.name = 'rbtransformersrl_ai'
  spec.version = RbTransformersRLAI::VERSION
  spec.authors = ['RbTransformersRL_AI contributors']
  spec.licenses = ['GPL-3.0-only']
  spec.summary = 'Post-training of language models in Ruby: SFT, DPO, GRPO, distillation and more'
  spec.description = <<~TEXT
    A Ruby port of the trainers of Hugging Face TRL on top of RbTorch_AI (LibTorch): supervised fine-tuning,
    preference optimization with DPO, KTO, ORPO and CPO, reinforcement learning with GRPO and RLOO, distillation and
    reward modeling of Llama, Qwen2 and Qwen3 models in the Hugging Face format, with or without LoRA adapters,
    checked against TRL #{RbTransformersRLAI::TRL_VERSION}.

    Tutorials in English and Polish: https://inzlukaszfuszara.github.io/RbTransformersRL_AI/

    rbtorch_ai compiles a native extension during installation and needs LibTorch and a C++20 compiler.
  TEXT
  spec.homepage = 'https://github.com/InzLukaszFuszara/RbTransformersRL_AI'
  spec.required_ruby_version = '>= 3.3'
  spec.bindir = 'exe'
  spec.executables = ['rbtrl']
  spec.files = Dir['lib/**/*.{rb,jinja,bib}', 'exe/*', 'README.md', 'CHANGELOG.md', 'LICENSE', 'NOTICE',
                   'LICENSES/{Apache-2.0,latex2sympy-MIT}.txt']
  spec.metadata = {
    'source_code_uri' => spec.homepage,
    'changelog_uri' => "#{spec.homepage}/blob/main/CHANGELOG.md",
    'bug_tracker_uri' => "#{spec.homepage}/issues",
    'rubygems_mfa_required' => 'true'
  }
  spec.add_dependency 'csv', '~> 3.0'
  spec.add_dependency 'rbtorch_ai', '~> 2.11'
end
