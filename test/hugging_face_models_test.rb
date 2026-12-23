# frozen_string_literal: true

require_relative 'test_helper'

# Modele zapisane przez Transformers (tools/hugging_face_reference.py).
class HuggingFaceModelsTest < Minitest::Test
  include TestSupport

  FIXTURES = File.join(__dir__, 'fixtures/hugging_face')
  REFERENCE = JSON.parse(File.read(File.join(FIXTURES, 'reference.json')))
  TYPES = { 'llama_float16' => :float16, 'qwen3_bfloat16' => :bfloat16 }.freeze
  # Dokładność zależy od liczby bitów mantysy typu.
  TOLERANCES = { float32: 2e-5, float16: 2e-2, bfloat16: 1e-1 }.freeze

  REFERENCE['models'].each do |name, expected|
    define_method("test_#{name}_matches_transformers") do
      model = load_model(name)
      type = TYPES.fetch(name, :float32)
      assert_equal [type], model.parameters.map(&:dtype).uniq
      assert_values expected, outputs(model), TOLERANCES.fetch(type)
    end

    define_method("test_#{name}_survives_saving") do
      model = load_model(name)
      Dir.mktmpdir do |directory|
        model.save_pretrained(directory)
        assert_equal outputs(model), outputs(model.class.from_pretrained(directory))
        assert_equal model.config.to_h, model.class.from_pretrained(directory).config.to_h
      end
    end
  end

  def test_dtype_option_converts_weights
    model = Models::CausalLM.from_pretrained(File.join(FIXTURES, 'llama_float16'), dtype: :float32)
    assert_equal [:float32], model.parameters.map(&:dtype).uniq
    assert_values REFERENCE['models']['llama_float16'], outputs(model), 2e-2
  end

  def test_classifier_from_causal_checkpoint
    model = Models::SequenceClassifier.from_pretrained(File.join(FIXTURES, 'qwen3'))
    causal = load_model('qwen3')
    assert_equal flat(Models.named(causal)['model.norm.weight']), flat(Models.named(model)['model.norm.weight'])
    assert_equal [2], model.forward(T.tensor([[1, 2], [3, 4]])).sizes
    copy = Models::SequenceClassifier.from_causal_lm(load_model('qwen3_bfloat16'))
    assert_equal [:bfloat16], copy.parameters.map(&:dtype).uniq
  end

  def test_wrong_weights_are_reported
    in_copy('qwen3') do |directory|
      file = File.join(directory, 'model.safetensors')
      tensors = Safetensors.load(file)
      assert_weights_error(/Missing weights: model.norm.weight/, file, tensors.except('model.norm.weight'))
      assert_weights_error(/Unexpected weight extra/, file, tensors.merge('extra' => T.ones([1])))
      assert_weights_error(/shape \[3\], expected \[16\]/, file, tensors.merge('model.norm.weight' => T.ones([3])))
      File.delete(file)
      assert_raises(ArgumentError) { Models::CausalLM.from_pretrained(directory) }
    end
  end

  def test_unsupported_settings_are_reported
    { hidden_act: 'gelu', use_sliding_window: true, quantization_config: { bits: 4 }, model_type: 'gpt2',
      rope_scaling: { type: 'dynamic', factor: 2.0 }, partial_rotary_factor: 0.5, layer_types: ['sliding_attention'],
      hidden_size: nil }.each do |name, value|
      in_copy('qwen3') do |directory|
        file = File.join(directory, 'config.json')
        settings = JSON.parse(File.read(file), symbolize_names: true).except(:rope_parameters)
        File.write(file, JSON.generate(settings.merge(name => value)))
        error = assert_raises(ConfigurationError, name) { Models::CausalLM.from_pretrained(directory) }
        assert_match(/#{name == :rope_scaling ? 'dynamic' : name}/, error.message)
      end
    end
  end

  # Pliki sprzed Transformers 5 mają rope_theta i rope_scaling zamiast rope_parameters.
  def test_old_rope_format
    in_copy('llama3') do |directory|
      file = File.join(directory, 'config.json')
      settings = JSON.parse(File.read(file))
      rope = settings.delete('rope_parameters')
      settings['rope_theta'] = rope.delete('rope_theta')
      rope['type'] = rope.delete('rope_type')
      File.write(file, JSON.generate(settings.merge('rope_scaling' => rope)))
      assert_values REFERENCE['models']['llama3'], outputs(Models::CausalLM.from_pretrained(directory)), 2e-5
    end
  end

  def test_saving_replaces_other_weight_files
    model = load_model('qwen2_sharded')
    Dir.mktmpdir do |directory|
      model.save_pretrained(directory, max_shard_size: 5000)
      index = JSON.parse(File.read(File.join(directory, 'model.safetensors.index.json')))
      files = Dir.glob('model-*', base: directory)
      assert_equal files.sort, index['weight_map'].values.uniq.sort
      assert_operator files.length, :>, 1
      assert(files.all? { |file| File.size(File.join(directory, file)) < 7000 })
      assert_equal model.num_parameters * 4, index['metadata']['total_size']
      assert_equal outputs(model), outputs(Models::CausalLM.from_pretrained(directory))
      model.save_pretrained(directory)
      assert_equal %w[config.json model.safetensors], Dir.children(directory).sort
    end
  end

  def test_weights_of_older_gem_versions
    model = tiny_model
    Dir.mktmpdir do |directory|
      File.write(File.join(directory, 'config.json'),
                 JSON.generate(vocab_size: 260, hidden_size: 16, intermediate_size: 64, num_hidden_layers: 1,
                               num_attention_heads: 2, num_key_value_heads: 2, rope_theta: 10_000.0,
                               rms_norm_eps: 1e-6, initializer_range: 0.02, tie_word_embeddings: false,
                               residual_dropout: 0.0))
      T.save(model, File.join(directory, 'model.pt'))
      assert_equal snapshot(model), snapshot(Models::CausalLM.from_pretrained(directory))
    end
  end

  private

  def load_model(name)
    type = name.end_with?('reward') ? Models::SequenceClassifier : Models::CausalLM
    type.from_pretrained(File.join(FIXTURES, name)).tap(&:eval)
  end

  # Te same pozycje, które zapisuje skrypt.
  def outputs(model)
    logits = model.forward(T.tensor(REFERENCE['input_ids']), attention_mask: T.tensor(REFERENCE['attention_mask']))
    return flat(logits) if logits.dim == 1

    flat(logits[0].narrow(0, 44, 4)) + flat(logits[1].narrow(0, 36, 4))
  end

  def in_copy(name)
    Dir.mktmpdir do |directory|
      FileUtils.cp_r(File.join(FIXTURES, name, '.'), directory)
      yield directory
    end
  end

  def assert_weights_error(pattern, file, tensors)
    Safetensors.save(file, tensors)
    error = assert_raises(ArgumentError) { Models::CausalLM.from_pretrained(File.dirname(file)) }
    assert_match pattern, error.message
  end
end
