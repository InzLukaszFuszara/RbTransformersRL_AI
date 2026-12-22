# frozen_string_literal: true

module RbTransformersRLAI
  # Pętla treningowa wspólna dla metod. Podklasa definiuje:
  #
  # * prepare_dataset(dataset) — tokenizacja,
  # * collate(rows) — Hash tensorów dla listy wierszy,
  # * compute_loss(inputs, num_items) — skalar straty; wpisuje miary do metrics.
  #
  # Model to moduł RbTorchAI z metodą forward(input_ids, attention_mask:, position_ids:) zwracającą logity.
  # peft_config: LoraConfig, z którym uczy się tylko nowy adapter LoRA.
  class BaseTrainer
    include ModelSetup
    include Publishing

    # Wynik train.
    TrainOutput = Struct.new(:global_step, :training_loss)

    attr_reader :model, :args, :tokenizer, :train_dataset, :eval_dataset, :metrics, :log_history,
                :global_step, :callbacks

    def initialize(model:, args:, tokenizer:, train_dataset:, eval_dataset: nil, callbacks: [], # rubocop:disable Metrics/ParameterLists
                   peft_config: nil)
      @args = args
      @tokenizer = tokenizer
      @model = model
      prepare_model(peft_config)
      @train_dataset = prepared(train_dataset, 'train')
      @eval_dataset = prepared(eval_dataset, 'eval') if eval_dataset
      @callbacks = callbacks.dup
      @metrics = Metrics.new
      reset_state
    end

    # Trenuje model. resume_from_checkpoint: katalog zapisany przez save_checkpoint.
    def train(resume_from_checkpoint: nil)
      reset_state
      @optimization = Optimization.new(model, args, total_steps)
      restore(resume_from_checkpoint) if resume_from_checkpoint
      notify(:on_train_begin)
      losses = run_epochs
      finish(losses)
      TrainOutput.new(global_step, losses.empty? ? 0.0 : losses.sum / losses.length)
    end

    # Liczy stratę i miary bez zmiany modelu. Domyślnie używa eval_dataset z konstruktora.
    def evaluate(dataset = nil)
      dataset = dataset ? prepared(dataset, 'eval') : eval_dataset
      raise ConfigurationError, 'evaluate requires an eval dataset' unless dataset

      was_training = training?
      pending = @metrics
      @metrics = Metrics.new
      entry = { eval_loss: evaluation_loss(dataset), **metrics.flush(prefix: 'eval_') }
      log(entry)
      entry
    ensure
      @metrics = pending if pending
      training_mode(was_training) if pending
    end

    # Zapisuje wagi, optymalizator i liczniki w podkatalogu checkpoint-N. Zwraca jego ścieżkę.
    def save_checkpoint
      raise 'save_checkpoint requires a started training' unless @optimization

      directory = File.join(args.output_dir, "checkpoint-#{global_step}")
      Checkpoint.save(directory, model: model, optimizer: @optimization.optimizer, state: state)
      notify(:on_save, directory)
      directory
    end

    # Liczba kroków optymalizatora w całym treningu.
    def total_steps
      args.max_steps || (args.num_train_epochs * steps_per_epoch).ceil
    end

    # Czy trwa krok treningowy (a nie ewaluacja)?
    def training?
      model.is_training
    end

    private

    def reset_state
      @global_step = 0
      @total_tokens = 0
      @log_history = []
      metrics.flush
    end

    def state
      { global_step: global_step, total_tokens: @total_tokens, log_history: log_history }
    end

    def restore(directory)
      saved = Checkpoint.load(directory, model: model, optimizer: @optimization.optimizer)
      @global_step, @total_tokens, @log_history = saved.values_at(:global_step, :total_tokens, :log_history)
    end

    def prepared(dataset, name)
      dataset = prepare_dataset(Dataset.wrap(dataset))
      raise ConfigurationError, "The #{name} dataset has no usable examples" if dataset.empty?

      dataset
    end

    def steps_per_epoch
      batches = train_dataset.size.fdiv(args.per_device_train_batch_size).ceil
      batches.fdiv(args.gradient_accumulation_steps).ceil
    end

    # Loguje kroki od ostatniego wpisu.
    def finish(losses)
      unlogged = global_step % args.logging_steps
      log_training(losses.last(unlogged)) if unlogged.positive?
      notify(:on_train_end)
    end

    # Pomija kroki wykonane przed wznowieniem, zachowując kolejność danych.
    def run_epochs
      training_mode(true)
      losses = []
      (global_step / steps_per_epoch).step do |epoch|
        break if global_step >= total_steps

        epoch_steps(epoch).drop(global_step % steps_per_epoch).each do |batches|
          break if global_step >= total_steps

          losses << training_step(batches)
          after_step(losses)
        end
      end
      losses
    end

    # Partie epoki pogrupowane po gradient_accumulation_steps.
    def epoch_steps(epoch)
      row_order(epoch).each_slice(args.per_device_train_batch_size).each_slice(args.gradient_accumulation_steps).to_a
    end

    def row_order(epoch)
      (0...train_dataset.size).to_a.shuffle(random: Random.new(args.seed + epoch))
    end

    # Jeden krok optymalizatora. Zwraca stratę.
    def training_step(batches)
      inputs = batches.map { |indices| batch(train_dataset, indices) }
      items = count_items(inputs)
      loss, norm = @optimization.step(global_step) do
        inputs.sum { |batch_inputs| backward(batch_inputs, items, inputs.length) }
      end
      metrics.set(grad_norm: norm) if norm
      @global_step += 1
      loss
    end

    # Strata policzona względem items sumuje się sama, pozostałe są średnimi partii.
    def backward(inputs, items, accumulation)
      loss = compute_loss(inputs, items)
      loss /= accumulation unless items
      loss.backward
      loss.item.tap { TensorUtils.release_memory }
    end

    # Mianownik straty wspólny dla wszystkich partii kroku albo nil.
    def count_items(_inputs)
      nil
    end

    def batch(dataset, indices)
      collate(indices.map { |index| dataset[index] }).transform_values { |tensor| tensor.to(device: args.device) }
    end

    def after_step(losses)
      notify(:on_step_end)
      log_training(losses.last(args.logging_steps)) if due?(args.logging_steps)
      evaluate if eval_dataset && due?(args.eval_steps)
      save_checkpoint if due?(args.save_steps)
    end

    def due?(interval)
      interval && (global_step % interval).zero?
    end

    def log_training(losses)
      return if losses.empty?

      log({ loss: losses.sum / losses.length, learning_rate: @optimization.learning_rate,
            epoch: global_step.fdiv(steps_per_epoch), **metrics.flush })
    end

    def log(entry)
      log_history << entry.merge(step: global_step)
      notify(:on_log, log_history.last)
    end

    def notify(event, *arguments)
      callbacks.each { |callback| callback.public_send(event, self, *arguments) }
    end

    def evaluation_batches(dataset)
      (0...dataset.size).each_slice(args.per_device_eval_batch_size)
    end

    # Średnia strat partii ważona liczbą przykładów.
    def evaluation_loss(dataset)
      model.eval
      total = 0.0
      Torch::NoGradGuard.new do
        evaluation_batches(dataset).each do |indices|
          total += compute_loss(batch(dataset, indices), nil).item * indices.length
          TensorUtils.release_memory
        end
      end
      total / dataset.size
    end

    # Zlicza tokeny treningu i zapisuje ich sumę w miarach.
    def track_tokens(count)
      @total_tokens += count if training?
      metrics.set(num_tokens: @total_tokens)
    end
  end
end
