# frozen_string_literal: true

module RbTransformersRLAI
  # Zamrożony model odniesienia trenera. Bez podanego modelu jest nim kopia modelu z chwili utworzenia trenera,
  # a przy LoRA ten sam model bez adaptera z peft_config lub z kopią adaptera, który model miał wcześniej.
  module ReferenceModel
    REFERENCE_ADAPTER = 'ref'

    # nil, gdy trener nie potrzebuje modelu odniesienia.
    attr_reader :ref_model

    private

    def prepare_reference(ref_model)
      raise ConfigurationError, 'model and ref_model must be different objects' if ref_model.equal?(model)
      raise ConfigurationError, 'sync_ref_model cannot be used with an adapter' if args.sync_ref_model && adapters?

      @ref_model = ref_model ? Models.freeze(ref_model) : default_reference
      @ref_model.to(args.device)
      return unless args.sync_ref_model

      callbacks << SyncRefModelCallback.new(@ref_model, alpha: args.ref_model_mixup_alpha,
                                                        steps: args.ref_model_sync_steps)
    end

    def default_reference
      return Models.create_reference_model(model) unless adapters?
      return Models::AdapterView.new(model, nil) if @new_adapter

      model.copy_adapter(Models::Adapters::DEFAULT, REFERENCE_ADAPTER)
      Models::AdapterView.new(model, REFERENCE_ADAPTER)
    end
  end

  # Opcja precompute_ref_log_probs: prawdopodobieństwa modelu odniesienia liczone raz, przed treningiem.
  # Trener definiuje reference_columns(inputs), czyli Hash nazwa kolumny => tensor z jedną wartością na wiersz.
  module PrecomputedReference
    # Jak w BaseTrainer; nowy zbiór wymaga zachowanego modelu odniesienia.
    def evaluate(dataset = nil)
      return super if dataset.nil? || !args.precompute_ref_log_probs

      super(with_reference_logps(prepared(dataset, 'eval'), args.per_device_eval_batch_size))
    end

    private

    def prepare_reference(ref_model)
      super
      return unless args.precompute_ref_log_probs

      @train_dataset = with_reference_logps(train_dataset, args.per_device_train_batch_size)
      @eval_dataset &&= with_reference_logps(eval_dataset, args.per_device_eval_batch_size)
    end

    def with_reference_logps(dataset, batch_size)
      rows = dataset.each_slice(args.precompute_ref_batch_size || batch_size).flat_map do |slice|
        columns = reference_columns(collate(slice).transform_values { |tensor| tensor.to(device: args.device) })
        columns = columns.transform_values { |values| TensorUtils.to_flat_a(values) }
        slice.each_with_index.map { |row, index| row.merge(columns.transform_values { |values| values[index] }) }
      end
      Dataset.new(rows)
    end
  end
end
