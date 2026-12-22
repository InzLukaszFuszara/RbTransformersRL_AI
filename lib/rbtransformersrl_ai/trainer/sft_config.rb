# frozen_string_literal: true

module RbTransformersRLAI
  # Ustawienia SFTTrainer.
  class SFTConfig < TrainingConfig
    option :learning_rate, 2e-5
    # Kolumna z tekstem w zbiorze bez wiadomości.
    option :dataset_text_field, :text
    option :max_length, 1024
    # :keep_start albo :keep_end.
    option :truncation_mode, :keep_start
    option :shuffle_dataset, false
    # Łączenie krótkich przykładów w wiersze o długości max_length.
    option :packing, false
    # Czy pakować zbiór ewaluacji? Domyślnie tak jak treningowy.
    option :eval_packing
    option :packing_strategy, :bfd
    # Skleja całą partię w jeden wiersz bez uzupełnienia.
    option :padding_free, false
    # nil: strata tylko z odpowiedzi, gdy zbiór ma kolumny prompt i completion.
    option :completion_only_loss
    # Strata tylko z odpowiedzi asystenta w rozmowach.
    option :assistant_only_loss, false
    # :nll albo :dft (Dynamic Fine-Tuning).
    option :loss_type, :nll

    private

    def validate
      super
      @dataset_text_field = dataset_text_field.to_sym
      @truncation_mode = truncation_mode.to_sym
      @packing_strategy = packing_strategy.to_sym
      @loss_type = loss_type.to_sym
      require_positive(:max_length)
      require_one_of(:truncation_mode, %i[keep_start keep_end])
      require_one_of(:packing_strategy, Packing::STRATEGIES)
      require_one_of(:loss_type, %i[nll dft])
      raise ConfigurationError, 'packing requires max_length' if (packing || eval_packing) && max_length.nil?
    end
  end
end
