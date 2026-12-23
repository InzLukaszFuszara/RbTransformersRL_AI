# frozen_string_literal: true

module RbTransformersRLAI
  # Klasa bazowa wywołań zwrotnych trenera. Nadpisz potrzebne metody.
  class Callback
    # Przed pierwszym krokiem treningu.
    def on_train_begin(trainer); end

    # Po ostatnim kroku treningu.
    def on_train_end(trainer); end

    # Po każdym kroku optymalizatora.
    def on_step_end(trainer); end

    # Po dopisaniu Hasha entry do trainer.log_history.
    def on_log(trainer, entry); end

    # Po zapisaniu punktu kontrolnego w katalogu directory.
    def on_save(trainer, directory); end
  end

  # Wypisuje wpisy dziennika w jednym wierszu.
  class PrintCallback < Callback
    def initialize(output = $stdout)
      super()
      @output = output
    end

    def on_log(_trainer, entry)
      @output.puts(entry.map do |name, value|
        "#{name}=#{value.is_a?(Float) ? format('%.4g', value) : value}"
      end.join(' '))
    end
  end

  # Co ref_model_sync_steps kroków miesza wagi modelu z modelem odniesienia:
  # ref = alpha * model + (1 - alpha) * ref.
  class SyncRefModelCallback < Callback
    def initialize(ref_model, alpha:, steps:)
      super()
      @ref_model = ref_model
      @alpha = alpha
      @steps = steps
    end

    def on_step_end(trainer)
      return unless (trainer.global_step % @steps).zero?

      Models.copy_parameters(trainer.model, @ref_model, weight: @alpha)
    end
  end
end
