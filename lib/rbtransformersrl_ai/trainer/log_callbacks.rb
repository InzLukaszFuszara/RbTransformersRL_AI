# frozen_string_literal: true

require 'csv'
require 'fileutils'

module RbTransformersRLAI
  # Plik JSON Lines, do którego dopisuje się wiersze. NaN i nieskończoności zapisuje jako null.
  class JsonLines
    def initialize(path)
      @path = path
      FileUtils.mkdir_p(File.dirname(path))
    end

    def read
      return [] unless File.exist?(@path)

      File.foreach(@path, encoding: 'UTF-8').map { |line| JSON.parse(line, symbolize_names: true) }
    end

    def write(rows)
      File.write(@path, rows.map { |row| line(row) }.join)
    end

    def append(rows)
      File.write(@path, rows.map { |row| line(row) }.join, mode: 'a')
    end

    private

    def line(row)
      "#{JSON.generate(row.transform_values { |value| value.is_a?(Float) && !value.finite? ? nil : value })}\n"
    end
  end

  # Zapisuje dziennik treningu w pliku JSON Lines, po jednym wpisie w wierszu. Wznowiony trening zachowuje wcześniejsze
  # wpisy z punktu kontrolnego.
  class JsonlLogCallback < Callback
    # path: domyślnie log.jsonl w output_dir.
    def initialize(path = nil)
      super()
      @path = path
    end

    def on_train_begin(trainer)
      file(trainer).write(trainer.log_history)
    end

    def on_log(trainer, entry)
      file(trainer).append([entry])
    end

    private

    def file(trainer)
      @file ||= JsonLines.new(@path || File.join(trainer.args.output_dir, 'log.jsonl'))
    end
  end

  # Zapisuje dziennik treningu w pliku CSV. Nowa miara dodaje kolumnę, więc plik jest zapisywany od nowa przy każdym
  # wpisie.
  class CsvLogCallback < Callback
    # path: domyślnie log.csv w output_dir.
    def initialize(path = nil)
      super()
      @path = path
    end

    def on_train_begin(trainer)
      save(trainer) if trainer.log_history.any?
    end

    def on_log(trainer, _entry)
      save(trainer)
    end

    private

    def save(trainer)
      path = @path || File.join(trainer.args.output_dir, 'log.csv')
      FileUtils.mkdir_p(File.dirname(path))
      columns = [:step, *trainer.log_history.flat_map(&:keys)].uniq
      CSV.open(path, 'w') do |csv|
        csv << columns
        trainer.log_history.each { |entry| csv << entry.values_at(*columns) }
      end
    end
  end

  # Co freq kroków zapisuje odpowiedzi modelu na stałe prompty, żeby było widać postęp treningu.
  #
  #   LogCompletionsCallback.new(prompts: ['Ala ma'], freq: 50, max_new_tokens: 32)
  class LogCompletionsCallback < Callback
    # Wiersze { step:, prompt:, completion: } ze wszystkich pomiarów.
    attr_reader :table

    # prompts: teksty lub listy wiadomości. freq: domyślnie eval_steps trenera. path: domyślnie completions.jsonl
    # w output_dir. generation: opcje generate_batch, np. temperature.
    def initialize(prompts:, freq: nil, path: nil, max_new_tokens: 64, **generation)
      super()
      @prompts = prompts
      @freq = freq
      @path = path
      @generation = { max_new_tokens: max_new_tokens, **generation }
      @table = []
    end

    def on_train_begin(trainer)
      @file = JsonLines.new(@path || File.join(trainer.args.output_dir, 'completions.jsonl'))
      # Po wznowieniu zostają wiersze sprzed punktu kontrolnego.
      @table = @file.read.select { |row| row[:step] <= trainer.global_step && trainer.global_step.positive? }
      @file.write(@table)
    end

    def on_step_end(trainer)
      freq = @freq || trainer.args.eval_steps
      raise ConfigurationError, 'LogCompletionsCallback requires freq or eval_steps' unless freq
      return unless (trainer.global_step % freq).zero?

      completions = trainer.complete(@prompts, **@generation)
      rows = @prompts.zip(completions).map do |prompt, completion|
        { step: trainer.global_step, prompt: prompt, completion: completion }
      end
      @table.concat(rows)
      @file.append(rows)
    end
  end

  # Zapisuje odpowiedzi, na których uczy się trener, razem z nagrodami. Włącza go opcja log_completions.
  class RolloutLogCallback < Callback
    # count: liczba wypisywanych odpowiedzi, nil oznacza wszystkie.
    def initialize(count = nil, output: $stdout)
      super()
      @count = count
      @output = output
    end

    def on_log(trainer, entry)
      rows = trainer.completions
      # Wpis ewaluacji nie ma nowych odpowiedzi treningu.
      return if rows.nil? || entry.key?(:eval_loss)

      JsonLines.new(File.join(trainer.args.output_dir, 'completions.jsonl'))
               .append(rows.map { |row| { step: trainer.global_step, **row } })
      rows.first(@count || rows.length).each do |row|
        @output.puts("[#{trainer.global_step}] #{row.map { |name, value| "#{name}: #{value}" }.join(' | ')}")
      end
    end
  end
end
