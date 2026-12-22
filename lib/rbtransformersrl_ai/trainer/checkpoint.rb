# frozen_string_literal: true

require 'fileutils'
require 'json'

module RbTransformersRLAI
  # Zapis i odczyt stanu treningu: wagi, optymalizator i liczniki.
  module Checkpoint
    WEIGHTS = 'weights.pt'
    OPTIMIZER = 'optimizer.pt'
    STATE = 'trainer_state.json'

    module_function

    def save(directory, model:, optimizer:, state:)
      FileUtils.mkdir_p(directory)
      Torch.save(model, File.join(directory, WEIGHTS))
      Torch.save(optimizer, File.join(directory, OPTIMIZER))
      File.write(File.join(directory, STATE), JSON.pretty_generate(state))
    end

    # Wczytuje wagi i optymalizator do podanych obiektów i zwraca liczniki. Używaj tylko zaufanych plików.
    def load(directory, model:, optimizer:)
      Torch.load(model, File.join(directory, WEIGHTS))
      Torch.load(optimizer, File.join(directory, OPTIMIZER))
      JSON.parse(File.read(File.join(directory, STATE)), symbolize_names: true)
    end
  end
end
