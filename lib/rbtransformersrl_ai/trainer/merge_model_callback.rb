# frozen_string_literal: true

module RbTransformersRLAI
  # Łączy wagi uczonego modelu z drugim modelem o tej samej budowie i zapisuje wynik w podkatalogu merged ostatniego
  # punktu kontrolnego albo, z merge_at_every_checkpoint, każdego z nich.
  #
  #   MergeModelCallback.new(target: 'model-bazowy', method: :slerp, weight: 0.3)
  class MergeModelCallback < Callback
    # target: model albo jego katalog, weight: udział modelu target od 0 do 1, method: linear lub slerp.
    def initialize(target:, method: :linear, weight: 0.5, merge_at_every_checkpoint: false)
      super()
      @target = target
      @method = method
      @weight = weight
      @every_checkpoint = merge_at_every_checkpoint
    end

    def on_save(trainer, directory)
      merge(trainer.model, directory) if @every_checkpoint
    end

    def on_train_end(trainer)
      return if @every_checkpoint

      merge(trainer.model, File.join(trainer.args.output_dir, "checkpoint-#{trainer.global_step}"))
    end

    private

    def merge(model, directory)
      target = @target.is_a?(String) ? model.class.from_pretrained(@target) : @target
      Models.merge(model, target, weight: @weight, method: @method).save_pretrained(File.join(directory, 'merged'))
    end
  end
end
