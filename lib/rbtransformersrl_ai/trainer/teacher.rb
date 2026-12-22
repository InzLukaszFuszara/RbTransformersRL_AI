# frozen_string_literal: true

module RbTransformersRLAI
  # Model nauczyciela i dywergencja między jego rozkładem a rozkładem ucznia.
  module Teacher
    attr_reader :teacher_model

    # Dywergencja każdej pozycji. beta: jak w DistillationConfig, argumenty to logarytmy prawdopodobieństw.
    def self.divergence(student, teacher, beta)
      return kl(teacher, student) if beta.zero?
      return kl(student, teacher) if beta == 1

      mixture = Torch.stack([student + ::Math.log(1 - beta), teacher + ::Math.log(beta)]).logsumexp([0])
      (kl(teacher, mixture) * beta) + (kl(student, mixture) * (1 - beta))
    end

    # KL(from || to) po słowniku.
    def self.kl(from, to)
      (from.exp * (from - to)).sum([-1])
    end
    private_class_method :kl

    private

    def prepare_teacher(teacher_model)
      raise ConfigurationError, 'model and teacher_model must be different objects' if teacher_model.equal?(model)

      sizes = [model, teacher_model].map { |source| source.config.vocab_size }
      raise ConfigurationError, "The student has vocab_size #{sizes.first} but the teacher has #{sizes.last}" \
        if sizes.uniq.length > 1

      @teacher_model = Models.freeze(teacher_model)
      @teacher_model.to(args.device)
    end

    # Suma dywergencji po tokenach z maski podzielona przez items. Blok zwraca logity modelu podanego jako argument,
    # po jednym wierszu na wartość maski.
    def distillation_loss(mask, items, temperature: 1.0)
      student = log_probs(yield(model), temperature)
      teacher = Torch::NoGradGuard.new { log_probs(yield(teacher_model), temperature) }
      mask = mask.to(dtype: student.scalar_type)
      record_entropy(student.detach, mask)
      (Teacher.divergence(student, teacher, args.beta) * mask).sum / [items || mask.sum.item, 1].max
    end

    def record_entropy(student, mask)
      metrics.add(entropy: TensorUtils.masked_mean((student.exp * student).sum([-1]).neg, mask))
    end

    def log_probs(logits, temperature)
      (TensorUtils.full_precision(logits) / temperature).log_softmax(-1)
    end
  end
end
