# frozen_string_literal: true

module RbTransformersRLAI
  # Strata GRPO dla jednej partii odpowiedzi.
  class GRPOLosses
    # Tensory [partia, długość odpowiedzi], poza advantages [partia, 1]. old_logps to prawdopodobieństwa z chwili
    # generowania, sampling_logps z zewnętrznego generatora, a ref_logps modelu odniesienia (oba mogą być nil).
    Batch = Struct.new(:logps, :old_logps, :sampling_logps, :ref_logps, :advantages, :entropies, :mask,
                       keyword_init: true)
    CLIPPED = %i[grpo bnpo dr_grpo dapo luspo].freeze

    # args: GRPOConfig.
    def initialize(args)
      @args = args
    end

    # Zwraca stratę bez podziału na akumulowane partie i Hash miar. num_items: liczba tokenów przypadająca na jedną
    # partię, mianownik strat dapo, cispo i vespo.
    def call(batch, num_items)
      metrics = {}
      log_ratio = batch.logps - batch.old_logps
      token_loss = policy_loss(batch, log_ratio, metrics)
      token_loss *= selection(batch)
      token_loss += kl(batch, log_ratio, metrics) * @args.beta unless @args.beta.zero?
      metrics[:entropy] = masked_mean(batch.entropies.detach, batch.mask)
      [reduce(token_loss, batch.mask, num_items), metrics]
    end

    # Tokeny, na które działa premia za entropię.
    def active_mask(batch)
      @args.top_entropy_quantile < 1.0 ? batch.mask * entropy_mask(batch) : batch.mask
    end

    private

    # Iloczyn masek opcji off_policy_mask_threshold i top_entropy_quantile.
    def selection(batch)
      masks = []
      masks << off_policy_mask(batch) if @args.off_policy_mask_threshold
      masks << entropy_mask(batch) if @args.top_entropy_quantile < 1.0
      masks.reduce(1.0) { |product, mask| mask * product }
    end

    def policy_loss(batch, log_ratio, metrics)
      ratio = importance(log_ratio, batch.mask).exp
      case @args.loss_type
      when *CLIPPED then clipped(batch, ratio, metrics)
      when :cispo then cispo(batch, ratio, metrics)
      when :sapo then sapo(batch, ratio)
      when :vespo then vespo(batch, log_ratio, metrics)
      end
    end

    # Logarytm ilorazu prawdopodobieństw dla tokenu albo średni dla całej odpowiedzi.
    def importance(log_ratio, mask)
      return log_ratio if @args.importance_sampling_level == :token

      (log_ratio * mask).sum([-1], true) / mask.sum([-1], true).clamp(1)
    end

    def clipped(batch, ratio, metrics)
      low = 1 - @args.epsilon
      high = 1 + @args.epsilon_high
      bounded = ratio.clamp(low, high)
      ratio = ratio.clamp(nil, @args.delta) if @args.delta
      record_clipping(*clipped_tokens(ratio.detach, batch.advantages, low, high), batch.mask, metrics)
      Torch.min(ratio * batch.advantages, bounded * batch.advantages).neg
    end

    def clipped_tokens(ratio, advantages, low, high)
      [ratio.lt(low) & advantages.lt(0), ratio.gt(high) & advantages.gt(0)].map { |tokens| tokens.to(dtype: :float32) }
    end

    def record_clipping(below, above, mask, metrics)
      { low_mean: below, high_mean: above, region_mean: below + above }.each do |name, clipped|
        metrics[:"clip_ratio/#{name}"] = masked_mean(clipped, mask)
      end
      metrics.update('clip_ratio/low_min': sequence_means(below, mask).min,
                     'clip_ratio/high_max': sequence_means(above, mask).max)
    end

    def cispo(batch, ratio, metrics)
      above = ratio.gt(@args.epsilon_high) & batch.advantages.gt(0)
      metrics[:cispo_clip_ratio] = masked_mean(above.to(dtype: :float32), batch.mask)
      ratio.clamp(nil, @args.epsilon_high).detach.neg * batch.advantages * batch.logps
    end

    def sapo(batch, ratio)
      temperatures = by_sign(batch.advantages.gt(0), @args.sapo_temperature_pos, @args.sapo_temperature_neg)
      ((ratio - 1) * temperatures).sigmoid * 4 / temperatures * batch.advantages.neg
    end

    def vespo(batch, log_ratio, metrics)
      weights = gamma_weights(batch, log_ratio.detach)
      metrics[:'vespo/phi_seq_mean'] = masked_mean(weights, batch.mask)
      weights.neg * batch.advantages * batch.logps * batch.mask
    end

    # phi(w) = e^lambda * w^k * e^(-lambda * w), gdzie w to iloraz prawdopodobieństw całej odpowiedzi.
    def gamma_weights(batch, log_ratio)
      log_weight = (log_ratio.clamp(-20, 20) * batch.mask).sum([-1], true).clamp(Math.log(1e-8), 20)
      power, rate = gamma_shape(batch.advantages.ge(0))
      (rate + (power * log_weight) - (rate * log_weight.exp)).exp.nan_to_num(0.0, 0.0, 0.0)
    end

    def gamma_shape(positive)
      [by_sign(positive, @args.vespo_k_pos, @args.vespo_k_neg),
       by_sign(positive, @args.vespo_lambda_pos, @args.vespo_lambda_neg).clamp(1e-4)]
    end

    def by_sign(positive, first, second)
      positive.to(dtype: :float32).mul(first - second) + second
    end

    # Zostawia odpowiedzi z nieujemną przewagą i te, których prawdopodobieństwo zmieniło się nieznacznie.
    def off_policy_mask(batch)
      drift = ((batch.sampling_logps || batch.old_logps) - batch.logps.detach).nan_to_num(0.0) * batch.mask
      average = drift.sum([1], true) / batch.mask.sum([1], true).clamp(1)
      (batch.advantages.ge(0) | average.le(@args.off_policy_mask_threshold)).to(dtype: :float32)
    end

    def entropy_mask(batch)
      entropies = batch.entropies.detach
      kept = entropies.masked_select(batch.mask.ne(0))
      return Torch.zeros_like(batch.mask) if kept.numel.zero?

      threshold = kept.quantile(1 - @args.top_entropy_quantile).item
      ((entropies * batch.mask).ge(threshold) & batch.mask.ne(0)).to(dtype: :float32)
    end

    def kl(batch, log_ratio, metrics)
      difference = batch.ref_logps - batch.logps
      divergence = difference.exp - difference - 1
      divergence *= log_ratio.exp if @args.use_bias_correction_kl
      metrics[:kl] = masked_mean(divergence.detach, batch.mask)
      divergence
    end

    def reduce(token_loss, mask, num_items)
      sums = (token_loss * mask).sum([-1])
      case @args.loss_type
      when :grpo, :sapo then (sums / mask.sum([-1]).clamp(1)).mean
      when :bnpo then sums.sum / mask.sum.clamp(1)
      when :dr_grpo then sums.sum / (mask.size(0) * @args.max_completion_length)
      when :luspo then sums.mean
      else sums.sum / [num_items, 1].max
      end
    end

    # Wartość [partia, 1] jest jedną liczbą na odpowiedź.
    def masked_mean(values, mask)
      return values.mean.item if values.size(1) == 1

      (values * mask).sum.item / [mask.sum.item, 1].max
    end

    # Średnie kolejnych odpowiedzi; odpowiedzi bez tokenów są pominięte.
    def sequence_means(values, mask)
      return TensorUtils.to_flat_a(values) if values.size(1) == 1

      means = TensorUtils.to_flat_a((values * mask).sum([-1]) / mask.sum([-1])).reject(&:nan?)
      means.empty? ? [0.0] : means
    end
  end
end
