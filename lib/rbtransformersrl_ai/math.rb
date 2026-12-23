# frozen_string_literal: true

require_relative 'math/nodes'
require_relative 'math/normalizer'
require_relative 'math/patterns'
require_relative 'math/extractor'
require_relative 'math/lexer'
require_relative 'math/variants'
require_relative 'math/groups'
require_relative 'math/atoms'
require_relative 'math/parser'
require_relative 'math/functions'
require_relative 'math/evaluator'
require_relative 'math/regions'
require_relative 'math/comparison'

module RbTransformersRLAI
  # Porównuje odpowiedź matematyczną z rozwiązaniem według reguł biblioteki math-verify używanej przez TRL.
  #
  #   gold = MathAnswer.parse_solution('$\frac{1}{3}$')
  #   MathAnswer.equal?(gold, MathAnswer.parse_answer('Wynik to \boxed{\frac{2}{6}}')) # true
  #
  # Zamiast upraszczać wyrażenia, liczy ich wartości: dokładnie dla liczb wymiernych, a ze zmiennymi w kilku punktach.
  # Całek, sum, granic i pochodnych nie rozumie: takie zapisy są równe tylko przy identycznym tekście.
  module MathAnswer
    # value: wyrażenie albo nil, gdy tekstu nie udało się zrozumieć; text: znaleziony zapis.
    Parsed = Struct.new(:value, :text)

    module_function

    # Szuka wyniku w rozwiązaniu wzorcowym: w LaTeX albo jako zwykłej liczby. nil, gdy go nie ma.
    def parse_solution(text)
      Extractor.new(solution: true).call(text)
    end

    # Szuka wyniku w odpowiedzi modelu: w \boxed{} albo w LaTeX po słowie "answer". nil, gdy go nie ma.
    def parse_answer(text)
      Extractor.new(solution: false).call(text)
    end

    # gold i answer: wyniki parse_solution i parse_answer.
    def equal?(gold, answer)
      return false unless gold && answer
      return gold.text.strip == answer.text.strip if gold.value.nil? && answer.value.nil?
      return false if gold.value.nil? || answer.value.nil?

      Comparison.equal?(gold.value, answer.value)
    end
  end
end
