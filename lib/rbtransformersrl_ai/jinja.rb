# frozen_string_literal: true

module RbTransformersRLAI
  # Interpreter szablonów Jinja w zakresie potrzebnym szablonom rozmów z Hugging Face. Nie wykonuje kodu Ruby:
  # szablon ma dostęp tylko do przekazanych wartości oraz filtrów, testów i metod z list tego modułu.
  #
  #   Jinja::Template.new('Cześć {{ name|upper }}!').render('name' => 'Ola').text # => "Cześć OLA!"
  #
  # Obsługuje if, for, set, macro, break, continue i generation, z trim_blocks i lstrip_blocks jak Transformers.
  module Jinja
    # Błąd składni albo wykonania szablonu, także zgłoszony przez raise_exception.
    class TemplateError < StandardError; end
  end
end

require_relative 'jinja/values'
require_relative 'jinja/python'
require_relative 'jinja/lexer'
require_relative 'jinja/expression_parser'
require_relative 'jinja/parser'
require_relative 'jinja/methods'
require_relative 'jinja/filters'
require_relative 'jinja/tests'
require_relative 'jinja/operators'
require_relative 'jinja/expressions'
require_relative 'jinja/evaluator'
require_relative 'jinja/globals'
require_relative 'jinja/template'
