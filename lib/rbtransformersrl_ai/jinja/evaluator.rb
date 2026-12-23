# frozen_string_literal: true

module RbTransformersRLAI
  module Jinja
    # Wykonuje drzewo szablonu. Dla węzła [:nazwa, ...] wywołuje metodę visit_nazwa.
    class Evaluator
      include Expressions

      # Wynik i przedziały [początek, koniec) tekstu z bloków generation.
      attr_reader :output, :spans

      def initialize(variables)
        @output = +''
        @buffer = @output
        @scope = Scope.new(nil, variables)
        @spans = []
      end

      def run(nodes)
        nodes.each { |node| visit(node) }
      end

      private

      def visit(node)
        send(:"visit_#{node.first}", *node.drop(1))
      end

      def visit_data(text)
        @buffer << text
      end

      def visit_print(expression)
        @buffer << Python.str(visit(expression))
      end

      def visit_if(condition, body, other)
        run(true?(condition) ? body : other)
      end

      def visit_for(targets, items, condition, body, other)
        items = Operators.each_item(visit(items))
        items = items.select { |item| in_scope { assign(targets, item) && true?(condition) } } if condition
        return run(other) if items.empty?

        catch(:break) do
          items.each_with_index do |item, index|
            catch(:continue) { in_scope { iterate(targets, items, index, item, body) } }
          end
        end
      end

      def iterate(targets, items, index, item, body)
        @scope['loop'] = Globals.loop_state(items, index)
        assign(targets, item)
        run(body)
      end

      def visit_break
        throw :break
      end

      def visit_continue
        throw :continue
      end

      def visit_set(names, value)
        assign(names, visit(value))
      end

      def visit_set_field(name, field, value)
        target = @scope.fetch(name)
        raise TemplateError, "#{name} is not a namespace" unless target.is_a?(Namespace)

        target.fields[field] = visit(value)
      end

      def visit_set_block(name, body, content)
        @captured = in_scope { capture { run(body) } }
        @scope[name] = visit(content)
      end

      def visit_captured
        @captured
      end

      def visit_macro(name, parameters, body)
        scope = @scope
        @scope[name] = Callable.new do |arguments, options|
          if arguments.length > parameters.length
            raise TemplateError, "macro #{name} takes #{parameters.length} arguments"
          end

          in_scope(scope) do
            parameters.zip(arguments).each_with_index do |((parameter, default), value), index|
              @scope[parameter] = index < arguments.length ? value : macro_option(parameter, default, options)
            end
            capture { run(body) }
          end
        end
      end

      def macro_option(name, default, options)
        options.fetch(name) { default ? visit(default) : Undefined.new(name) }
      end

      # Przedział liczony w całym wyniku, jak AssistantTracker w Transformers.
      def visit_generation(body)
        text = in_scope { capture { run(body) } }
        @spans << [@output.length, @output.length + text.length]
        @buffer << text
      end

      def assign(names, value)
        return @scope[names.first] = value if names.length == 1

        items = Operators.each_item(value)
        raise TemplateError, "cannot unpack #{items.length} values into #{names.length}" if items.length != names.length

        names.zip(items) { |name, item| @scope[name] = item }
        names
      end

      def in_scope(parent = @scope)
        previous = @scope
        @scope = Scope.new(parent)
        yield
      ensure
        @scope = previous
      end

      # Zwraca tekst wypisany przez blok zamiast dopisywać go do wyniku.
      def capture
        previous = @buffer
        @buffer = +''
        yield
        @buffer
      ensure
        @buffer = previous
      end
    end
  end
end
