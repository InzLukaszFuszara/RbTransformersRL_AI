# frozen_string_literal: true

require_relative 'test_helper'
require 'open3'

# Uruchamia kod z samouczków.
class TutorialTest < Minitest::Test
  ROOT = File.expand_path('..', __dir__)

  { 'samouczek.md' => 'Paryż', 'tutorial.md' => 'Paris' }.each do |file, answer|
    define_method(:"test_#{file.delete_suffix('.md')}") do
      code = File.read(File.join(ROOT, 'docs', file)).scan(/^```ruby\n(.*?)^```/m).join("\n")
      Dir.mktmpdir do |directory|
        output, status = Open3.capture2e(RbConfig.ruby, '-I', File.join(ROOT, 'lib'), '-', stdin_data: code,
                                                                                           chdir: directory)
        assert_predicate status, :success?, output
        lines = output.lines.map(&:strip)
        assert_includes lines, answer
        margin, *rewards = lines.grep(/\A[-\d.]+\z|\A(nagroda|reward): /).map { |line| line[/-?[\d.]+/].to_f }
        assert_predicate margin, :positive?
        assert_operator rewards.last, :>, rewards.first
        assert_equal 'README.md, config.json, model.safetensors', lines.last
      end
    end
  end
end
