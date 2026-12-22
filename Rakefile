# frozen_string_literal: true

require 'bundler/gem_tasks'
require 'rake/testtask'
require 'rubocop/rake_task'

Rake::TestTask.new(:test) do |task|
  task.libs << 'test'
  task.warning = false
  task.pattern = 'test/**/*_test.rb'
end

RuboCop::RakeTask.new

task default: %i[rubocop test]
