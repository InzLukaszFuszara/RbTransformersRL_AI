# frozen_string_literal: true

require 'fileutils'
require 'tmpdir'

desc 'Dokumentacja HTML w katalogu doc'
task :rdoc do
  require 'rdoc'

  # RDoc nie zna metody option, więc czyta kopię, w której opcje są atrybutami z opisaną wartością domyślną.
  Dir.mktmpdir do |directory|
    FileUtils.cp_r(%w[lib README.md CHANGELOG.md ROADMAP.md docs], directory)
    Dir.glob(File.join(directory, 'lib/**/*.rb')).each do |file|
      source = File.read(file, encoding: 'UTF-8').gsub(/^( *)option :(\w+)(?:, (.*))?$/) do
        indent, name, default = Regexp.last_match.captures
        ['# ', "# Domyślnie: +#{(default || 'nil').delete_suffix('.freeze')}+", "attr_reader :#{name}"]
          .map { |line| "#{indent}#{line}\n" }.join
      end
      File.write(file, source)
    end
    output = File.expand_path('doc')
    Dir.chdir(directory) do
      RDoc::RDoc.new.document(['--quiet', '--force-output', '--main', 'README.md', '--title', 'RbTransformersRL_AI',
                               '--exclude', 'rbtransformersrl_ai/(jinja|math)/', '--output', output,
                               'lib', 'README.md', 'CHANGELOG.md', 'ROADMAP.md', 'docs'])
    end
  end
end
