# frozen_string_literal: true

require 'fileutils'

module RbTransformersRLAI
  module Models
    # Wagi modelu w katalogu Hugging Face: model.safetensors albo części opisane w pliku indeksu.
    module WeightFiles
      SINGLE = 'model.safetensors'
      INDEX = 'model.safetensors.index.json'
      # Pliki wag, które zapis zastępuje, w tym model.pt z wersji gema do 0.3.0.
      STALE = /\Amodel(-\d{5}-of-\d{5})?\.(safetensors(\.index\.json)?|pt)\z/

      module_function

      # Zwraca pary [nazwa, tensor] jako enumerator czytający po jednym tensorze.
      def each(directory, &)
        return enum_for(:each, directory) unless block_given?

        files(directory).each do |file|
          reader = Safetensors::Reader.new(file)
          reader.names.each { |name| yield name, reader.tensor(name) }
        end
      end

      # Zapisuje wagi w plikach nie większych niż max_shard_size bajtów (poza tensorami, które same są większe).
      def save(directory, tensors, max_shard_size:)
        FileUtils.mkdir_p(directory)
        Dir.children(directory).grep(STALE) { |name| File.delete(File.join(directory, name)) }
        shards = split(tensors, max_shard_size)
        return Safetensors.save(File.join(directory, SINGLE), tensors) if shards.length == 1

        names = shards.each_index.map { |index| shard_name(index + 1, shards.length) }
        names.zip(shards) { |name, shard| Safetensors.save(File.join(directory, name), shard) }
        write_index(directory, names.zip(shards))
      end

      def files(directory)
        single = File.join(directory, SINGLE)
        return [single] if File.file?(single)

        index = File.join(directory, INDEX)
        raise ArgumentError, "No #{SINGLE} or #{INDEX} in #{directory}" unless File.file?(index)

        JSON.parse(File.read(index, encoding: 'UTF-8')).fetch('weight_map').values.uniq.map do |name|
          raise Safetensors::FormatError, "Wrong file name #{name.inspect} in #{index}" if File.basename(name) != name

          File.join(directory, name)
        end
      end

      def split(tensors, limit)
        size = 0
        slices = tensors.to_a.slice_when do |(_, tensor), (_, following)|
          size += Safetensors.byte_size(tensor)
          full = size + Safetensors.byte_size(following) > limit
          size = 0 if full
          full
        end
        slices.map(&:to_h)
      end

      def shard_name(number, count)
        "model-#{number.to_s.rjust(5, '0')}-of-#{count.to_s.rjust(5, '0')}.safetensors"
      end

      def write_index(directory, shards)
        total = shards.sum { |_, shard| shard.each_value.sum { |tensor| Safetensors.byte_size(tensor) } }
        map = shards.flat_map { |name, shard| shard.keys.map { |key| [key, name] } }.sort.to_h
        File.write(File.join(directory, INDEX),
                   JSON.pretty_generate(metadata: { total_size: total }, weight_map: map))
      end
      private_class_method :files, :split, :shard_name, :write_index
    end
  end
end
