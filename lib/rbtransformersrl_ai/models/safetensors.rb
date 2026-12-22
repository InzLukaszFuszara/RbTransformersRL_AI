# frozen_string_literal: true

require 'json'
require 'rbtorch_ai/bytes'

module RbTransformersRLAI
  # Pliki safetensors: długość nagłówka (8 bajtów), nagłówek JSON i surowe dane tensorów.
  #
  #   Safetensors.save('wagi.safetensors', { 'a' => tensor })
  #   Safetensors.load('wagi.safetensors')['a']
  module Safetensors
    # Uszkodzony albo nieobsługiwany plik.
    class FormatError < StandardError; end

    TYPES = {
      'BOOL' => :bool, 'U8' => :uint8, 'I8' => :int8, 'I16' => :int16, 'I32' => :int32, 'I64' => :int64,
      'F16' => :float16, 'BF16' => :bfloat16, 'F32' => :float32, 'F64' => :float64
    }.freeze
    METADATA = '__metadata__'

    # Odczyt pojedynczych tensorów bez wczytywania całego pliku.
    class Reader
      MAX_HEADER = 100_000_000

      # Dodatkowe napisy z nagłówka.
      attr_reader :metadata

      def initialize(path)
        @path = path.to_s
        File.open(@path, 'rb') { |file| read_header(file) }
        @metadata = @entries.delete(METADATA) || {}
      end

      def names
        @entries.keys
      end

      # Zwraca tensor na CPU w typie zapisanym w pliku.
      def tensor(name)
        entry = @entries.fetch(name) { raise KeyError, "No tensor #{name.inspect} in #{@path}" }
        type = TYPES.fetch(entry['dtype']) { invalid("unsupported dtype #{entry['dtype']} of #{name}") }
        first, last = entry['data_offsets']
        invalid("wrong offsets of #{name}") unless first.between?(0, last) && @start + last <= File.size(@path)
        build(name, File.binread(@path, last - first, @start + first), entry['shape'], type)
      end

      private

      def build(name, data, shape, type)
        Torch.from_bytes(data || ''.b, shape, type)
      rescue RuntimeError, ArgumentError
        invalid("data of #{name} does not match its shape")
      end

      def read_header(file)
        length = file.read(8)&.unpack1('Q<')
        invalid('wrong header length') unless length && length <= [MAX_HEADER, file.size - 8].min
        @entries = JSON.parse(file.read(length).force_encoding(Encoding::UTF_8))
        @start = 8 + length
      rescue JSON::ParserError
        invalid('header is not JSON')
      end

      def invalid(reason)
        raise FormatError, "Invalid safetensors file #{@path}: #{reason}"
      end
    end

    module_function

    # Wczytuje wszystkie tensory pliku jako Hash nazwa => tensor.
    def load(path)
      reader = Reader.new(path)
      reader.names.to_h { |name| [name, reader.tensor(name)] }
    end

    # Zapisuje Hash nazwa => tensor. metadata: Hash napisów.
    def save(path, tensors, metadata: { 'format' => 'pt' })
      # Najszersze typy jako pierwsze, aby każdy tensor był wyrównany do rozmiaru elementu.
      ordered = tensors.sort_by { |name, tensor| [-tensor.element_size, name] }
      header = JSON.generate({ METADATA => metadata, **describe(ordered) })
      header += ' ' * (-header.bytesize % 8)
      File.open(path, 'wb') do |file|
        file.write([header.bytesize].pack('Q<'), header)
        ordered.map(&:last).each { |tensor| file.write(tensor.detach.to(device: 'cpu').contiguous.to_bytes) }
      end
    end

    # Rozmiar danych tensora w bajtach.
    def byte_size(tensor)
      tensor.numel * tensor.element_size
    end

    def describe(tensors)
      position = 0
      tensors.to_h do |name, tensor|
        type = TYPES.key(tensor.dtype) || raise(ArgumentError, "Cannot save #{name} of type #{tensor.dtype}")
        first = position
        position += byte_size(tensor)
        [name, { dtype: type, shape: tensor.sizes, data_offsets: [first, position] }]
      end
    end
    private_class_method :describe
  end
end
