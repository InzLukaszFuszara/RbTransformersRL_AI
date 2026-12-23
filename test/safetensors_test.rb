# frozen_string_literal: true

require_relative 'test_helper'

class SafetensorsTest < Minitest::Test
  include TestSupport

  def test_all_types_survive
    tensors = Safetensors::TYPES.values.to_h { |type| [type.to_s, T.tensor([[0, 1, 1], [1, 0, 1]]).to(dtype: type)] }
    in_file(tensors) do |path|
      loaded = Safetensors.load(path)
      assert_equal tensors.keys.sort, loaded.keys.sort
      loaded.each do |name, tensor|
        assert_equal name.to_sym, tensor.dtype
        assert_values [0, 1, 1, 1, 0, 1], tensor
      end
    end
  end

  def test_shapes_metadata_and_views
    tensors = { 'scalar' => T.tensor(3.5), 'empty' => T.ones([0, 2]), 'view' => T.tensor([[1.0, 2.0], [3.0, 4.0]]).t }
    in_file(tensors, metadata: { 'opis' => 'żółw' }) do |path|
      reader = Safetensors::Reader.new(path)
      assert_equal({ 'opis' => 'żółw' }, reader.metadata)
      assert_equal([[], [0, 2], [2, 2]], tensors.keys.map { |name| reader.tensor(name).sizes })
      assert_values [1, 3, 2, 4], reader.tensor('view')
      assert_raises(KeyError) { reader.tensor('missing') }
    end
  end

  def test_damaged_files_are_rejected
    entry = { dtype: 'F32', shape: [2], data_offsets: [0, 8] }
    data = [1.0, 2.0].pack('e*')
    assert_values [1, 2], read_raw(entry, data)
    [[entry.merge(dtype: 'F8_E4M3'), data], [entry.merge(shape: [3]), data], [entry, data[0, 4]],
     [entry.merge(data_offsets: [4, 0]), data], [entry.merge(data_offsets: [-8, 0]), data]].each do |wrong, bytes|
      assert_raises(Safetensors::FormatError, wrong) { read_raw(wrong, bytes) }
    end
    ['', 'abc', [100].pack('Q<'), "#{[3].pack('Q<')}{a}"].each do |content|
      assert_raises(Safetensors::FormatError) { read_bytes(content) }
    end
  end

  def test_unsupported_type_is_not_saved
    assert_raises(ArgumentError) { in_file({ 'a' => T.ones([1], dtype: :complex64) }) { flunk } }
  end

  private

  def in_file(tensors, **options)
    Dir.mktmpdir do |directory|
      path = File.join(directory, 'a.safetensors')
      Safetensors.save(path, tensors, **options)
      yield path
    end
  end

  def read_raw(entry, data)
    header = JSON.generate(a: entry)
    read_bytes([header.bytesize].pack('Q<') + header + data)
  end

  def read_bytes(content)
    Dir.mktmpdir do |directory|
      path = File.join(directory, 'a.safetensors')
      File.binwrite(path, content)
      Safetensors::Reader.new(path).tensor('a')
    end
  end
end
