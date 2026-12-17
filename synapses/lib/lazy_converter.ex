defmodule LazyConverter do
  @moduledoc false

  def infinite_stream(),
    do: Stream.iterate(0, &(&1 + 1))

  def empty_stream(),
    do:
      infinite_stream()
      |> Stream.take(0)

  def singleton(x) do
    [x]
    |> Stream.cycle()
    |> Stream.take(1)
  end

  def uncons(stream) do
    case Enum.take(stream, 1) do
      [] ->
        {:error, nil}

      [head] ->
        tail = Stream.drop(stream, 1)
        {:ok, {head, tail}}
    end
  end

  def stream_to_yielder(stream) do
    yield = fn acc ->
      case uncons(acc) do
        {:error, nil} ->
          :done

        {:ok, {head, tail}} ->
          {:next, head, tail}
      end
    end

    :gleam@yielder.unfold(stream, yield)
  end
end
