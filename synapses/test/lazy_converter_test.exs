defmodule LazyConverterTest do
  use ExUnit.Case
  import LazyConverter

  test "singleton" do
    a = 3 |> singleton() |> Enum.at(0)
    b = "3" |> singleton() |> Enum.at(0)
    c = ~c"3" |> singleton() |> Enum.at(0)

    assert a == 3
    assert b == "3"
    assert c == ~c"3"
  end

  test "uncons" do
    {:ok, {a, tl1}} = uncons(infinite_stream())
    {:ok, {b, _}} = uncons(tl1)
    {:ok, {c, tl2}} = uncons(singleton(0))
    {:error, nil} = empty_stream() |> uncons()

    assert a == 0
    assert b == 1
    assert c == 0
    assert Enum.empty?(tl2)
  end

  test "stream_to_yielder" do
    infinite_yielder = infinite_stream() |> stream_to_yielder()
    singleton_yielder = infinite_stream() |> Stream.take(1) |> stream_to_yielder()
    empty_yielder = empty_stream() |> stream_to_yielder()

    {:next, a, tl1} = :gleam@yielder.step(infinite_yielder)
    {:next, b, _} = :gleam@yielder.step(tl1)
    {:next, c, _} = :gleam@yielder.step(singleton_yielder)
    :done = :gleam@yielder.step(empty_yielder)

    assert a == 0
    assert b == 1
    assert c == 0
  end
end
