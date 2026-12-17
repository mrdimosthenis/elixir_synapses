defmodule StatisticsTest do
  use ExUnit.Case
  alias Synapses.{Statistics}

  def expectedWithOutputValues(),
    do:
      [
        {[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]},
        {[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]}
      ]
      |> Stream.map(fn x -> x end)

  def expectedWithPredictedValues() do
    [
      {[0.0, 0.0, 1.0], [0.0, 0.1, 0.9]},
      {[0.0, 1.0, 0.0], [0.8, 0.2, 0.0]},
      {[1.0, 0.0, 0.0], [0.7, 0.1, 0.2]},
      {[1.0, 0.0, 0.0], [0.3, 0.3, 0.4]},
      {[0.0, 0.0, 1.0], [0.2, 0.2, 0.6]}
    ]
    |> Stream.map(fn x -> x end)
  end

  test "root mean square error" do
    assert expectedWithOutputValues() |> Statistics.rootMeanSquareError() == 0.7071067811865476
  end

  test "accuracy" do
    assert expectedWithPredictedValues() |> Statistics.accuracy() == 0.6
  end
end
