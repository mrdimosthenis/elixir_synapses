defmodule SynapsesTest do
  use ExUnit.Case
  alias Synapses.{ActivationFunction, DataPreprocessor, NeuralNetwork, Statistics}

  doctest Synapses.ActivationFunction
  doctest Synapses.NeuralNetwork
  doctest Synapses.DataPreprocessor
  doctest Synapses.Statistics

  defp assert_close(actual, expected, delta \\ 1.0e-12) do
    assert length(actual) == length(expected)

    actual
    |> Enum.zip(expected)
    |> Enum.each(fn {a, e} -> assert_in_delta(a, e, delta) end)
  end

  test "activation functions" do
    assert is_atom(ActivationFunction.sigmoid())
    assert is_atom(ActivationFunction.identity())
    assert is_atom(ActivationFunction.tanh())
    assert is_atom(ActivationFunction.leakyReLU())
  end

  test "seeded neural networks are deterministic and support parallel operations" do
    layers = [2, 3, 1]
    input_values = [0.2, 0.6]
    expected_output = [0.9]

    network = NeuralNetwork.initWithSeed(1000, layers)
    prediction = NeuralNetwork.prediction(network, input_values)

    assert length(prediction) == 1
    assert_close(NeuralNetwork.parPrediction(network, input_values), prediction)
    assert length(NeuralNetwork.errors(network, input_values, expected_output)) == 2
    assert NeuralNetwork.errors(network, input_values, prediction) == [0.0, 0.0]

    fitted = NeuralNetwork.fit(network, 0.1, input_values, expected_output)
    par_fitted = NeuralNetwork.parFit(network, 0.1, input_values, expected_output)

    assert_close(
      NeuralNetwork.prediction(fitted, input_values),
      NeuralNetwork.prediction(par_fitted, input_values)
    )

    json = NeuralNetwork.toJson(network)
    assert NeuralNetwork.ofJson(json) |> NeuralNetwork.toJson() == json
    assert NeuralNetwork.toSvg(network) =~ "<svg"
  end

  test "customized neural networks" do
    network =
      NeuralNetwork.customizedInit(
        [2, 1],
        fn _layer_index -> ActivationFunction.identity() end,
        fn _layer_index -> 0.5 end
      )

    assert_close(NeuralNetwork.prediction(network, [1.0, 2.0]), [0.5 * (1.0 + 1.0 + 2.0)])
  end

  test "data preprocessor encodes, decodes, and round-trips JSON" do
    setosa = %{"petal_length" => "1.5", "species" => "setosa"}
    versicolor = %{"petal_length" => "3.8", "species" => "versicolor"}
    dataset = [setosa, versicolor]

    preprocessor =
      DataPreprocessor.init(
        [{"species", true}, {"petal_length", false}],
        dataset
      )

    assert_close(
      DataPreprocessor.encodedDatapoint(preprocessor, setosa),
      [0.0, 1.0, 0.0]
    )

    assert_close(
      DataPreprocessor.encodedDatapoint(preprocessor, versicolor),
      [1.0, 0.0, 1.0]
    )

    assert DataPreprocessor.decodedDatapoint(preprocessor, [0.0, 1.0, 0.0]) == setosa

    json = DataPreprocessor.toJson(preprocessor)
    assert json |> DataPreprocessor.ofJson() |> DataPreprocessor.toJson() == json
  end

  test "statistics" do
    rmse =
      Statistics.rootMeanSquareError(
        Stream.map(
          [
            {[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]},
            {[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]}
          ],
          & &1
        )
      )

    assert_in_delta(rmse, 0.7071067811865476, 1.0e-12)

    accuracy =
      Statistics.accuracy(
        Stream.map(
          [
            {[0.0, 0.0, 1.0], [0.0, 0.1, 0.9]},
            {[0.0, 1.0, 0.0], [0.8, 0.2, 0.0]},
            {[1.0, 0.0, 0.0], [0.7, 0.1, 0.2]},
            {[1.0, 0.0, 0.0], [0.3, 0.3, 0.4]},
            {[0.0, 0.0, 1.0], [0.2, 0.2, 0.6]}
          ],
          & &1
        )
      )

    assert accuracy == 0.6
  end
end
