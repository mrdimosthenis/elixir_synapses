defmodule Synapses do
  @moduledoc """
  A neural networks library for Elixir.

  See the README for usage examples.
  """

  defmodule ActivationFunction do
    @moduledoc """
    The activation functions a neuron can have.
    """

    def sigmoid, do: :gleam_synapses@fun.sigmoid()
    def identity, do: :gleam_synapses@fun.identity()
    def tanh, do: :gleam_synapses@fun.tanh()
    def leakyReLU, do: :gleam_synapses@fun.leaky_re_lu()
  end

  defmodule NeuralNetwork do
    @moduledoc """
    Constructors and methods of neural networks.
    """

    def init(layers), do: :gleam_synapses@net.new(layers)

    def initWithSeed(seed, layers),
      do: :gleam_synapses@net.new_with_seed(layers, seed)

    def customizedInit(layers, activationF, weightInitF),
      do: :gleam_synapses@net.new_custom(layers, activationF, weightInitF)

    def prediction(network, inputValues),
      do: :gleam_synapses@net.predict(network, inputValues)

    def parPrediction(network, inputValues),
      do: :gleam_synapses@net.par_predict(network, inputValues)

    def errors(network, inputValues, expectedOutput, inParallel \\ false),
      do:
        :gleam_synapses@net.errors(
          network,
          inputValues,
          expectedOutput,
          inParallel
        )

    def fit(network, learningRate, inputValues, expectedOutput),
      do:
        :gleam_synapses@net.fit(
          network,
          learningRate,
          inputValues,
          expectedOutput
        )

    def parFit(network, learningRate, inputValues, expectedOutput),
      do:
        :gleam_synapses@net.par_fit(
          network,
          learningRate,
          inputValues,
          expectedOutput
        )

    def toJson(network), do: :gleam_synapses@net.to_json(network)

    def ofJson(json), do: :gleam_synapses@net.from_json(json)

    def toSvg(network), do: :gleam_synapses@net.to_svg(network)
  end

  defmodule DataPreprocessor do
    @moduledoc """
    Encoding and decoding of datapoints.
    """

    def init(keysWithDiscreteFlags, datapoints) do
      datapoints
      |> LazyConverter.stream_to_yielder()
      |> then(&:gleam_synapses@codec.new(keysWithDiscreteFlags, &1))
    end

    def encodedDatapoint(dataPreprocessor, datapoint),
      do: :gleam_synapses@codec.encode(dataPreprocessor, datapoint)

    def decodedDatapoint(dataPreprocessor, encodedValues),
      do: :gleam_synapses@codec.decode(dataPreprocessor, encodedValues)

    def toJson(dataPreprocessor),
      do: :gleam_synapses@codec.to_json(dataPreprocessor)

    def ofJson(json), do: :gleam_synapses@codec.from_json(json)
  end

  defmodule Statistics do
    @moduledoc """
    Evaluation metrics for neural networks.
    """

    def rootMeanSquareError(expectedValuesWithOutputValues) do
      expectedValuesWithOutputValues
      |> LazyConverter.stream_to_yielder()
      |> :gleam_synapses@stats.rmse()
    end

    def accuracy(expectedValuesWithOutputValues) do
      expectedValuesWithOutputValues
      |> LazyConverter.stream_to_yielder()
      |> :gleam_synapses@stats.score()
    end
  end
end
