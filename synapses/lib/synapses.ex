defmodule Synapses do
  @moduledoc """
  A neural networks library for Elixir.

  Synapses provides feed-forward neural networks backed by the Gleam
  `gleam_synapses` engine. Networks can be created randomly, seeded for
  reproducible results, or with custom activation functions and weight
  initialisers. They can be trained on individual observations, serialized to
  portable JSON, drawn as SVG, and evaluated with regression and classification
  metrics.

  ## Modules

    * `Synapses.ActivationFunction` - activation functions for neurons.
    * `Synapses.NeuralNetwork` - create, train, query, serialize and draw networks.
    * `Synapses.DataPreprocessor` - encode and decode datapoints.
    * `Synapses.Statistics` - root-mean-square error and classification accuracy.

  ## Quick start

      alias Synapses.{DataPreprocessor, NeuralNetwork, Statistics}

      input_values = [1.0, 0.5625, 0.511111, 0.47619]
      expected_output = [0.0, 1.0, 0.0]

      network = NeuralNetwork.init([4, 6, 5, 3])
      prediction = NeuralNetwork.prediction(network, input_values)

  Networks are immutable. `NeuralNetwork.fit/4` returns a new network:

      trained =
        NeuralNetwork.fit(network, 0.5, input_values, expected_output)

  To train over a dataset, reduce over its observations:

      trained =
        Enum.reduce(dataset, network, fn {input_values, expected_output}, acc ->
          NeuralNetwork.fit(acc, 0.1, input_values, expected_output)
        end)

  See the README for installation, training, preprocessing, serialization and
  evaluation examples.
  """

  defmodule ActivationFunction do
    @moduledoc """
    Activation functions that a neuron can use.

    An activation function value is passed to
    `Synapses.NeuralNetwork.customizedInit/3`. The functions in this module
    return opaque values accepted by that constructor.

    ## Formulas

      * `sigmoid/0` - `1.0 / (1.0 + exp(-x))`
      * `identity/0` - `x`
      * `tanh/0` - `tanh(x)`
      * `leakyReLU/0` - `x` when `x >= 0.0`, otherwise `0.01 * x`
    """

    @typedoc "An opaque activation function value."
    @opaque t :: atom()

    @doc """
    Returns the sigmoid activation function.

    Sigmoid maps any real input to a value between `0.0` and `1.0`. It is the
    default activation function used by `Synapses.NeuralNetwork.init/1`.

    ## Examples

        iex> is_atom(Synapses.ActivationFunction.sigmoid())
        true
    """
    @spec sigmoid() :: t()
    def sigmoid, do: :gleam_synapses@fun.sigmoid()

    @doc """
    Returns the identity (linear) activation function.

    The output is equal to the input.

    ## Examples

        iex> is_atom(Synapses.ActivationFunction.identity())
        true
    """
    @spec identity() :: t()
    def identity, do: :gleam_synapses@fun.identity()

    @doc """
    Returns the hyperbolic tangent activation function.

    Tanh maps any real input to a value between `-1.0` and `1.0`.

    ## Examples

        iex> is_atom(Synapses.ActivationFunction.tanh())
        true
    """
    @spec tanh() :: t()
    def tanh, do: :gleam_synapses@fun.tanh()

    @doc """
    Returns the leaky ReLU activation function.

    Leaky ReLU returns `x` for non-negative inputs and `0.01 * x` for negative
    inputs.

    ## Examples

        iex> is_atom(Synapses.ActivationFunction.leakyReLU())
        true
    """
    @spec leakyReLU() :: t()
    def leakyReLU, do: :gleam_synapses@fun.leaky_re_lu()
  end

  defmodule NeuralNetwork do
    @moduledoc """
    Constructors and methods for neural networks.

    A network is an immutable, fully connected feed-forward neural network.
    The layer sizes are given as a list of positive integers from input to
    output, for example `[4, 6, 5, 3]` describes a network with a 4-node input
    layer, two hidden layers of 6 and 5 neurons, and a 3-node output layer.

    The input size of `prediction/2`, `parPrediction/2`, `errors/4`, `fit/4`
    and `parFit/4` must match the size of the input layer. The expected output
    size must match the size of the output layer.

    Training functions return a new network and never modify the input network.
    To train with multiple observations, reduce over the dataset:

        trained =
          Enum.reduce(dataset, network, fn {input_values, expected_output}, acc ->
            Synapses.NeuralNetwork.fit(acc, 0.1, input_values, expected_output)
          end)
    """

    @typedoc "A neural network."
    @type t :: term()

    @typedoc "The size of each layer, from input to output."
    @type layer_sizes :: [pos_integer()]

    @doc """
    Creates a randomly initialized neural network.

    `layers` is a list of positive integers describing the size of every layer,
    from the input layer to the output layer. Every neuron uses the sigmoid
    activation function and weights are initialized randomly.

    Use `initWithSeed/2` when reproducible results are needed and
    `customizedInit/3` to choose activation functions or weight initialization.

    ## Examples

        iex> network = Synapses.NeuralNetwork.init([2, 3, 1])
        iex> length(Synapses.NeuralNetwork.prediction(network, [0.2, 0.6]))
        1
    """
    @spec init(layer_sizes()) :: t()
    def init(layers), do: :gleam_synapses@net.new(layers)

    @doc """
    Creates a deterministic neural network using a seed.

    `seed` initializes the pseudorandom number generator. The same `seed` and
    `layers` always produce the same network. Note that `seed` is the first
    argument in the Elixir wrapper.

    ## Examples

        iex> network = Synapses.NeuralNetwork.initWithSeed(1000, [2, 3, 1])
        iex> prediction = Synapses.NeuralNetwork.prediction(network, [0.2, 0.6])
        iex> length(prediction)
        1
    """
    @spec initWithSeed(integer(), layer_sizes()) :: t()
    def initWithSeed(seed, layers),
      do: :gleam_synapses@net.new_with_seed(layers, seed)

    @doc """
    Creates a neural network with custom activation functions and weights.

    `activationF` receives the zero-based index of a layer and returns an
    activation function from `Synapses.ActivationFunction`. `weightInitF`
    receives the zero-based index of a layer and returns a weight for each
    synapse.

    ## Examples

        iex> activationF = fn
        ...>   index when rem(index, 2) == 0 -> Synapses.ActivationFunction.identity()
        ...>   _index -> Synapses.ActivationFunction.sigmoid()
        ...> end
        iex> weightInitF = fn _layer_index -> 0.5 end
        iex> network =
        ...>   Synapses.NeuralNetwork.customizedInit([2, 2, 1], activationF, weightInitF)
        iex> length(Synapses.NeuralNetwork.prediction(network, [1.0, 2.0]))
        1
    """
    @spec customizedInit(
            layer_sizes(),
            (integer() -> ActivationFunction.t()),
            (integer() -> float())
          ) :: t()
    def customizedInit(layers, activationF, weightInitF),
      do: :gleam_synapses@net.new_custom(layers, activationF, weightInitF)

    @doc """
    Makes a prediction for the given input values.

    `inputValues` must contain one float per input node. The returned list has
    one float per output node. Use `parPrediction/2` for parallel computation
    on networks with large layers.

    ## Examples

        iex> network = Synapses.NeuralNetwork.initWithSeed(1000, [2, 3, 1])
        iex> prediction = Synapses.NeuralNetwork.prediction(network, [0.2, 0.6])
        iex> length(prediction)
        1
    """
    @spec prediction(t(), [float()]) :: [float()]
    def prediction(network, inputValues),
      do: :gleam_synapses@net.predict(network, inputValues)

    @doc """
    Makes a prediction in parallel.

    This behaves like `prediction/2`, but distributes the computation across
    Erlang processes. It is useful for networks with huge layers; for small
    networks `prediction/2` is usually faster.

    ## Examples

        iex> network = Synapses.NeuralNetwork.initWithSeed(1000, [2, 3, 1])
        iex> first = Synapses.NeuralNetwork.prediction(network, [0.2, 0.6])
        iex> parallel = Synapses.NeuralNetwork.parPrediction(network, [0.2, 0.6])
        iex> length(parallel) == length(first)
        true
    """
    @spec parPrediction(t(), [float()]) :: [float()]
    def parPrediction(network, inputValues),
      do: :gleam_synapses@net.par_predict(network, inputValues)

    @doc """
    Returns the errors of the network for an observation.

    The errors are calculated by propagating the difference between the
    network output and `expectedOutput` backwards through the network without
    updating any weights. The returned list contains one error per input
    value. Pass `inParallel` as `true` for parallel computation.

    ## Examples

        iex> network = Synapses.NeuralNetwork.initWithSeed(1000, [2, 3, 1])
        iex> prediction = Synapses.NeuralNetwork.prediction(network, [0.2, 0.6])
        iex> Synapses.NeuralNetwork.errors(network, [0.2, 0.6], prediction)
        [0.0, 0.0]
    """
    @spec errors(t(), [float()], [float()], boolean()) :: [float()]
    def errors(network, inputValues, expectedOutput, inParallel \\ false),
      do:
        :gleam_synapses@net.errors(
          network,
          inputValues,
          expectedOutput,
          inParallel
        )

    @doc """
    Returns a network with weights adjusted to a single observation.

    `learningRate` controls how strongly the weights are adjusted.
    `inputValues` must match the input layer size and `expectedOutput` must
    match the output layer size. The original network is not modified.

    Reduce over a dataset to train with multiple observations. Use `parFit/4`
    for parallel computation on networks with large layers.

    ## Examples

        iex> network = Synapses.NeuralNetwork.initWithSeed(1000, [2, 3, 1])
        iex> trained = Synapses.NeuralNetwork.fit(network, 0.1, [0.2, 0.6], [0.9])
        iex> length(Synapses.NeuralNetwork.prediction(trained, [0.2, 0.6]))
        1
    """
    @spec fit(t(), float(), [float()], [float()]) :: t()
    def fit(network, learningRate, inputValues, expectedOutput),
      do:
        :gleam_synapses@net.fit(
          network,
          learningRate,
          inputValues,
          expectedOutput
        )

    @doc """
    Returns a network adjusted to a single observation in parallel.

    This behaves like `fit/4`, but performs the computation in parallel. It is
    useful for networks with huge layers; for small networks `fit/4` is usually
    faster. The original network is not modified.

    ## Examples

        iex> network = Synapses.NeuralNetwork.initWithSeed(1000, [2, 3, 1])
        iex> trained = Synapses.NeuralNetwork.parFit(network, 0.1, [0.2, 0.6], [0.9])
        iex> length(Synapses.NeuralNetwork.prediction(trained, [0.2, 0.6]))
        1
    """
    @spec parFit(t(), float(), [float()], [float()]) :: t()
    def parFit(network, learningRate, inputValues, expectedOutput),
      do:
        :gleam_synapses@net.par_fit(
          network,
          learningRate,
          inputValues,
          expectedOutput
        )

    @doc """
    Returns the JSON representation of the network.

    The JSON format is compatible with the other Synapses libraries. Use it to
    save a trained network to a file or database and restore it with
    `ofJson/1`.

    ## Examples

        iex> network = Synapses.NeuralNetwork.initWithSeed(1000, [2, 3, 1])
        iex> is_binary(Synapses.NeuralNetwork.toJson(network))
        true
    """
    @spec toJson(t()) :: String.t()
    def toJson(network), do: :gleam_synapses@net.to_json(network)

    @doc """
    Parses a neural network from its JSON representation.

    The JSON string must have been produced by `toJson/1` or by a compatible
    Synapses implementation. Invalid JSON raises an error.

    ## Examples

        iex> network = Synapses.NeuralNetwork.initWithSeed(1000, [2, 3, 1])
        iex> json = Synapses.NeuralNetwork.toJson(network)
        iex> recreated = Synapses.NeuralNetwork.ofJson(json)
        iex> Synapses.NeuralNetwork.toJson(recreated) == json
        true
    """
    @spec ofJson(String.t()) :: t()
    def ofJson(json), do: :gleam_synapses@net.from_json(json)

    @doc """
    Returns an SVG drawing of the network.

    The color of each neuron depends on its activation function: string
    (sigmoid), orange (identity), yellow (tanh), pink (leaky ReLU), brown
    (input) and black (bias). The opacity of each synapse depends on its
    weight: green for positive and palevioletred for negative weights.

    ## Examples

        iex> network = Synapses.NeuralNetwork.initWithSeed(1000, [2, 3, 1])
        iex> String.starts_with?(Synapses.NeuralNetwork.toSvg(network), "<svg")
        true
    """
    @spec toSvg(t()) :: String.t()
    def toSvg(network), do: :gleam_synapses@net.to_svg(network)
  end

  defmodule DataPreprocessor do
    @moduledoc """
    Encoding and decoding of datapoints.

    A data preprocessor is fitted on a dataset and transforms string-valued
    datapoints into lists of floats:

      * Discrete attributes are one-hot encoded.
      * Continuous attributes are min-max normalized to values between `0.0`
        and `1.0`.

    `init/2` consumes the dataset to discover the values of discrete attributes
    and the minimum and maximum of continuous attributes. Attribute order in
    the encoded datapoint follows the order of the attribute definitions passed
    to `init/2`. All datapoint keys must be present in every datapoint.

    The fitted preprocessor is immutable and can be serialized with `toJson/1`
    and restored with `ofJson/1`. The JSON format is compatible with the other
    Synapses libraries.
    """

    @typedoc "An attribute name and whether it is discrete (`true`) or continuous (`false`)."
    @type attribute :: {String.t(), boolean()}

    @typedoc "A datapoint mapping attribute names to string values."
    @type datapoint :: %{optional(String.t()) => String.t()}

    @typedoc "A fitted data preprocessor."
    @type t :: term()

    @doc """
    Creates a preprocessor by scanning a dataset.

    `keysWithDiscreteFlags` is a list of `{attribute_name, discrete?}` tuples.
    `datapoints` is any `Enumerable` (for example a list or a `Stream`) of maps
    from attribute names to string values. Continuous values must be parseable
    as numbers.

    The dataset is consumed once. Raises an error if a datapoint is missing an
    attribute or if a continuous value cannot be parsed.

    ## Examples

        iex> dataset = [
        ...>   %{"species" => "setosa", "petal_length" => "1.5"},
        ...>   %{"species" => "versicolor", "petal_length" => "3.8"}
        ...> ]
        iex> preprocessor =
        ...>   Synapses.DataPreprocessor.init(
        ...>     [{"species", true}, {"petal_length", false}],
        ...>     dataset
        ...>   )
        iex> length(Synapses.DataPreprocessor.encodedDatapoint(preprocessor, hd(dataset)))
        3
    """
    @spec init([attribute()], Enumerable.t()) :: t()
    def init(keysWithDiscreteFlags, datapoints) do
      datapoints
      |> LazyConverter.stream_to_yielder()
      |> then(&:gleam_synapses@codec.new(keysWithDiscreteFlags, &1))
    end

    @doc """
    Encodes a datapoint into a list of floats.

    Discrete attributes become one-hot encoded lists of `0.0` and `1.0` values.
    Continuous attributes become min-max normalized floats between `0.0` and
    `1.0`. The returned list follows the attribute order used by `init/2`.

    ## Examples

        iex> dataset = [
        ...>   %{"species" => "setosa", "petal_length" => "1.5"},
        ...>   %{"species" => "versicolor", "petal_length" => "3.8"}
        ...> ]
        iex> preprocessor =
        ...>   Synapses.DataPreprocessor.init(
        ...>     [{"species", true}, {"petal_length", false}],
        ...>     dataset
        ...>   )
        iex> encoded =
        ...>   Synapses.DataPreprocessor.encodedDatapoint(
        ...>     preprocessor,
        ...>     %{"species" => "setosa", "petal_length" => "1.5"}
        ...>   )
        iex> Enum.map(encoded, &Float.round(&1, 4))
        [0.0, 1.0, 0.0]
    """
    @spec encodedDatapoint(t(), datapoint()) :: [float()]
    def encodedDatapoint(dataPreprocessor, datapoint),
      do: :gleam_synapses@codec.encode(dataPreprocessor, datapoint)

    @doc """
    Decodes a list of encoded floats back into a datapoint map.

    The input list should have been produced by `encodedDatapoint/2`. The
    returned map contains string values for all attributes.

    ## Examples

        iex> dataset = [
        ...>   %{"species" => "setosa", "petal_length" => "1.5"},
        ...>   %{"species" => "versicolor", "petal_length" => "3.8"}
        ...> ]
        iex> preprocessor =
        ...>   Synapses.DataPreprocessor.init(
        ...>     [{"species", true}, {"petal_length", false}],
        ...>     dataset
        ...>   )
        iex> encoded = Synapses.DataPreprocessor.encodedDatapoint(
        ...>   preprocessor,
        ...>   %{"species" => "setosa", "petal_length" => "1.5"}
        ...> )
        iex> Synapses.DataPreprocessor.decodedDatapoint(preprocessor, encoded)
        %{"petal_length" => "1.5", "species" => "setosa"}
    """
    @spec decodedDatapoint(t(), [float()]) :: datapoint()
    def decodedDatapoint(dataPreprocessor, encodedValues),
      do: :gleam_synapses@codec.decode(dataPreprocessor, encodedValues)

    @doc """
    Returns the JSON representation of the preprocessor.

    The JSON format is compatible with the other Synapses libraries and can be
    restored with `ofJson/1`.

    ## Examples

        iex> dataset = [
        ...>   %{"species" => "setosa", "petal_length" => "1.5"},
        ...>   %{"species" => "versicolor", "petal_length" => "3.8"}
        ...> ]
        iex> preprocessor =
        ...>   Synapses.DataPreprocessor.init(
        ...>     [{"species", true}, {"petal_length", false}],
        ...>     dataset
        ...>   )
        iex> is_binary(Synapses.DataPreprocessor.toJson(preprocessor))
        true
    """
    @spec toJson(t()) :: String.t()
    def toJson(dataPreprocessor),
      do: :gleam_synapses@codec.to_json(dataPreprocessor)

    @doc """
    Parses a preprocessor from its JSON representation.

    The JSON string must have been produced by `toJson/1` or by a compatible
    Synapses implementation. Invalid JSON raises an error.

    ## Examples

        iex> dataset = [
        ...>   %{"species" => "setosa", "petal_length" => "1.5"},
        ...>   %{"species" => "versicolor", "petal_length" => "3.8"}
        ...> ]
        iex> preprocessor =
        ...>   Synapses.DataPreprocessor.init(
        ...>     [{"species", true}, {"petal_length", false}],
        ...>     dataset
        ...>   )
        iex> json = Synapses.DataPreprocessor.toJson(preprocessor)
        iex> recreated = Synapses.DataPreprocessor.ofJson(json)
        iex> Synapses.DataPreprocessor.toJson(recreated) == json
        true
    """
    @spec ofJson(String.t()) :: t()
    def ofJson(json), do: :gleam_synapses@codec.from_json(json)
  end

  defmodule Statistics do
    @moduledoc """
    Evaluation metrics for neural networks.

    Both functions accept any `Enumerable` (for example a list or a `Stream`)
    of `{expected, predicted}` pairs where each value is a list of floats.
    Each pair must have two lists of equal length. The enumerable is consumed
    in a single pass.
    """

    @typedoc "A pair of expected and predicted value lists."
    @type output_pair :: {[float()], [float()]}

    @doc """
    Returns the root-mean-square error (RMSE) over a set of predictions.

    For each pair, the Euclidean distance between the expected and predicted
    value lists is squared; the result is the square root of the mean of those
    squared distances.

    ## Examples

        iex> Synapses.Statistics.rootMeanSquareError([
        ...>   {[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]},
        ...>   {[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]}
        ...> ])
        0.7071067811865476
    """
    @spec rootMeanSquareError(Enumerable.t()) :: float()
    def rootMeanSquareError(expectedValuesWithOutputValues) do
      expectedValuesWithOutputValues
      |> LazyConverter.stream_to_yielder()
      |> :gleam_synapses@stats.rmse()
    end

    @doc """
    Returns the classification accuracy of a set of predictions.

    A prediction is considered correct when the index of the maximum expected
    value equals the index of the maximum predicted value. Accuracy is the
    fraction of correct predictions.

    ## Examples

        iex> Synapses.Statistics.accuracy([
        ...>   {[0.0, 0.0, 1.0], [0.0, 0.1, 0.9]},
        ...>   {[0.0, 1.0, 0.0], [0.8, 0.2, 0.0]},
        ...>   {[1.0, 0.0, 0.0], [0.7, 0.1, 0.2]},
        ...>   {[1.0, 0.0, 0.0], [0.3, 0.3, 0.4]},
        ...>   {[0.0, 0.0, 1.0], [0.2, 0.2, 0.6]}
        ...> ])
        0.6
    """
    @spec accuracy(Enumerable.t()) :: float()
    def accuracy(expectedValuesWithOutputValues) do
      expectedValuesWithOutputValues
      |> LazyConverter.stream_to_yielder()
      |> :gleam_synapses@stats.score()
    end
  end
end
