# Synapses

A **neural networks** library for **Elixir**, backed by the
[Gleam `gleam_synapses` engine](https://github.com/mrdimosthenis/gleam_synapses).

[Hex package](https://hex.pm/packages/synapses) ·
[HexDocs](https://synapses.hexdocs.pm) ·
[GitHub](https://github.com/mrdimosthenis/elixir_synapses)

## Installation

Add `synapses` to your `mix.exs` dependencies:

```elixir
def deps do
  [
    {:synapses, "~> 8.0.0-RC1"}
  ]
end
```

Then run:

```bash
mix deps.get
```

### Requirements

- Erlang/OTP 29
- Elixir 1.22+ — native Gleam dependency support is currently available from
  Elixir's `main` branch (`1.22.0-dev`)
- Gleam 1.19+ (used by Mix to compile the Gleam dependencies)
- rebar3 3.28+

## Modules

| Module | Purpose |
| --- | --- |
| `Synapses.NeuralNetwork` | Create, train, query, serialize and draw neural networks |
| `Synapses.ActivationFunction` | Sigmoid, identity, tanh and leaky ReLU activation functions |
| `Synapses.DataPreprocessor` | One-hot encoding and min-max normalization of datapoints |
| `Synapses.Statistics` | Root-mean-square error and classification accuracy |

## Quick start

```elixir
alias Synapses.{ActivationFunction, DataPreprocessor, NeuralNetwork, Statistics}

layers = [4, 6, 5, 3]
network = NeuralNetwork.initWithSeed(1000, layers)

input_values = [1.0, 0.5625, 0.511111, 0.47619]
prediction = NeuralNetwork.prediction(network, input_values)
```

`layers` defines the size of every layer from input to output. This network has
a 4-node input layer, two hidden layers with 6 and 5 neurons, and a 3-node
output layer.

The input list must have one float per input node, and the expected output must
have one float per output node. Mismatched sizes raise an error.

## Neural networks

### Create a network

Create a randomly initialized network with sigmoid activations:

```elixir
network = NeuralNetwork.init([4, 6, 5, 3])
```

Create a deterministic network by providing a seed as the first argument:

```elixir
network = NeuralNetwork.initWithSeed(1000, [4, 6, 5, 3])
```

Create a network with custom activation functions and weight initialization.
Both callbacks receive the zero-based index of the layer:

```elixir
activation_f = fn layer_index ->
  case layer_index do
    0 -> ActivationFunction.sigmoid()
    1 -> ActivationFunction.identity()
    2 -> ActivationFunction.leakyReLU()
    _ -> ActivationFunction.tanh()
  end
end

weight_init_f = fn _layer_index ->
  1.0 - 2.0 * :rand.uniform()
end

network = NeuralNetwork.customizedInit([4, 6, 5, 3], activation_f, weight_init_f)
```

Available activation functions:

| Function | Behavior |
| --- | --- |
| `ActivationFunction.sigmoid/0` | `1.0 / (1.0 + exp(-x))`, output in `0.0..1.0` |
| `ActivationFunction.identity/0` | `x` |
| `ActivationFunction.tanh/0` | `tanh(x)`, output in `-1.0..1.0` |
| `ActivationFunction.leakyReLU/0` | `x` if `x >= 0.0`, otherwise `0.01 * x` |

### Make a prediction

```elixir
prediction = NeuralNetwork.prediction(network, input_values)
```

For networks with large layers, use the parallel version:

```elixir
prediction = NeuralNetwork.parPrediction(network, input_values)
```

### Get the errors

`NeuralNetwork.errors/4` back-propagates the error for an observation without
changing the network and returns one error value per input node:

```elixir
errors = NeuralNetwork.errors(network, input_values, [0.0, 1.0, 0.0])

# Compute the errors in parallel:
errors = NeuralNetwork.errors(network, input_values, [0.0, 1.0, 0.0], true)
```

### Train a network

`NeuralNetwork.fit/4` returns a new network with weights adjusted to a single
observation. The original network is untouched:

```elixir
learning_rate = 0.5
expected_output = [0.0, 1.0, 0.0]

trained = NeuralNetwork.fit(network, learning_rate, input_values, expected_output)
```

To train over a dataset, reduce over its observations. Training for multiple
epochs can be done with a nested reduce:

```elixir
dataset = [
  {[1.0, 0.5625, 0.511111, 0.47619], [0.0, 1.0, 0.0]},
  {[0.2, 0.4, 0.6, 0.8], [1.0, 0.0, 0.0]},
  {[0.8, 0.6, 0.4, 0.2], [0.0, 0.0, 1.0]}
]

epochs = 10

trained =
  Enum.reduce(1..epochs, network, fn _epoch, current_network ->
    Enum.reduce(dataset, current_network, fn {input_values, expected_output}, acc ->
      NeuralNetwork.fit(acc, 0.1, input_values, expected_output)
    end)
  end)
```

For networks with large layers, use the parallel version:

```elixir
trained = NeuralNetwork.parFit(network, learning_rate, input_values, expected_output)
```

## Save and load networks

JSON instances are **compatible across platforms**. A network generated, trained
and saved in Python or another Synapses implementation can be loaded in Elixir
and used for predictions.

```elixir
json = NeuralNetwork.toJson(trained)
File.write!("trained-network.json", json)

loaded_network =
  "trained-network.json"
  |> File.read!()
  |> NeuralNetwork.ofJson()

prediction = NeuralNetwork.prediction(loaded_network, input_values)
```

## Visualization

`NeuralNetwork.toSvg/1` returns an SVG drawing of the network:

```elixir
svg = NeuralNetwork.toSvg(network)
File.write!("network.svg", svg)
```

![Network Drawing](https://github.com/mrdimosthenis/elixir_synapses/blob/master/network-drawing.png?raw=true)

The color of each neuron depends on its activation function: blue for sigmoid,
orange for identity, yellow for tanh, pink for leaky ReLU, brown for input
nodes, and black for bias nodes. The opacity of each synapse depends on its
weight, with green for positive weights and palevioletred for negative weights.

## Data preprocessing

`Synapses.DataPreprocessor` transforms string-valued datapoints into lists of
floats between `0.0` and `1.0`:

- **Discrete attributes** are one-hot encoded.
- **Continuous attributes** are min-max normalized.

Pass the attribute definitions as a list of `{attribute_name, discrete?}`
tuples and any `Enumerable` of datapoints as maps:

```elixir
setosa = %{
  "petal_length" => "1.5",
  "petal_width" => "0.1",
  "sepal_length" => "4.9",
  "sepal_width" => "3.1",
  "species" => "setosa"
}

versicolor = %{
  "petal_length" => "3.8",
  "petal_width" => "1.1",
  "sepal_length" => "5.5",
  "sepal_width" => "2.4",
  "species" => "versicolor"
}

virginica = %{
  "petal_length" => "6.0",
  "petal_width" => "2.2",
  "sepal_length" => "5.0",
  "sepal_width" => "1.5",
  "species" => "virginica"
}

dataset = [setosa, versicolor, virginica]

preprocessor =
  DataPreprocessor.init(
    [
      {"petal_length", false},
      {"petal_width", false},
      {"sepal_length", false},
      {"sepal_width", false},
      {"species", true}
    ],
    dataset
  )

encoded_datapoints =
  Enum.map(dataset, fn datapoint ->
    preprocessor
    |> DataPreprocessor.encodedDatapoint(datapoint)
    |> Enum.map(&Float.round(&1, 4))
  end)
```

`encoded_datapoints` contains:

```elixir
[
  [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
  [0.5111, 0.4762, 1.0, 0.5625, 0.0, 1.0, 0.0],
  [1.0, 1.0, 0.1667, 0.0, 1.0, 0.0, 0.0]
]
```

Decode an encoded datapoint back into its string-valued map:

```elixir
encoded = DataPreprocessor.encodedDatapoint(preprocessor, setosa)
decoded = DataPreprocessor.decodedDatapoint(preprocessor, encoded)
# %{
#   "petal_length" => "1.5",
#   "petal_width" => "0.1",
#   "sepal_length" => "4.9",
#   "sepal_width" => "3.1",
#   "species" => "setosa"
# }
```

The fitted preprocessor can also be saved and loaded as JSON:

```elixir
json = DataPreprocessor.toJson(preprocessor)
File.write!("preprocessor.json", json)

loaded_preprocessor =
  "preprocessor.json"
  |> File.read!()
  |> DataPreprocessor.ofJson()
```

The order of the encoded values follows the attribute list passed to
`init/2`. Discrete value order is discovered from the dataset and preserved in
the serialized JSON. `init/2` consumes the dataset once, so pass a stream for
large datasets if needed.

## Evaluation

Both evaluation functions accept any `Enumerable` of `{expected, predicted}`
pairs, where each side is a list of floats.

### Root-mean-square error

```elixir
rmse =
  Statistics.rootMeanSquareError([
    {[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]},
    {[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]}
  ])
# 0.7071067811865476
```

### Classification accuracy

A prediction is correct when the index of the maximum expected value equals the
index of the maximum predicted value.

```elixir
accuracy =
  Statistics.accuracy([
    {[0.0, 0.0, 1.0], [0.0, 0.1, 0.9]},
    {[0.0, 1.0, 0.0], [0.8, 0.2, 0.0]},
    {[1.0, 0.0, 0.0], [0.7, 0.1, 0.2]},
    {[1.0, 0.0, 0.0], [0.3, 0.3, 0.4]},
    {[0.0, 0.0, 1.0], [0.2, 0.2, 0.6]}
  ])
# 0.6
```

## API documentation

Full module and function documentation with doctested examples is available on
[HexDocs](https://synapses.hexdocs.pm).

## Development

The library package lives in `synapses/` and the integration tests live in
`ElixirTest/`:

```bash
cd synapses
mix deps.get
mix test
mix format --check-formatted
mix docs

cd ../ElixirTest
mix deps.get
mix test
mix format --check-formatted
```

A complete MNIST deep-network example is available in the sibling sample
project `elixir_synapses-mnist-example`.
