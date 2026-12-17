# Synapses

A **neural networks** library for **Elixir**!

```elixir
# add
{:synapses, "~> 8.0.0-RC1"}
# to mix.exs
```

> Requires Elixir 1.22+ (currently available from the `main` branch) for Mix's
> native Gleam dependency support.

## Neural Network

### Create a neural network

Import `Synapses`, call `NeuralNetwork.init` and provide the size of each _layer_.

```elixir
alias Synapses.{ActivationFunction, NeuralNetwork, DataPreprocessor, Statistics}

layers = [4, 6, 5, 3]
neural_network = NeuralNetwork.init(layers)
```

`neural_network` has 4 layers. The first layer has 4 input nodes and the last layer has 3 output nodes.
There are 2 hidden layers with 6 and 5 neurons respectively.

### Get a prediction

```elixir
input_values = [1.0, 0.5625, 0.511111, 0.47619]
prediction = NeuralNetwork.prediction(neural_network, input_values)
```

`prediction` should be something like `[0.8296, 0.6996, 0.4541]`.

Note that the lengths of `input_values` and `prediction` equal to the sizes of input and output layers respectively.

### Get the errors

```elixir
expected_output = [0.0, 1.0, 0.0]
errors = NeuralNetwork.errors(neural_network, input_values, expected_output)
```

### Fit network

```elixir
learning_rate = 0.5
expected_output = [0.0, 1.0, 0.0]

fit_network =
  NeuralNetwork.fit(
    neural_network,
    learning_rate,
    input_values,
    expected_output
  )
```

`fit_network` is a new neural network trained with a single observation.

To train a neural network, you should fit with multiple datapoints.

### Create a customized neural network

The _activation function_ of the neurons created with `NeuralNetwork.init` is a sigmoid one.
If you want to customize the _activation functions_ and the _weight distribution_, call `NeuralNetwork.customizedInit`.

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

customized_network =
  NeuralNetwork.customizedInit(
    layers,
    activation_f,
    weight_init_f
  )
```

## Boost the performance

Every function is efficient because its implementation is based on lazy lists
and all information is obtained in a single pass.

For a neural network with huge layers, the performance can be further improved
by using the parallel counterparts of `prediction` and `fit`
(`parPrediction` and `parFit`).

```elixir
parallel_prediction =
  NeuralNetwork.parPrediction(customized_network, input_values)

parallel_fit_network =
  NeuralNetwork.parFit(
    customized_network,
    learning_rate,
    input_values,
    expected_output
  )
```

## Visualization

Call `NeuralNetwork.toSvg` to take a brief look at its _svg drawing_.

![Network Drawing](https://github.com/mrdimosthenis/Synapses/blob/master/network-drawing.png?raw=true)

The color of each neuron depends on its _activation function_
while the transparency of the synapses depends on their _weight_.

```elixir
svg = NeuralNetwork.toSvg(customized_network)
```

## Save and load a neural network

JSON instances are **compatible** across platforms!
We can generate, train and save a neural network in Python
and then load it and make predictions in JavaScript!

### toJson

Call `NeuralNetwork.toJson` on a neural network and get a string representation of it.
Use it as you like. Save `json` in the file system or insert it into a database table.

```elixir
json = NeuralNetwork.toJson(customized_network)
```

### ofJson

```elixir
loaded_network = NeuralNetwork.ofJson(json)
```

As the name suggests, `NeuralNetwork.ofJson` turns a JSON string into a neural network.

## Encoding and decoding

_One hot encoding_ is a process that turns discrete attributes into a list of _0.0_ and _1.0_.
_Minmax normalization_ scales continuous attributes into values between _0.0_ and _1.0_.
You can use `DataPreprocessor` for datapoint encoding and decoding.

The first parameter of `DataPreprocessor.init` is a list of tuples _(attributeName, discreteOrNot)_.

```elixir
setosa_datapoint = %{
  "petal_length" => "1.5",
  "petal_width" => "0.1",
  "sepal_length" => "4.9",
  "sepal_width" => "3.1",
  "species" => "setosa"
}

versicolor_datapoint = %{
  "petal_length" => "3.8",
  "petal_width" => "1.1",
  "sepal_length" => "5.5",
  "sepal_width" => "2.4",
  "species" => "versicolor"
}

virginica_datapoint = %{
  "petal_length" => "6.0",
  "petal_width" => "2.2",
  "sepal_length" => "5.0",
  "sepal_width" => "1.5",
  "species" => "virginica"
}

dataset = [setosa_datapoint, versicolor_datapoint, virginica_datapoint]

data_preprocessor =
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
  Enum.map(
    dataset,
    fn x ->
      DataPreprocessor.encodedDatapoint(data_preprocessor, x)
    end
  )
```

`encoded_datapoints` equals to:

```json
[
  [0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 1.0],
  [0.511111, 0.476190, 1.0, 0.562500, 0.0, 1.0, 0.0],
  [1.0, 1.0, 0.166667, 0.0, 1.0, 0.0, 0.0]
]
```

Save and load the preprocessor by calling `DataPreprocessor.toJson` and `DataPreprocessor.ofJson`.

## Evaluation

To evaluate a neural network, you can call `Statistics.rootMeanSquareError` or
`Statistics.accuracy` and provide the expected and predicted values.

```elixir
expected_with_output_values = [
  {[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]},
  {[0.0, 0.0, 1.0], [0.0, 1.0, 1.0]}
]

rmse = Statistics.rootMeanSquareError(expected_with_output_values)
```

```elixir
expected_with_predicted_values = [
  {[0.0, 0.0, 1.0], [0.0, 0.1, 0.9]},
  {[0.0, 1.0, 0.0], [0.8, 0.2, 0.0]},
  {[1.0, 0.0, 0.0], [0.7, 0.1, 0.2]},
  {[1.0, 0.0, 0.0], [0.3, 0.3, 0.4]},
  {[0.0, 0.0, 1.0], [0.2, 0.2, 0.6]}
]

accuracy = Statistics.accuracy(expected_with_predicted_values)
```
