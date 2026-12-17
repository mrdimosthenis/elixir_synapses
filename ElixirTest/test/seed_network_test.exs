defmodule SeedNetworkTest do
  use ExUnit.Case
  alias Synapses.{NeuralNetwork}

  defp assert_close(actual, expected, delta \\ 1.0e-12) do
    assert length(actual) == length(expected)

    actual
    |> Enum.zip(expected)
    |> Enum.each(fn {a, e} -> assert_in_delta(a, e, delta) end)
  end

  def layers(), do: [4, 6, 5, 3]

  def neuralNetwork(), do: NeuralNetwork.initWithSeed(1000, layers())

  def inputValues(), do: [1.0, 0.5625, 0.511111, 0.47619]

  def prediction(), do: NeuralNetwork.prediction(neuralNetwork(), inputValues())

  def learningRate(), do: 0.99

  def expectedOutput(), do: [0.2, 0.8, 0.01]

  def fitNetwork(),
    do: NeuralNetwork.fit(neuralNetwork(), learningRate(), inputValues(), expectedOutput())

  test "neural network to json" do
    neuralNetworkJson =
      "[[{\"activationF\":\"sigmoid\",\"weights\":[0.945881852578695,-0.3579801730339698,-0.5555601190771078,-0.7299050276410863,-0.11440431107647941]},{\"activationF\":\"sigmoid\",\"weights\":[-0.6981684111111253,-0.9564443380073056,0.6754632885684244,0.20225973218027837,-0.017996475410121393]},{\"activationF\":\"sigmoid\",\"weights\":[0.17439810942323675,0.4320815438128469,-0.8394305565683766,-0.7920298649975641,-0.15106038114588172]},{\"activationF\":\"sigmoid\",\"weights\":[-0.7273728857994439,-0.3418871536498058,0.09068666210346255,0.9765639159224357,0.22069611073250184]},{\"activationF\":\"sigmoid\",\"weights\":[-0.6592281858744999,0.34793468426422924,-0.2715268434765752,-0.9767037627381203,0.033528823416814735]},{\"activationF\":\"sigmoid\",\"weights\":[0.052019085215108785,0.7838915479228419,-0.3448313356529247,0.6095289722327246,0.44826192107917207]}],[{\"activationF\":\"sigmoid\",\"weights\":[-0.2796854020993085,-0.35392943732478277,-0.24048348418269128,-0.014428701097386254,-0.1080839220726928,0.2650887050447299,0.5209718565837649]},{\"activationF\":\"sigmoid\",\"weights\":[-0.3260379615561062,0.5827540199247652,0.3090408836435934,-0.29949970943705706,0.6024387760875269,0.49757522693051826,-0.48664172042435183]},{\"activationF\":\"sigmoid\",\"weights\":[-0.6570835404789162,0.09269781363028673,0.25217254880742046,0.4672093626706295,0.1745328126408483,0.7937272662274839,0.939238193379329]},{\"activationF\":\"sigmoid\",\"weights\":[-0.9876519428246568,0.07634005587667936,0.28028333304217967,-0.900798385966666,0.7620378350646968,-0.5501744427253807,0.3927284096143835]},{\"activationF\":\"sigmoid\",\"weights\":[0.7388421817165007,0.8154714665374752,-0.7245087739205844,-0.809016729283955,-0.7439813367478285,0.2846402513508657,0.8353877982773275]}],[{\"activationF\":\"sigmoid\",\"weights\":[0.42386891529244086,-0.5839953453933207,0.2695889176220998,0.19258369164189748,-0.9330605954920088,-0.5963429102464104]},{\"activationF\":\"sigmoid\",\"weights\":[-0.517495639474272,-0.9603129078914081,0.09379917753225331,-0.7675588686423982,0.24322084763024265,0.8971589937317255]},{\"activationF\":\"sigmoid\",\"weights\":[0.8593009187420066,-0.8699986538490396,0.8032976836075947,0.672245708370691,0.5065858552824061,-0.29848361833230674]}]]"

    assert NeuralNetwork.toJson(neuralNetwork()) == neuralNetworkJson
  end

  test "neural network of/to json" do
    neuralNetworkJson = NeuralNetwork.toJson(neuralNetwork())

    recreatedNeuralNetworkJson =
      neuralNetworkJson
      |> NeuralNetwork.ofJson()
      |> NeuralNetwork.toJson()

    assert recreatedNeuralNetworkJson == neuralNetworkJson
  end

  test "neural network prediction" do
    assert_close(prediction(), [0.4185136784147341, 0.33129940340020586, 0.7684439784413304])
  end

  test "neural network normal errors" do
    assert_close(
      NeuralNetwork.errors(neuralNetwork(), inputValues(), expectedOutput()),
      [
        -0.006355007819596782,
        -0.002352581418651571,
        -0.0019301277563534517,
        0.0005588612452981416
      ]
    )
  end

  test "neural network zero errors" do
    assert_close(
      NeuralNetwork.errors(neuralNetwork(), inputValues(), prediction()),
      [0.0, 0.0, 0.0, 0.0]
    )
  end

  test "fit neural network prediction" do
    assert_close(NeuralNetwork.prediction(fitNetwork(), inputValues()), [
      0.38108522610934986,
      0.39652339892787875,
      0.6950368015318358
    ])
  end
end
