defmodule ElixirTest.MixProject do
  use Mix.Project

  def project do
    [
      app: :elixir_test,
      version: "0.1.0",
      elixir: "~> 1.22.0-dev",
      start_permanent: Mix.env() == :prod,
      deps: deps()
    ]
  end

  # Run "mix help compile.app" to learn about applications.
  def application do
    [
      extra_applications: [:logger]
    ]
  end

  # Run "mix help deps" to learn about dependencies.
  defp deps do
    [
      {:synapses, path: "../synapses", env: Mix.env()}
    ]
  end
end
