defmodule Synapses.MixProject do
  use Mix.Project

  def project do
    [
      app: :synapses,
      version: "8.0.0-RC1",
      elixir: "~> 1.22.0-dev",
      start_permanent: Mix.env() == :prod,
      deps: deps(),
      description:
        "A neural networks library for Elixir with feed-forward networks, training, data preprocessing, evaluation metrics, and JSON serialization.",
      package: package(),
      docs: docs()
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
      {:gleam_synapses, "~> 2.0"},
      {:gleam_yielder, "~> 1.1"},
      {:ex_doc, "~> 0.40", only: :dev, runtime: false},

      # Mix in Elixir 1.22.0-dev still prunes code paths with the old flag when
      # compiling dependencies, which breaks zlists' eunit include. Compile it
      # with rebar3 in development and test environments. Hex ignores this
      # entry because it is not a production dependency.
      {:zlists, "~> 0.0.4", only: [:dev, :test], manager: :rebar3, override: true}
    ]
  end

  defp package() do
    [
      licenses: ["Apache-2.0"],
      links: %{
        "GitHub" => "https://github.com/mrdimosthenis/elixir_synapses",
        "HexDocs" => "https://synapses.hexdocs.pm"
      }
    ]
  end

  defp docs() do
    [
      main: "readme",
      source_url: "https://github.com/mrdimosthenis/elixir_synapses",
      extras: [{"../README.md", [title: "Overview"]}]
    ]
  end
end
