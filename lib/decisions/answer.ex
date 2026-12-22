defmodule LangChain.Decisions.Answer do
  @moduledoc """
  A decision model's answer to one `LangChain.Decisions.Question`.

  Which fields are set depends on the `:type`, which matches the question's
  type:

  - `:noul` - `:noul` is the probability of "yes", from 0 to 1. The
    probability of "no" is `1 - noul`.
  - `:choice` - `:choice` is the most probable option name and
    `:probabilities` maps every option name to its probability.
  - `:score` - `:score` is the probability-weighted average of the level
    indexes, so it can fall between levels. `:probabilities` maps each level
    index (as a string, `"0"` first) to its probability and `:legend` maps it
    to the level's description.
  - `:box` - `:box` is a map with `:top`, `:bottom`, `:left` and `:right`, each
    a fraction from 0 to 1 of the image's height or width measured from the
    top-left corner.

  `:confidence` (0 to 1, higher is more certain) is the value the provider
  returned, or `nil` when it returned none. Providers compute it differently,
  so compare confidence values from the same provider only. Jev and Clef return
  none for `:noul` answers.
  """
  use Ecto.Schema
  alias __MODULE__

  @primary_key false
  embedded_schema do
    field :type, Ecto.Enum, values: [:noul, :choice, :score, :box]
    field :noul, :float
    field :choice, :string
    field :score, :float
    field :box, :map
    field :probabilities, :map
    field :legend, :map
    field :confidence, :float
  end

  @type t :: %Answer{}

  @doc """
  Parse an answer from the System One response shape shared by all decision
  model providers.
  """
  @spec from_api(%{String.t() => any()}) :: {:ok, t()} | {:error, String.t()}
  def from_api(%{"type" => "noul"} = data) do
    {:ok, %Answer{type: :noul, noul: data["noul"], confidence: data["confidence"]}}
  end

  def from_api(%{"type" => "choice"} = data) do
    {:ok,
     %Answer{
       type: :choice,
       choice: data["choice"],
       probabilities: data["probabilities"],
       confidence: data["confidence"]
     }}
  end

  def from_api(%{"type" => "score"} = data) do
    {:ok,
     %Answer{
       type: :score,
       score: data["score"],
       legend: data["legend"],
       probabilities: data["probabilities"],
       confidence: data["confidence"]
     }}
  end

  def from_api(%{"type" => "box", "box" => %{} = box} = data) do
    {:ok,
     %Answer{
       type: :box,
       box: %{
         top: box["top"],
         bottom: box["bottom"],
         left: box["left"],
         right: box["right"]
       },
       confidence: data["confidence"]
     }}
  end

  def from_api(other) do
    {:error, "Unsupported decision answer: #{inspect(other)}"}
  end
end
