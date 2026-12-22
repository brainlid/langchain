defmodule LangChain.Decisions.Question do
  @moduledoc """
  A question asked of a decision model. See `LangChain.Decisions.Models.DecisionModel`.

  A decision model doesn't write an answer. It returns a probability for every
  allowed answer, so each question declares the answers it allows by its type:

  - `:noul` - A yes/no question. The answer is the probability of "yes".
    Build one with `noul!/2`.
  - `:choice` - Pick one of the named options. The answer is a probability for
    every option. Build one with `choice!/2`.
  - `:score` - Rate on an ordered scale of levels, lowest first. The answer is
    a probability for every level and their weighted average. Build one with
    `score!/2`.
  - `:box` - Locate something in an image. Only supported by
    `LangChain.Decisions.Models.DecisionJev`. Build one with `box!/1`.

  ## Fields

  - `:type` - One of the types above.
  - `:instructions` - The question or statement to evaluate. Usually a string,
    but any JSON value (a map or list) holding the question and data it refers
    to is accepted.
  - `:criteria` - What the allowed answers mean. Depends on the type:
    - `:noul` - Optional map with `"true"` and/or `"false"` describing what a
      yes and a no mean.
    - `:choice` - Required map of option name to its description. A `nil`
      description means the option is judged by its name alone.
    - `:score` - Required list of level descriptions, lowest first. The level
      index (from 0) is the value it scores.
    - `:box` - Not used.
  """
  use Ecto.Schema
  import Ecto.Changeset
  alias __MODULE__
  alias LangChain.LangChainError

  @primary_key false
  embedded_schema do
    field :type, Ecto.Enum, values: [:noul, :choice, :score, :box]
    field :instructions, :any, virtual: true
    field :criteria, :any, virtual: true
  end

  @type t :: %Question{}

  @create_fields [:type, :instructions, :criteria]
  @required_fields [:type, :instructions]

  @doc """
  Build a new Question and return an `:ok`/`:error` tuple with the result.
  """
  @spec new(attrs :: map()) :: {:ok, t()} | {:error, Ecto.Changeset.t()}
  def new(attrs \\ %{}) do
    %Question{}
    |> cast(attrs, @create_fields)
    |> validate_required(@required_fields)
    |> normalize_criteria()
    |> validate_criteria()
    |> apply_action(:insert)
  end

  @doc """
  Build a new Question and return it or raise an error if invalid.
  """
  @spec new!(attrs :: map()) :: t() | no_return()
  def new!(attrs \\ %{}) do
    case new(attrs) do
      {:ok, question} ->
        question

      {:error, changeset} ->
        raise LangChainError, changeset
    end
  end

  @doc """
  Build a yes/no question.

  ## Options

  - `:true` - Describes what a "yes" means.
  - `:false` - Describes what a "no" means.

  ## Example

      Question.noul!("Is this support request urgent?",
        true: "Customers are blocked right now",
        false: "It can wait for the next business day"
      )
  """
  @spec noul!(instructions :: any(), opts :: Keyword.t()) :: t() | no_return()
  def noul!(instructions, opts \\ []) do
    criteria =
      case Keyword.take(opts, [true, false]) do
        [] -> nil
        descriptions -> Map.new(descriptions)
      end

    new!(%{type: :noul, instructions: instructions, criteria: criteria})
  end

  @doc """
  Build a question that picks one of the given options. The options are a map
  of option name to its description.

  ## Example

      Question.choice!("Which team should handle this?", %{
        "billing" => "Payment or subscription issues",
        "technical" => "Bugs or integration problems",
        "sales" => "Pricing or account questions"
      })
  """
  @spec choice!(instructions :: any(), options :: map()) :: t() | no_return()
  def choice!(instructions, %{} = options) do
    new!(%{type: :choice, instructions: instructions, criteria: options})
  end

  @doc """
  Build a question that rates on a scale. The levels are given lowest first.

  ## Example

      Question.score!("How frustrated is the customer?", ["Calm", "Annoyed", "Furious"])
  """
  @spec score!(instructions :: any(), levels :: list()) :: t() | no_return()
  def score!(instructions, levels) when is_list(levels) do
    new!(%{type: :score, instructions: instructions, criteria: levels})
  end

  @doc """
  Build a question that locates something in an image.
  """
  @spec box!(instructions :: any()) :: t() | no_return()
  def box!(instructions) do
    new!(%{type: :box, instructions: instructions})
  end

  @doc """
  Return the question formatted in the System One request shape used by Jev and
  Clef.
  """
  @spec for_api(t()) :: %{String.t() => any()}
  def for_api(%Question{} = question) do
    %{"type" => to_string(question.type), "instructions" => question.instructions}
    |> then(fn map ->
      if question.criteria == nil, do: map, else: Map.put(map, "criteria", question.criteria)
    end)
  end

  # Option names and the noul `true`/`false` keys are sent as strings. Atom keys
  # are accepted for convenience.
  defp normalize_criteria(changeset) do
    case get_change(changeset, :criteria) do
      %{} = criteria ->
        put_change(changeset, :criteria, Map.new(criteria, fn {k, v} -> {to_string(k), v} end))

      _other ->
        changeset
    end
  end

  defp validate_criteria(changeset) do
    criteria = get_field(changeset, :criteria)

    case {get_field(changeset, :type), criteria} do
      {:noul, nil} ->
        changeset

      {:noul, %{} = map} ->
        if Map.keys(map) -- ["true", "false"] == [] do
          changeset
        else
          add_error(changeset, :criteria, "for a noul question may only describe true and false")
        end

      {:choice, %{} = map} when map_size(map) >= 2 ->
        changeset

      {:choice, _other} ->
        add_error(changeset, :criteria, "must be a map with at least 2 options")

      {:score, [_, _ | _]} ->
        changeset

      {:score, _other} ->
        add_error(changeset, :criteria, "must be a list with at least 2 levels")

      {:box, nil} ->
        changeset

      {:box, _other} ->
        add_error(changeset, :criteria, "is not used by a box question")

      {_type, _criteria} ->
        changeset
    end
  end
end
