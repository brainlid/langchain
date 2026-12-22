defmodule LangChain.Decisions.DecisionResult do
  @moduledoc """
  The result of `LangChain.Decisions.Models.DecisionModel.decide/3`.

  - `:answers` - A map of `LangChain.Decisions.Answer` structs keyed by the
    same keys the questions were given with.
  - `:model` - The model version that answered, when the provider reports it.
  - `:usage` - The `LangChain.TokenUsage` for the request. Decision models
    don't generate text, so output tokens are 0 or not billed.
  """
  alias __MODULE__
  alias LangChain.Decisions.Answer
  alias LangChain.TokenUsage

  defstruct answers: %{}, model: nil, usage: nil

  @type t :: %DecisionResult{
          answers: %{(atom() | String.t()) => Answer.t()},
          model: String.t() | nil,
          usage: TokenUsage.t() | nil
        }
end
