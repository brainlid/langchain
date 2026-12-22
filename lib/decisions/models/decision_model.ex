defmodule LangChain.Decisions.Models.DecisionModel do
  @moduledoc """
  Behaviour for decision models.

  A decision model answers closed questions about an input. Instead of
  generating text, it returns a probability for every allowed answer of every
  question in a single pass. That makes it fast and cheap for jobs like
  routing, tool selection, policy checks, and grading.

  Supported providers:

  - `LangChain.Decisions.Models.DecisionJev` - TypeSafe's Jev. Also works with any
    server that implements the System One API, like a self-hosted Clef.
  - `LangChain.Decisions.Models.DecisionCloudflare` - Cloudflare's Clef and Clef-flash
    on Workers AI.
  - `LangChain.Decisions.Models.DecisionGoogleAI` - Google's Gemini Decision 1.

  ## Example

      alias LangChain.Decisions.Models.DecisionModel
      alias LangChain.Decisions.Models.DecisionJev
      alias LangChain.Decisions.Question

      model = DecisionJev.new!(%{})

      {:ok, result} =
        DecisionModel.decide(model, "Checkout has been failing for an hour.", %{
          urgent: Question.noul!("Is this support request urgent?"),
          team:
            Question.choice!("Which team should handle this?", %{
              "billing" => "Payment or subscription issues",
              "technical" => "Bugs or integration problems"
            }),
          frustration: Question.score!("How frustrated is the customer?", ["Calm", "Annoyed", "Furious"])
        })

      result.answers.urgent.noul
      #=> 0.97
      result.answers.team.choice
      #=> "technical"
      result.answers.frustration.score
      #=> 1.2

  See `LangChain.Decisions.Question` for the question types and
  `LangChain.Decisions.Answer` for what comes back.

  ## Input

  The input is what the questions are asked about:

  - A string.
  - A map or list, sent as JSON. Questions can refer to its fields by name.
  - A list of `LangChain.Message.ContentPart` structs, to include images (and,
    for Gemini, audio, video and PDF files). Which content types are supported
    depends on the provider.

  ## Telemetry

  Each call is wrapped in the `[:langchain, :decision, :call]` telemetry span
  (see `LangChain.Telemetry`), so `LangChain.OpenTelemetry` traces it as a
  `decide {model}` span and reports its duration and token usage.
  """
  require Logger
  alias LangChain.Decisions.Answer
  alias LangChain.Decisions.DecisionResult
  alias LangChain.Decisions.Question
  alias LangChain.LangChainError
  alias LangChain.Message.ContentPart
  alias LangChain.TokenUsage

  @type input :: String.t() | map() | list() | [ContentPart.t()]
  @type questions :: %{(atom() | String.t()) => Question.t() | map()}

  @doc """
  Ask the questions about the input and return the answers.
  """
  @callback decide(model :: struct(), input :: input(), questions :: questions()) ::
              {:ok, DecisionResult.t()} | {:error, LangChainError.t()}

  @doc """
  The provider name, like `"typesafe"` or `"google"`. Reported in telemetry and
  mapped to `gen_ai.provider.name` by `LangChain.OpenTelemetry`.
  """
  @callback provider() :: String.t()

  @doc """
  Returns the provider name of the given decision model.
  """
  @spec provider(struct()) :: String.t()
  def provider(%module{}), do: module.provider()

  @doc """
  Ask the questions about the input using the given decision model. The
  questions are a map, and the answers are returned keyed by the same keys.
  """
  @spec decide(struct(), input(), questions()) ::
          {:ok, DecisionResult.t()} | {:error, LangChainError.t()}
  def decide(%module{} = model, input, questions) do
    module.decide(model, input, questions)
  end

  @doc false
  # Wraps a decision call in the `[:langchain, :decision, :call]` telemetry span.
  # Every decision model must call through this so its calls are traced and its
  # token usage is reported.
  @spec telemetry_span(struct(), questions(), String.t() | nil, (-> result)) :: result
        when result: any()
  def telemetry_span(%_module{} = model, questions, endpoint, fun) when is_function(fun, 0) do
    metadata = %{
      model: model.model,
      provider: provider(model),
      question_count: if(is_map(questions), do: map_size(questions), else: 0)
    }

    metadata = if endpoint, do: Map.put(metadata, :endpoint, endpoint), else: metadata

    LangChain.Telemetry.span([:langchain, :decision, :call], metadata, fun,
      enrich_stop: &telemetry_stop_metadata/1
    )
  end

  defp telemetry_stop_metadata({:ok, %DecisionResult{usage: usage, model: response_model}}) do
    %{token_usage: usage, response_model: response_model}
  end

  defp telemetry_stop_metadata(_result), do: %{token_usage: nil}

  @doc false
  # Validates the questions and keys them by the name sent to the API, keeping
  # the caller's key so the answers can be returned under it.
  @spec prepare_questions(questions()) ::
          {:ok, %{String.t() => {atom() | String.t(), Question.t()}}}
          | {:error, LangChainError.t()}
  def prepare_questions(questions) when is_map(questions) and map_size(questions) > 0 do
    Enum.reduce_while(questions, {:ok, %{}}, fn {key, question}, {:ok, acc} ->
      name = to_string(key)

      with false <- Map.has_key?(acc, name),
           {:ok, question} <- build_question(question) do
        {:cont, {:ok, Map.put(acc, name, {key, question})}}
      else
        true ->
          {:halt, invalid_question("Question name #{inspect(name)} is given more than once")}

        {:error, reason} ->
          {:halt, invalid_question("Question #{inspect(name)} is invalid: #{reason}")}
      end
    end)
  end

  def prepare_questions(_questions) do
    invalid_question("At least one question is required")
  end

  defp build_question(%Question{} = question), do: {:ok, question}

  defp build_question(%{} = attrs) do
    case Question.new(attrs) do
      {:ok, question} -> {:ok, question}
      {:error, changeset} -> {:error, LangChainError.exception(changeset).message}
    end
  end

  defp build_question(other), do: {:error, "expected a Question, got: #{inspect(other)}"}

  defp invalid_question(message) do
    {:error, LangChainError.exception(type: "invalid_question", message: message)}
  end

  @doc false
  # Parses the API's answers, keyed by the question names, into `Answer` structs
  # keyed by the caller's question keys.
  @spec parse_answers(%{String.t() => map()}, %{String.t() => {any(), Question.t()}}) ::
          {:ok, %{(atom() | String.t()) => Answer.t()}} | {:error, LangChainError.t()}
  def parse_answers(api_answers, prepared) when is_map(api_answers) do
    Enum.reduce_while(api_answers, {:ok, %{}}, fn {name, data}, {:ok, acc} ->
      key =
        case Map.fetch(prepared, name) do
          {:ok, {key, _question}} -> key
          :error -> name
        end

      case Answer.from_api(data) do
        {:ok, answer} ->
          {:cont, {:ok, Map.put(acc, key, answer)}}

        {:error, reason} ->
          {:halt,
           {:error, LangChainError.exception(type: "unexpected_response", message: reason)}}
      end
    end)
  end

  def parse_answers(other, _prepared) do
    {:error,
     LangChainError.exception(
       type: "unexpected_response",
       message: "Unexpected answers in response: #{inspect(other)}"
     )}
  end

  @doc false
  # The questions in the System One request shape used by Jev and Clef.
  @spec system_one_questions(%{String.t() => {any(), Question.t()}}) :: %{String.t() => map()}
  def system_one_questions(prepared) do
    Map.new(prepared, fn {name, {_key, question}} -> {name, Question.for_api(question)} end)
  end

  @doc false
  # Parses a System One response body (used by Jev and Clef) into a result.
  @spec system_one_result(map(), %{String.t() => {any(), Question.t()}}) ::
          {:ok, DecisionResult.t()} | {:error, LangChainError.t()}
  def system_one_result(%{"answers" => api_answers} = body, prepared) do
    with {:ok, answers} <- parse_answers(api_answers, prepared) do
      usage = body["usage"] || %{}

      {:ok,
       %DecisionResult{
         answers: answers,
         model: body["model"],
         usage:
           TokenUsage.new!(%{
             input: usage["input_tokens"],
             output: usage["output_tokens"],
             raw: usage
           })
       }}
    end
  end

  def system_one_result(other, _prepared) do
    {:error,
     LangChainError.exception(
       type: "unexpected_response",
       message: "Unexpected response: #{inspect(other)}"
     )}
  end

  @doc false
  # Returns an error when a question has a type the provider doesn't support.
  @spec reject_question_types(map(), [atom()], provider :: String.t()) ::
          :ok | {:error, LangChainError.t()}
  def reject_question_types(prepared, types, provider) do
    case Enum.find(prepared, fn {_name, {_key, question}} -> question.type in types end) do
      nil ->
        :ok

      {name, {_key, question}} ->
        invalid_question(
          "Question #{inspect(name)} has type #{inspect(question.type)}, which #{provider} doesn't support"
        )
    end
  end

  @doc false
  @spec unsupported_input(String.t()) :: {:error, LangChainError.t()}
  def unsupported_input(message) do
    {:error, LangChainError.exception(type: "unsupported_input", message: message)}
  end

  @doc false
  # Maps each content part with `fun`, stopping at the first error.
  @spec map_parts([ContentPart.t()], (ContentPart.t() -> {:ok, any()} | {:error, any()})) ::
          {:ok, list()} | {:error, any()}
  def map_parts(parts, fun) do
    parts
    |> Enum.reduce_while({:ok, []}, fn part, {:ok, acc} ->
      case fun.(part) do
        {:ok, value} -> {:cont, {:ok, [value | acc]}}
        {:error, _reason} = error -> {:halt, error}
      end
    end)
    |> case do
      {:ok, values} -> {:ok, Enum.reverse(values)}
      error -> error
    end
  end

  @doc false
  @spec content_parts?(any()) :: boolean()
  def content_parts?([_ | _] = list), do: Enum.all?(list, &match?(%ContentPart{}, &1))
  def content_parts?(_input), do: false

  @doc false
  # The MIME type of an image or file part from its `:media` option. Returns
  # `nil` when it is missing or unknown.
  @spec mime_type(ContentPart.t()) :: String.t() | nil
  def mime_type(%ContentPart{options: options}) do
    case Keyword.get(options || [], :media) do
      :png -> "image/png"
      media when media in [:jpeg, :jpg] -> "image/jpeg"
      :webp -> "image/webp"
      :gif -> "image/gif"
      :pdf -> "application/pdf"
      media when is_binary(media) -> if String.contains?(media, "/"), do: media, else: nil
      _other -> nil
    end
  end

  @doc false
  @spec error_type(integer()) :: String.t()
  def error_type(status) when status in [401, 403], do: "authentication_error"
  def error_type(429), do: "rate_limited"
  def error_type(529), do: "overloaded"
  def error_type(status) when status >= 500, do: "server_error"
  def error_type(_status), do: "bad_request"

  @doc false
  # An error for a failed HTTP response, typed by its status.
  @spec http_error(integer(), String.t() | nil) :: {:error, LangChainError.t()}
  def http_error(status, message) do
    message =
      case message do
        empty when empty in [nil, ""] -> "Request failed with HTTP status #{status}"
        message -> "#{message} (HTTP status #{status})"
      end

    {:error, LangChainError.exception(type: error_type(status), message: message)}
  end

  @doc false
  # POSTs the request, retrying when a pooled connection was closed.
  @spec post(Req.Request.t(), retry_count :: non_neg_integer()) ::
          {:ok, Req.Response.t()} | {:error, LangChainError.t()}
  def post(%Req.Request{} = req, retry_count) do
    do_post(req, retry_count + 1)
  end

  defp do_post(_req, 0) do
    {:error,
     LangChainError.exception(
       type: "retries_exceeded",
       message: "Retries exceeded. Connection failed."
     )}
  end

  defp do_post(req, attempts_left) do
    case Req.post(req) do
      {:ok, %Req.Response{} = response} ->
        {:ok, response}

      {:error, %Req.TransportError{reason: :timeout} = err} ->
        {:error,
         LangChainError.exception(type: "timeout", message: "Request timed out", original: err)}

      {:error, %Req.TransportError{reason: :closed}} ->
        Logger.debug(fn -> "Connection closed: attempts left = #{attempts_left - 1}" end)
        do_post(req, attempts_left - 1)

      {:error, %LangChainError{} = err} ->
        {:error, err}

      {:error, exception} when is_exception(exception) ->
        {:error,
         LangChainError.exception(
           type: "transport_error",
           message: Exception.message(exception),
           original: exception
         )}

      other ->
        Logger.warning(fn -> "Unexpected and unhandled API response! #{inspect(other)}" end)

        {:error,
         LangChainError.exception(
           type: "unexpected_response",
           message: "Unexpected response: #{inspect(other)}"
         )}
    end
  end
end
