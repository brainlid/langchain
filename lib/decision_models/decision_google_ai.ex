defmodule LangChain.DecisionModels.DecisionGoogleAI do
  @moduledoc """
  A decision model using Google's [Gemini Decisions
  API](https://aistudio.google.com/docs/decisions-api) with Gemini Decision 1.
  See `LangChain.DecisionModels.DecisionModel` for usage.

      model = DecisionGoogleAI.new!(%{})
      {:ok, result} = DecisionModel.decide(model, input, questions)

  The API key is read from the `:google_ai_key` application config when not
  set on the struct, the same as `LangChain.ChatModels.ChatGoogleAI`.

  ## Input

  - A string is sent as text.
  - A map or list is sent as JSON text.
  - A list of `LangChain.Message.ContentPart` structs is sent as content
    blocks, in order. Adjacent text parts are concatenated with no separator,
    so include your own newlines. Image parts need a `:media` type. File parts
    are sent as a document (PDF), audio or video by their `:media` type, for
    example `"application/pdf"`, `"audio/mp3"` or `"video/mp4"`. URL parts are
    sent by URI, which can be a Files API URI, a public HTTPS URL or a YouTube
    URL for video.

  `:box` questions are not supported. Up to 1,000 questions are allowed per
  request.

  Unlike Jev and Clef, Gemini returns a `:confidence` for yes/no answers: the
  probability of the more likely answer.
  """
  use Ecto.Schema
  import Ecto.Changeset
  alias __MODULE__
  alias LangChain.Config
  alias LangChain.DecisionModels.DecisionModel
  alias LangChain.Decisions.DecisionResult
  alias LangChain.Decisions.Question
  alias LangChain.LangChainError
  alias LangChain.Message.ContentPart
  alias LangChain.TokenUsage

  @behaviour DecisionModel

  @primary_key false
  embedded_schema do
    field :endpoint, :string,
      default: "https://generativelanguage.googleapis.com/v1beta/decisions"

    field :model, :string, default: "gemini-decision-1"
    # API key for Google AI. If not set, the `:google_ai_key` config is used.
    field :api_key, :string, redact: true
    # Milliseconds to wait for the response.
    field :receive_timeout, :integer, default: 60_000
    # Number of retries on closed-connection errors (stale pool).
    field :retry_count, :integer, default: 2

    # Req options to merge into the request.
    # Refer to `https://hexdocs.pm/req/Req.html#new/1-options` for
    # `Req.new` supported set of options.
    field :req_config, :map, default: %{}
  end

  @type t :: %DecisionGoogleAI{}

  @create_fields [:endpoint, :model, :api_key, :receive_timeout, :retry_count, :req_config]
  @required_fields [:endpoint, :model]

  @doc """
  Setup a DecisionGoogleAI client configuration.
  """
  @spec new(attrs :: map()) :: {:ok, t()} | {:error, Ecto.Changeset.t()}
  def new(%{} = attrs \\ %{}) do
    %DecisionGoogleAI{}
    |> cast(attrs, @create_fields)
    |> validate_required(@required_fields)
    |> validate_number(:receive_timeout, greater_than_or_equal_to: 0)
    |> validate_number(:retry_count, greater_than_or_equal_to: 0)
    |> apply_action(:insert)
  end

  @doc """
  Setup a DecisionGoogleAI client configuration and return it or raise an
  error if invalid.
  """
  @spec new!(attrs :: map()) :: t() | no_return()
  def new!(attrs \\ %{}) do
    case new(attrs) do
      {:ok, model} -> model
      {:error, changeset} -> raise LangChainError, changeset
    end
  end

  @impl DecisionModel
  def provider, do: "google"

  @impl DecisionModel
  def decide(%DecisionGoogleAI{} = model, input, questions) do
    DecisionModel.telemetry_span(model, questions, model.endpoint, fn ->
      with {:ok, prepared} <- DecisionModel.prepare_questions(questions),
           :ok <- DecisionModel.reject_question_types(prepared, [:box], "Gemini"),
           {:ok, body} <- for_api(model, input, prepared),
           {:ok, response} <- DecisionModel.post(build_request(model, body), model.retry_count) do
        process_response(response, prepared)
      end
    end)
  end

  @doc false
  @spec for_api(t(), DecisionModel.input(), map()) :: {:ok, map()} | {:error, LangChainError.t()}
  def for_api(%DecisionGoogleAI{} = model, input, prepared) do
    with {:ok, input} <- input_for_api(input) do
      {:ok,
       %{
         "model" => model.model,
         "input" => input,
         "questions" =>
           Map.new(prepared, fn {name, {_key, question}} -> {name, question_for_api(question)} end)
       }}
    end
  end

  # Gemini describes yes/no answers with `true_description` and
  # `false_description` rather than System One's `true` and `false`.
  defp question_for_api(%Question{type: :noul, criteria: %{} = criteria} = question) do
    descriptions =
      Map.new(criteria, fn {answer, description} -> {"#{answer}_description", description} end)

    question
    |> Question.for_api()
    |> Map.put("criteria", descriptions)
  end

  defp question_for_api(%Question{} = question), do: Question.for_api(question)

  defp input_for_api(input) when is_binary(input), do: {:ok, input}

  defp input_for_api(input) do
    if DecisionModel.content_parts?(input) do
      DecisionModel.map_parts(input, &part_for_api/1)
    else
      case Jason.encode(input) do
        {:ok, json} ->
          {:ok, json}

        {:error, error} ->
          DecisionModel.unsupported_input(
            "Input can't be encoded as JSON: #{Exception.message(error)}"
          )
      end
    end
  end

  defp part_for_api(%ContentPart{type: :text, content: content}) do
    {:ok, %{"type" => "text", "text" => content}}
  end

  defp part_for_api(%ContentPart{type: type} = part) when type in [:image, :image_url] do
    case DecisionModel.mime_type(part) do
      nil -> DecisionModel.unsupported_input("Gemini needs a :media type for images")
      mime_type -> {:ok, media_block("image", part, mime_type)}
    end
  end

  defp part_for_api(%ContentPart{type: type} = part) when type in [:file, :file_url] do
    mime_type = DecisionModel.mime_type(part)

    case block_type(mime_type) do
      nil ->
        DecisionModel.unsupported_input(
          "Gemini supports PDF, audio and video files, got media type: #{inspect(mime_type)}"
        )

      block_type ->
        {:ok, media_block(block_type, part, mime_type)}
    end
  end

  defp part_for_api(%ContentPart{type: type}) do
    DecisionModel.unsupported_input("Gemini doesn't support #{inspect(type)} content parts")
  end

  defp block_type("application/pdf"), do: "document"
  defp block_type("audio/" <> _), do: "audio"
  defp block_type("video/" <> _), do: "video"
  defp block_type("image/" <> _), do: "image"
  defp block_type(_other), do: nil

  defp media_block(block_type, %ContentPart{type: type, content: content}, mime_type)
       when type in [:image_url, :file_url] do
    %{"type" => block_type, "uri" => content, "mime_type" => mime_type}
  end

  defp media_block(block_type, %ContentPart{content: content}, mime_type) do
    %{"type" => block_type, "data" => content, "mime_type" => mime_type}
  end

  defp build_request(%DecisionGoogleAI{} = model, body) do
    Req.new(
      url: model.endpoint,
      json: body,
      headers: [{"x-goog-api-key", model.api_key || Config.resolve(:google_ai_key, "")}],
      receive_timeout: model.receive_timeout,
      # Disable Req-level retry to prevent compounding with LangChain's own
      # :closed retry. See https://github.com/brainlid/langchain/issues/503
      retry: false
    )
    |> Req.merge(Keyword.new(model.req_config))
  end

  defp process_response(%Req.Response{status: 200, body: %{"answers" => answers} = body}, prep) do
    with {:ok, answers} <- DecisionModel.parse_answers(answers, prep) do
      usage = body["usage"] || %{}

      {:ok,
       %DecisionResult{
         answers: answers,
         model: body["model"],
         usage:
           TokenUsage.new!(%{
             input: usage["total_input_tokens"],
             output: usage["total_output_tokens"],
             raw: usage
           })
       }}
    end
  end

  defp process_response(%Req.Response{status: 200, body: body}, _prepared) do
    {:error,
     LangChainError.exception(
       type: "unexpected_response",
       message: "Unexpected response: #{inspect(body)}"
     )}
  end

  defp process_response(%Req.Response{status: status, body: body}, _prepared) do
    DecisionModel.http_error(status, error_message(body))
  end

  defp error_message(%{"error" => %{"message" => message}}), do: message
  defp error_message(body) when is_binary(body), do: body
  defp error_message(body), do: inspect(body)
end
