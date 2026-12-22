defmodule LangChain.DecisionModels.DecisionCloudflare do
  @moduledoc """
  A decision model using Cloudflare's
  [Clef](https://developers.cloudflare.com/workers-ai/models/clef/) and
  Clef-flash on Workers AI. See `LangChain.DecisionModels.DecisionModel` for usage.

      model = DecisionCloudflare.new!(%{account_id: account_id, model: "clef-flash"})
      {:ok, result} = DecisionModel.decide(model, input, questions)

  The account ID and API token are read from the `:cloudflare_account_id` and
  `:cloudflare_api_key` application config when not set on the struct.

  Models:

  - `"clef"` - 27B parameters, the most accurate.
  - `"clef-flash"` - 9B parameters, answers in tens of milliseconds.

  Clef follows the System One API, so the open-weight model can also be
  self-hosted and used through `LangChain.DecisionModels.DecisionJev`.

  ## Input

  - A string, map or list is sent as the `state`.
  - A list of `LangChain.Message.ContentPart` structs: text parts are joined by
    blank lines into the state and PNG, JPEG and WebP image parts are sent as
    images. Clef reads the images before the state, so their position in the
    list doesn't matter. Up to 4 images are allowed. Image URLs and files are
    not supported.

  `:box` questions are not supported. Up to 64 questions are allowed per
  request.
  """
  use Ecto.Schema
  import Ecto.Changeset
  alias __MODULE__
  alias LangChain.Config
  alias LangChain.DecisionModels.DecisionModel
  alias LangChain.LangChainError
  alias LangChain.Message.ContentPart

  @behaviour DecisionModel

  @primary_key false
  embedded_schema do
    # When set, used instead of the Workers AI URL built from the account and
    # model. For example, an AI Gateway URL. An authenticated gateway also
    # needs its `cf-aig-authorization` header, set through `:req_config`.
    field :endpoint, :string
    # Cloudflare account ID. If not set, the `:cloudflare_account_id` config is
    # used.
    field :account_id, :string
    # Cloudflare API token. If not set, the `:cloudflare_api_key` config is used.
    field :api_key, :string, redact: true
    field :model, :string, default: "clef"
    # Milliseconds to wait for the response.
    field :receive_timeout, :integer, default: 60_000
    # Number of retries on closed-connection errors (stale pool).
    field :retry_count, :integer, default: 2

    # Req options to merge into the request.
    # Refer to `https://hexdocs.pm/req/Req.html#new/1-options` for
    # `Req.new` supported set of options.
    field :req_config, :map, default: %{}
  end

  @type t :: %DecisionCloudflare{}

  @create_fields [
    :endpoint,
    :account_id,
    :api_key,
    :model,
    :receive_timeout,
    :retry_count,
    :req_config
  ]
  @models ["clef", "clef-flash"]
  @image_types ["image/png", "image/jpeg", "image/webp"]

  @doc """
  Setup a DecisionCloudflare client configuration.
  """
  @spec new(attrs :: map()) :: {:ok, t()} | {:error, Ecto.Changeset.t()}
  def new(%{} = attrs \\ %{}) do
    %DecisionCloudflare{}
    |> cast(attrs, @create_fields)
    |> validate_required([:model])
    |> validate_inclusion(:model, @models)
    |> validate_number(:receive_timeout, greater_than_or_equal_to: 0)
    |> validate_number(:retry_count, greater_than_or_equal_to: 0)
    |> apply_action(:insert)
  end

  @doc """
  Setup a DecisionCloudflare client configuration and return it or raise an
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
  def provider, do: "cloudflare"

  @impl DecisionModel
  def decide(%DecisionCloudflare{} = model, input, questions) do
    url_result = url(model)

    endpoint =
      case url_result do
        {:ok, url} -> url
        {:error, _reason} -> nil
      end

    DecisionModel.telemetry_span(model, questions, endpoint, fn ->
      with {:ok, prepared} <- DecisionModel.prepare_questions(questions),
           :ok <- DecisionModel.reject_question_types(prepared, [:box], "Clef"),
           {:ok, url} <- url_result,
           {:ok, body} <- for_api(model, input, prepared),
           {:ok, response} <-
             DecisionModel.post(build_request(model, url, body), model.retry_count) do
        process_response(response, prepared)
      end
    end)
  end

  @doc """
  The URL requests are sent to.
  """
  @spec url(t()) :: {:ok, String.t()} | {:error, LangChainError.t()}
  def url(%DecisionCloudflare{endpoint: endpoint}) when is_binary(endpoint), do: {:ok, endpoint}

  def url(%DecisionCloudflare{} = model) do
    case model.account_id || Config.resolve(:cloudflare_account_id, nil) do
      account_id when is_binary(account_id) and account_id != "" ->
        {:ok,
         "https://api.cloudflare.com/client/v4/accounts/#{account_id}/ai/run/@cf/cloudflare/#{model.model}"}

      _missing ->
        {:error,
         LangChainError.exception(
           type: "invalid_config",
           message: "A Cloudflare account_id or an endpoint is required"
         )}
    end
  end

  @doc false
  @spec for_api(t(), DecisionModel.input(), map()) :: {:ok, map()} | {:error, LangChainError.t()}
  def for_api(%DecisionCloudflare{} = model, input, prepared) do
    with {:ok, state_fields} <- state_for_api(input) do
      {:ok,
       Map.merge(
         %{"model" => model.model, "questions" => DecisionModel.system_one_questions(prepared)},
         state_fields
       )}
    end
  end

  defp state_for_api(input) do
    if DecisionModel.content_parts?(input) do
      parts_for_api(input)
    else
      {:ok, %{"state" => input}}
    end
  end

  defp parts_for_api(parts) do
    with {:ok, pieces} <- DecisionModel.map_parts(parts, &part_for_api/1) do
      state = for({:text, text} <- pieces, do: text) |> Enum.join("\n\n")

      case for {:image, image} <- pieces, do: image do
        [] -> {:ok, %{"state" => state}}
        images -> {:ok, %{"state" => state, "images" => images}}
      end
    end
  end

  defp part_for_api(%ContentPart{type: :text, content: content}), do: {:ok, {:text, content}}

  defp part_for_api(%ContentPart{type: :image} = part) do
    case DecisionModel.mime_type(part) do
      mime_type when mime_type in @image_types ->
        {:ok, {:image, %{"content_type" => mime_type, "base64" => part.content}}}

      other ->
        DecisionModel.unsupported_input(
          "Clef supports PNG, JPEG and WebP images, got media type: #{inspect(other)}"
        )
    end
  end

  defp part_for_api(%ContentPart{type: type}) do
    DecisionModel.unsupported_input("Clef doesn't support #{inspect(type)} content parts")
  end

  defp build_request(%DecisionCloudflare{} = model, url, body) do
    Req.new(
      url: url,
      json: body,
      receive_timeout: model.receive_timeout,
      # Disable Req-level retry to prevent compounding with LangChain's own
      # :closed retry. See https://github.com/brainlid/langchain/issues/503
      retry: false
    )
    |> maybe_put_auth(model.api_key || Config.resolve(:cloudflare_api_key, nil))
    |> Req.merge(Keyword.new(model.req_config))
  end

  # An endpoint such as a self-hosted server or an unauthenticated AI Gateway
  # needs no token, so no `Authorization` header is sent without one.
  defp maybe_put_auth(req, key) when key in [nil, ""], do: req
  defp maybe_put_auth(req, key), do: Req.merge(req, auth: {:bearer, key})

  defp process_response(%Req.Response{status: 200, body: %{"success" => false} = body}, _prep) do
    {:error, LangChainError.exception(type: "api_error", message: error_message(body))}
  end

  defp process_response(%Req.Response{status: 200, body: %{"result" => %{} = result}}, prepared) do
    DecisionModel.system_one_result(result, prepared)
  end

  defp process_response(%Req.Response{status: 200, body: body}, prepared) do
    DecisionModel.system_one_result(body, prepared)
  end

  defp process_response(%Req.Response{status: status, body: body}, _prepared) do
    DecisionModel.http_error(status, error_message(body))
  end

  defp error_message(%{"errors" => [_ | _] = errors}) do
    Enum.map_join(errors, "; ", fn
      %{"code" => code, "message" => message} -> "#{code}: #{message}"
      %{"message" => message} -> message
      other -> inspect(other)
    end)
  end

  defp error_message(body) when is_binary(body), do: body
  defp error_message(body), do: inspect(body)
end
