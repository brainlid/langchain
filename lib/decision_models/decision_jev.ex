defmodule LangChain.DecisionModels.DecisionJev do
  @moduledoc """
  A decision model using TypeSafe's [Jev](https://docs.typesafe.ai/) through
  its System One API. See `LangChain.DecisionModels.DecisionModel` for usage.

      model = DecisionJev.new!(%{model: "jev-latest"})
      {:ok, result} = DecisionModel.decide(model, input, questions)

  The API key is read from the `:typesafe_api_key` application config when
  not set on the struct:

      config :langchain, :typesafe_api_key, System.fetch_env!("TYPESAFE_API_KEY")

  ## Input

  - A string, map or list is sent as the `state`.
  - A list of `LangChain.Message.ContentPart` structs is sent as a text state.
    Text parts are joined by blank lines. PNG and JPEG image parts are sent as
    assets, each referenced from the state where the image appears. Image URLs
    and files are not supported.

  Jev is the only provider that supports `:box` questions.

  ## Self-hosted System One servers

  Any server implementing the System One API works by changing the
  `:endpoint` and `:model`, for example Cloudflare's open-weight Clef served
  with SGLang:

      DecisionJev.new!(%{
        endpoint: "http://localhost:30000/v1/systemone",
        model: "Cloudflare/clef"
      })

  No `Authorization` header is sent when there is no API key.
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
    field :endpoint, :string, default: "https://api.typesafe.ai/v1/systemone"
    # The model name or alias. See https://docs.typesafe.ai/models
    field :model, :string, default: "jev-latest"
    # API key for TypeSafe. If not set, the `:typesafe_api_key` config is used.
    field :api_key, :string, redact: true
    # Raises the context limit from 64k to 262k tokens by sending the
    # `TypeSafe-Danger-Zone-Long-Context` header.
    field :long_context, :boolean, default: false
    # Milliseconds to wait for the response.
    field :receive_timeout, :integer, default: 60_000
    # Number of retries on closed-connection errors (stale pool).
    field :retry_count, :integer, default: 2

    # Req options to merge into the request.
    # Refer to `https://hexdocs.pm/req/Req.html#new/1-options` for
    # `Req.new` supported set of options.
    field :req_config, :map, default: %{}
  end

  @type t :: %DecisionJev{}

  @create_fields [
    :endpoint,
    :model,
    :api_key,
    :long_context,
    :receive_timeout,
    :retry_count,
    :req_config
  ]
  @required_fields [:endpoint, :model]

  @doc """
  Setup a DecisionJev client configuration.
  """
  @spec new(attrs :: map()) :: {:ok, t()} | {:error, Ecto.Changeset.t()}
  def new(%{} = attrs \\ %{}) do
    %DecisionJev{}
    |> cast(attrs, @create_fields)
    |> validate_required(@required_fields)
    |> validate_number(:receive_timeout, greater_than_or_equal_to: 0)
    |> validate_number(:retry_count, greater_than_or_equal_to: 0)
    |> apply_action(:insert)
  end

  @doc """
  Setup a DecisionJev client configuration and return it or raise an error if
  invalid.
  """
  @spec new!(attrs :: map()) :: t() | no_return()
  def new!(attrs \\ %{}) do
    case new(attrs) do
      {:ok, model} -> model
      {:error, changeset} -> raise LangChainError, changeset
    end
  end

  @impl DecisionModel
  def provider, do: "typesafe"

  @impl DecisionModel
  def decide(%DecisionJev{} = model, input, questions) do
    DecisionModel.telemetry_span(model, questions, model.endpoint, fn ->
      with {:ok, prepared} <- DecisionModel.prepare_questions(questions),
           {:ok, body} <- for_api(model, input, prepared),
           {:ok, response} <- DecisionModel.post(build_request(model, body), model.retry_count) do
        process_response(response, prepared)
      end
    end)
  end

  @doc false
  @spec for_api(t(), DecisionModel.input(), map()) :: {:ok, map()} | {:error, LangChainError.t()}
  def for_api(%DecisionJev{} = model, input, prepared) do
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

  # Text parts become the state. Each image becomes an asset, referenced from
  # the state by a unique string that Jev replaces with the image.
  defp parts_for_api(parts) do
    with {:ok, pieces} <- DecisionModel.map_parts(parts, &part_for_api/1) do
      {texts, assets} =
        Enum.map_reduce(pieces, %{}, fn
          {:text, text}, assets ->
            {text, assets}

          {:asset, asset}, assets ->
            ref = "image-" <> Ecto.UUID.generate()
            {ref, Map.put(assets, ref, asset)}
        end)

      state = Enum.join(texts, "\n\n")

      if assets == %{} do
        {:ok, %{"state" => state}}
      else
        {:ok, %{"state" => state, "assets" => assets}}
      end
    end
  end

  defp part_for_api(%ContentPart{type: :text, content: content}), do: {:ok, {:text, content}}

  defp part_for_api(%ContentPart{type: :image} = part) do
    case DecisionModel.mime_type(part) do
      "image/png" ->
        {:ok, {:asset, %{"type" => "image", "data_base64" => part.content, "format" => "png"}}}

      "image/jpeg" ->
        {:ok, {:asset, %{"type" => "image", "data_base64" => part.content, "format" => "jpeg"}}}

      other ->
        DecisionModel.unsupported_input(
          "Jev supports PNG and JPEG images, got media type: #{inspect(other)}"
        )
    end
  end

  defp part_for_api(%ContentPart{type: type}) do
    DecisionModel.unsupported_input("Jev doesn't support #{inspect(type)} content parts")
  end

  defp build_request(%DecisionJev{} = model, body) do
    req =
      Req.new(
        url: model.endpoint,
        json: body,
        receive_timeout: model.receive_timeout,
        # Disable Req-level retry to prevent compounding with LangChain's own
        # :closed retry. See https://github.com/brainlid/langchain/issues/503
        retry: false
      )

    req
    |> maybe_put_auth(get_api_key(model))
    |> maybe_put_header(Map.has_key?(body, "assets"), "typesafe-danger-zone-images")
    |> maybe_put_header(model.long_context, "typesafe-danger-zone-long-context")
    |> Req.merge(Keyword.new(model.req_config))
  end

  defp get_api_key(%DecisionJev{api_key: api_key}) do
    api_key || Config.resolve(:typesafe_api_key, nil)
  end

  defp maybe_put_auth(req, key) when key in [nil, ""], do: req
  defp maybe_put_auth(req, key), do: Req.merge(req, auth: {:bearer, key})

  defp maybe_put_header(req, true, name), do: Req.Request.put_header(req, name, "true")
  defp maybe_put_header(req, _enabled, _name), do: req

  defp process_response(%Req.Response{status: 200, body: body}, prepared) do
    DecisionModel.system_one_result(body, prepared)
  end

  defp process_response(%Req.Response{status: status, body: body}, _prepared) do
    DecisionModel.http_error(status, error_message(body))
  end

  defp error_message(%{"detail" => detail}) when is_binary(detail), do: detail

  defp error_message(%{"detail" => details}) when is_list(details) do
    Enum.map_join(details, "; ", fn
      %{"loc" => loc, "msg" => msg} -> "#{Enum.join(loc, ".")}: #{msg}"
      other -> inspect(other)
    end)
  end

  defp error_message(%{"detail" => detail}), do: inspect(detail)
  defp error_message(body) when is_binary(body), do: body
  defp error_message(body), do: inspect(body)
end
