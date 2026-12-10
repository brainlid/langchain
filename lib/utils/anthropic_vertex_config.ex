defmodule LangChain.Utils.AnthropicVertexConfig do
  @moduledoc """
  Configuration for Anthropic Claude models on Google Cloud Vertex AI.

  Vertex AI takes the Anthropic Messages API body with two differences: the
  model is named in the URL instead of the body, and the body carries an
  `anthropic_version` for Vertex. Requests are authorized with a Google Cloud
  OAuth2 access token instead of an Anthropic API key.

  The access token expires after about an hour, so `access_token` is a function
  called on every request. Return a cached token from it, for example one
  managed by [Goth](https://hex.pm/packages/goth):

      ChatAnthropic.new!(%{
        model: "claude-haiku-5-5",
        vertex: %{
          project_id: "my-project",
          region: "global",
          access_token: fn -> Goth.fetch!(MyApp.Goth).token end
        }
      })

  When the function raises or does not return a non-empty string, the call
  returns an `"authentication_error"`.

  `region` defaults to `"global"`. Use a multi-region (`"us"` or `"eu"`) or a
  specific region such as `"us-east5"` when the model has to run in a specific
  location. Not every model is available on regional endpoints, so check the Vertex AI
  documentation for the model you use.
  """
  use Ecto.Schema
  import Ecto.Changeset
  alias __MODULE__
  alias LangChain.LangChainError

  @primary_key false
  embedded_schema do
    # A function that takes no arguments and returns a Google Cloud OAuth2 access token.
    field :access_token, :any, virtual: true
    field :project_id, :string
    field :region, :string, default: "global"
    field :anthropic_version, :string, default: "vertex-2023-10-16"
  end

  @type t :: %AnthropicVertexConfig{}

  @create_fields [:access_token, :project_id, :region, :anthropic_version]
  @required_fields @create_fields

  def changeset(vertex, attrs) do
    vertex
    |> cast(attrs, @create_fields)
    |> validate_required(@required_fields)
    |> validate_change(:access_token, fn :access_token, access_token ->
      if is_function(access_token, 0) do
        []
      else
        [access_token: "must be a function that takes no arguments and returns the token"]
      end
    end)
  end

  @doc """
  Builds the Vertex AI endpoint URL for a model. Streamed requests go to
  `:streamRawPredict`, the rest to `:rawPredict`.
  """
  def url(%AnthropicVertexConfig{project_id: project_id, region: region},
        model: model,
        stream: stream
      ) do
    "https://#{host(region)}/v1/projects/#{project_id}/locations/#{region}" <>
      "/publishers/anthropic/models/#{model}:#{action(stream: stream)}"
  end

  @doc """
  Returns the `authorization` header value, with a token from the `access_token`
  function.

  Raises a `LangChainError` of type `"authentication_error"` when the function
  raises or does not return a non-empty string.
  """
  def authorization(%AnthropicVertexConfig{access_token: access_token}) do
    token =
      try do
        access_token.()
      rescue
        exception ->
          raise LangChainError.exception(
                  type: "authentication_error",
                  message:
                    "Failed to get the Vertex AI access token: #{Exception.message(exception)}"
                )
      end

    if is_binary(token) and token != "" do
      "Bearer #{token}"
    else
      # The message leaves the value out because it may hold the token.
      raise LangChainError.exception(
              type: "authentication_error",
              message:
                "The Vertex AI access_token function must return the token as a non-empty string"
            )
    end
  end

  defp host("global"), do: "aiplatform.googleapis.com"
  defp host(region) when region in ["us", "eu"], do: "aiplatform.#{region}.rep.googleapis.com"
  defp host(region), do: "#{region}-aiplatform.googleapis.com"

  defp action(stream: true), do: "streamRawPredict"
  defp action(stream: false), do: "rawPredict"
end
