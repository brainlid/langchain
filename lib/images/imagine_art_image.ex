defmodule LangChain.Images.ImagineArtImage do
  @moduledoc """
  Represents the [ImagineArt API](https://api.imagine.art/v1/models) for
  text-to-image generation, with image editing on the `-edit` models.

  Generation is asynchronous: `call/1` submits the request, then polls the
  generation status until it completes, fails, or `receive_timeout` elapses.
  Returned image URLs are signed and expire, so download anything you want
  to keep (for example with `LangChain.Images.save_images/3`).

  ## Configuration

  Set your API key in your application config:

      config :langchain, :imagineart_key, System.get_env("IMAGINE_API_KEY")

  Or pass it directly when creating the struct:

      {:ok, image} = ImagineArtImage.new(%{
        api_key: "your-api-key",
        prompt: "A cozy cabin in the woods at dusk"
      })

  ## Usage

      {:ok, image} = LangChain.Images.ImagineArtImage.new(%{
        prompt: "A sunset over mountains in watercolor style",
        aspect_ratio: "16:9"
      })

      {:ok, images} = LangChain.Images.ImagineArtImage.call(image)
      LangChain.Images.save_images({:ok, images}, "/tmp", "my_image_")

  ## Available models

  Any image model ID from `GET https://api.imagine.art/v1/models` can be
  used. A few examples:

  - `"imagineart-2.0"` — ImagineArt's own image model (default)
  - `"imagineart-2.0-edit"` — image editing; requires `image_urls`
  - `"nano-banana-3"` — accepts `aspect_ratio` and `resolution`
  - `"gpt-image-2.5-flare"` — accepts `aspect_ratio` and `resolution`
  - `"seedream-5.5"` — accepts `aspect_ratio` and `resolution`
  - `"z-image-turbo"` — accepts `aspect_ratio`

  Each model only accepts the inputs listed for it by the models endpoint,
  and the API rejects fields a model does not list. Only set the optional
  fields (`aspect_ratio`, `resolution`, `style`, `image_urls`) that the
  chosen model accepts.
  """
  use Ecto.Schema
  require Logger
  import Ecto.Changeset
  alias __MODULE__
  alias LangChain.Images.GeneratedImage
  alias LangChain.Config
  alias LangChain.LangChainError

  # allow up to 2 minutes for submit plus polling
  @receive_timeout 120_000

  @aspect_ratios [
    "auto",
    "1:1",
    "16:9",
    "9:16",
    "4:3",
    "3:4",
    "3:2",
    "2:3",
    "21:9",
    "4:5",
    "5:4",
    "1:3",
    "3:1"
  ]

  @resolutions ["1K", "1.5K", "2K", "4K", "1k", "2k"]

  @primary_key false
  embedded_schema do
    field :endpoint, :string, default: "https://api.imagine.art/v1"

    # API key for ImagineArt. If not set, resolves from config :imagineart_key.
    field :api_key, :string, redact: true

    # Overall time in milliseconds allowed for submit plus polling.
    field :receive_timeout, :integer, default: @receive_timeout

    # Model ID from GET /models, for example "imagineart-2.0".
    field :model, :string, default: "imagineart-2.0"

    # Text description of the desired image.
    field :prompt, :string

    # Aspect ratio, for models that accept it. For example "16:9".
    field :aspect_ratio, :string

    # Resolution, for models that accept it. For example "1K" or "2K".
    field :resolution, :string

    # Style name, for models that accept it (the imagineart-1.5 family).
    field :style, :string

    # Source image URLs, required by the `-edit` models.
    field :image_urls, {:array, :string}

    # Milliseconds to wait between generation status polls.
    field :poll_interval_ms, :integer, default: 2_000

    # Number of retries on closed-connection errors (stale pool).
    field :retry_count, :integer, default: 2
  end

  @type t :: %ImagineArtImage{}

  @create_fields [
    :endpoint,
    :api_key,
    :receive_timeout,
    :model,
    :prompt,
    :aspect_ratio,
    :resolution,
    :style,
    :image_urls,
    :poll_interval_ms,
    :retry_count
  ]
  @required_fields [:endpoint, :model, :prompt]

  @spec get_api_key(t()) :: String.t()
  defp get_api_key(%ImagineArtImage{api_key: api_key}) do
    api_key || Config.resolve(:imagineart_key, "")
  end

  @doc """
  Build a new `ImagineArtImage` configuration.
  """
  @spec new(attrs :: map()) :: {:ok, t()} | {:error, Ecto.Changeset.t()}
  def new(%{} = attrs) do
    %ImagineArtImage{}
    |> cast(attrs, @create_fields)
    |> common_validation()
    |> apply_action(:insert)
  end

  @doc """
  Build a new `ImagineArtImage` configuration and return it or raise on error.
  """
  @spec new!(attrs :: map()) :: t() | no_return()
  def new!(attrs) do
    case new(attrs) do
      {:ok, image} ->
        image

      {:error, changeset} ->
        raise LangChainError, changeset
    end
  end

  defp common_validation(changeset) do
    changeset
    |> validate_required(@required_fields)
    |> validate_length(:prompt, max: 2_000)
    |> validate_number(:receive_timeout, greater_than_or_equal_to: 0)
    |> validate_number(:poll_interval_ms, greater_than_or_equal_to: 0)
    |> validate_length(:image_urls, max: 10)
    |> validate_optional_inclusion(:aspect_ratio, @aspect_ratios)
    |> validate_optional_inclusion(:resolution, @resolutions)
  end

  defp validate_optional_inclusion(changeset, field, values) do
    if get_field(changeset, field) do
      validate_inclusion(changeset, field, values)
    else
      changeset
    end
  end

  @doc """
  Return the params formatted for an ImagineArt API request.

  Only fields that are set are included in `"input"`, since each model
  rejects inputs it does not list.
  """
  @spec for_api(t()) :: map()
  def for_api(%ImagineArtImage{} = image) do
    input =
      %{"prompt" => image.prompt}
      |> maybe_add("aspect_ratio", image.aspect_ratio)
      |> maybe_add("resolution", image.resolution)
      |> maybe_add("style", image.style)
      |> maybe_add("image_urls", image.image_urls)

    %{"model" => image.model, "input" => input}
  end

  defp maybe_add(map, _key, nil), do: map
  defp maybe_add(map, key, value), do: Map.put(map, key, value)

  @doc """
  Call the ImagineArt API and return generated images.

  Submits the generation and polls until it completes, fails, or
  `receive_timeout` elapses. Returns `{:ok, [GeneratedImage.t()]}` on
  success or `{:error, reason}` on failure.
  """
  @spec call(t()) :: {:ok, [GeneratedImage.t()]} | {:error, String.t()}
  def call(%ImagineArtImage{} = image) do
    try do
      do_api_request(image)
    rescue
      err in LangChainError ->
        {:error, err.message}
    end
  end

  @doc false
  @spec do_api_request(t(), retry_count :: integer() | nil) ::
          {:ok, [GeneratedImage.t()]} | {:error, String.t()}
  def do_api_request(image, retry_count \\ nil)

  def do_api_request(_image, 0) do
    raise LangChainError, "Retries exceeded. Connection failed."
  end

  def do_api_request(%ImagineArtImage{} = image, retry_count) do
    retry_count = retry_count || image.retry_count + 1
    deadline = System.monotonic_time(:millisecond) + image.receive_timeout

    req =
      Req.new(
        url: image.endpoint <> "/image/generate",
        headers: [{"authorization", "Bearer #{get_api_key(image)}"}],
        json: for_api(image),
        receive_timeout: image.receive_timeout,
        # Disable Req-level retry to prevent compounding with LangChain's own
        # :closed retry. See https://github.com/brainlid/langchain/issues/503
        retry: false
      )

    req
    |> Req.post()
    |> case do
      {:ok, %Req.Response{body: data}} ->
        handle_generation(data, image, deadline)

      {:error, %Req.TransportError{reason: :timeout}} ->
        {:error, "Request timed out"}

      {:error, %Req.TransportError{reason: :closed}} ->
        Logger.debug(fn -> "Connection closed: retry count = #{inspect(retry_count)}" end)
        do_api_request(image, retry_count - 1)

      other ->
        Logger.warning(fn -> "Unexpected ImagineArt API response: #{inspect(other)}" end)
        {:error, "Unexpected response from ImagineArt API"}
    end
  end

  # A submitted generation is usually pending; poll it to completion. A
  # generation that already finished (or failed) is processed directly.
  defp handle_generation(%{"data" => %{"id" => id, "status" => status}}, image, deadline)
       when status in ["pending", "processing"] do
    poll_generation(id, image, deadline)
  end

  defp handle_generation(data, image, _deadline) do
    do_process_response(data, image)
  end

  defp poll_generation(id, image, deadline) do
    if System.monotonic_time(:millisecond) >= deadline do
      {:error, "Timed out waiting for ImagineArt generation (id: #{id})"}
    else
      Process.sleep(image.poll_interval_ms)

      req =
        Req.new(
          url:
            image.endpoint <>
              "/generations/#{URI.encode(to_string(id), &URI.char_unreserved?/1)}/status",
          headers: [{"authorization", "Bearer #{get_api_key(image)}"}],
          receive_timeout: image.receive_timeout,
          retry: false
        )

      case Req.get(req) do
        {:ok, %Req.Response{body: data}} ->
          handle_generation(data, image, deadline)

        {:error, %Req.TransportError{reason: :timeout}} ->
          {:error, "Request timed out"}

        {:error, %Req.TransportError{}} ->
          # A transient transport error while polling is not a failed
          # generation; keep polling until the deadline.
          poll_generation(id, image, deadline)

        other ->
          Logger.warning(fn -> "Unexpected ImagineArt API response: #{inspect(other)}" end)
          {:error, "Unexpected response from ImagineArt API"}
      end
    end
  end

  @doc false
  @spec do_process_response(data :: map(), t()) ::
          {:ok, [GeneratedImage.t()]} | {:error, String.t()}
  def do_process_response(
        %{"data" => %{"status" => "completed", "images" => images} = data},
        %ImagineArtImage{} = request
      )
      when is_list(images) do
    created_at = DateTime.utc_now()

    results =
      Enum.map(images, fn %{"url" => url} ->
        GeneratedImage.new!(%{
          type: :url,
          image_type: image_type_from_url(url),
          content: url,
          created_at: created_at,
          prompt: request.prompt,
          metadata: %{
            "model" => request.model,
            "provider" => "imagineart",
            "generation_id" => data["id"]
          }
        })
      end)

    {:ok, results}
  end

  def do_process_response(%{"data" => %{"status" => "failed"} = data}, _request) do
    message = data["message"] || "ImagineArt generation failed"
    Logger.warning("ImagineArt error: #{message}")
    {:error, message}
  end

  def do_process_response(%{"data" => %{"status" => status, "id" => id}}, _request)
       when status in ["pending", "processing"] do
    message = "Image generation is still #{status} (id: #{id}). Try again shortly."
    Logger.warning(message)
    {:error, message}
  end

  def do_process_response(%{"status" => "error"} = data, _request) do
    message = data["message"] || "Unknown ImagineArt error"
    Logger.warning("ImagineArt error: #{message}")
    {:error, message}
  end

  def do_process_response(data, _request) do
    Logger.warning(fn -> "Unexpected ImagineArt response: #{inspect(data)}" end)
    {:error, "Unexpected response format from ImagineArt"}
  end

  # Signed URLs carry a query string, so check the path extension only.
  defp image_type_from_url(url) do
    path = url |> String.split("?") |> hd() |> String.downcase()

    cond do
      String.ends_with?(path, [".jpg", ".jpeg"]) -> :jpg
      String.ends_with?(path, ".webp") -> :webp
      true -> :png
    end
  end
end
