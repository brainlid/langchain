defmodule LangChain.Tools.ContextSearch do
  @moduledoc """
  An optional Context.dev web search tool for `LangChain.Chains.LLMChain`.

  Configure the server-side credential using the normal `LangChain.Config` pattern:

      config :langchain, :context_dev_api_key, fn -> System.fetch_env!("CONTEXT_DEV_API_KEY") end

  Then explicitly add the tool to a chain:

      chain = LLMChain.add_tools(chain, LangChain.Tools.ContextSearch.new!())

  The tool accepts `query` (1–500 characters) and optional `count` (1–10, default 5).
  It returns JSON containing source URLs and query-relevant Highlights. When Highlights
  are absent, `content_source` identifies the description fallback. Search uses the
  configured Context account's credits. No other tools or model defaults change.

  Each call has a 30-second total deadline and a 2 MiB response limit. Redirects
  and automatic retries are disabled. API error bodies and transport exception
  details are never returned or logged by this tool.
  """
  alias LangChain.Config
  alias LangChain.Function

  @timeout 30_000
  @body_limit 2_097_152

  @doc "Defines the optional `context_search` function."
  @spec new() :: {:ok, Function.t()} | {:error, Ecto.Changeset.t()}
  def new do
    Function.new(%{
      name: "context_search",
      description: "Search the web for sources and relevant passages using Context.dev.",
      parameters_schema: %{
        type: "object",
        properties: %{
          query: %{type: "string", minLength: 1, maxLength: 500, description: "Search query"},
          count: %{type: "integer", minimum: 1, maximum: 10, default: 5}
        },
        required: ["query"]
      },
      function: &execute/2,
      async: true
    })
  end

  @doc "Defines `context_search`, raising if function creation fails."
  @spec new!() :: Function.t()
  def new! do
    case new() do
      {:ok, function} -> function
      {:error, changeset} -> raise LangChain.LangChainError, changeset
    end
  end

  @doc "Executes a bounded search and returns source JSON or a credential-safe error."
  @spec execute(map(), Function.context()) :: {:ok, String.t()} | {:error, String.t()}
  def execute(args, _context) do
    task = Task.async(fn -> safe_search(args) end)

    case Task.yield(task, @timeout) || Task.shutdown(task, :brutal_kill) do
      {:ok, result} -> result
      _ -> {:error, "Context.dev search timed out."}
    end
  end

  defp safe_search(args) do
    with %{"query" => query} when is_binary(query) <- args,
         query = String.trim(query),
         true <- String.length(query) in 1..500,
         count when is_integer(count) and count in 1..10 <- Map.get(args, "count", 5) do
      key = Config.resolve(:context_dev_api_key, System.get_env("CONTEXT_DEV_API_KEY"))

      if is_binary(key) and String.trim(key) != "" do
        request(query, count, key)
      else
        {:error, "Configure CONTEXT_DEV_API_KEY or :langchain, :context_dev_api_key."}
      end
    else
      _ -> {:error, "Context.dev requires a query of 1–500 characters and count of 1–10."}
    end
  rescue
    _ -> {:error, "Context.dev search could not be completed."}
  catch
    _, _ -> {:error, "Context.dev search could not be completed."}
  end

  defp request(query, count, key) do
    case Req.post("https://api.context.dev/v1/search",
           auth: {:bearer, key},
           json: %{query: query, limit: count, index: %{id: "web", highlights: %{}}},
           receive_timeout: @timeout,
           connect_options: [timeout: @timeout],
           retry: false,
           redirect: false,
           compressed: false,
           raw: true,
           decode_body: false,
           into: &collect_body/2
         ) do
      {:ok, %Req.Response{status: status, body: body}} when status in 200..299 ->
        parse_results(body, count)

      {:ok, %Req.Response{status: status}} ->
        {:error, status_error(status)}

      {:error, _} ->
        {:error, "Context.dev search request failed."}
    end
  end

  defp collect_body({:data, chunk}, {request, response}) do
    body = response.body || ""

    if byte_size(body) + byte_size(chunk) <= @body_limit do
      {:cont, {request, %{response | body: body <> chunk}}}
    else
      {:halt, {request, %{response | body: ""}}}
    end
  end

  defp parse_results(body, count) when is_binary(body) and byte_size(body) <= @body_limit do
    with {:ok, %{"results" => results}} when is_list(results) <- Jason.decode(body) do
      normalized = results |> Enum.flat_map(&result/1) |> Enum.take(count)

      if results != [] and normalized == [] do
        {:error, "Context.dev returned an invalid search response."}
      else
        {:ok, Jason.encode!(normalized)}
      end
    else
      _ -> {:error, "Context.dev returned an invalid search response."}
    end
  end

  defp parse_results(_, _), do: {:error, "Context.dev returned an invalid search response."}

  defp result(%{"url" => raw} = hit) when is_binary(raw) do
    url = String.trim(raw)

    with true <- byte_size(url) <= 2048,
         {:ok, %URI{scheme: scheme, host: host, userinfo: nil}} <- URI.new(url),
         true <- scheme in ["http", "https"] and is_binary(host) and host != "" do
      highlights = Map.get(hit, "highlights")

      content =
        if is_list(highlights) do
          highlights
          |> Enum.filter(&(is_binary(&1) and String.trim(&1) != ""))
          |> Enum.join("\n")
        else
          ""
        end

      {content, source} =
        if content != "",
          do: {content, "highlights"},
          else: {text(hit, "description"), "description"}

      [
        %{
          title: String.slice(text(hit, "title"), 0, 512),
          url: url,
          content: String.slice(content, 0, 4000),
          content_source: source
        }
      ]
    else
      _ -> []
    end
  end

  defp result(_), do: []
  defp text(hit, key), do: if(is_binary(hit[key]), do: hit[key], else: "")

  defp status_error(401), do: "Context.dev HTTP 401: check the configured API key."
  defp status_error(402), do: "Context.dev HTTP 402: check the account's available credits."
  defp status_error(403), do: "Context.dev HTTP 403: check the API key's permissions."
  defp status_error(429), do: "Context.dev HTTP 429: rate limited; try again later."
  defp status_error(status), do: "Context.dev search failed (HTTP #{status})."
end
