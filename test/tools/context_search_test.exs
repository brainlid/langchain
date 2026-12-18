defmodule LangChain.Tools.ContextSearchTest do
  use LangChain.BaseCase
  import Mimic
  import ExUnit.CaptureLog
  alias LangChain.Tools.ContextSearch
  alias LangChain.Chains.LLMChain
  alias LangChain.ChatModels.ChatOpenAI
  alias LangChain.Message
  alias LangChain.Message.ToolCall
  alias LangChain.Message.ContentPart

  setup :set_mimic_global

  setup do
    on_exit(fn -> Mimic.set_mimic_private() end)
    previous = Application.get_env(:langchain, :context_dev_api_key)
    Application.put_env(:langchain, :context_dev_api_key, "synthetic-secret")

    on_exit(fn ->
      if previous,
        do: Application.put_env(:langchain, :context_dev_api_key, previous),
        else: Application.delete_env(:langchain, :context_dev_api_key)
    end)

    :ok
  end

  defp hit,
    do: %{
      "title" => "Source",
      "url" => "https://example.org/source",
      "description" => "Description",
      "highlights" => ["Relevant passage"]
    }

  defp respond(body, status \\ 200) do
    stub(Req, :post, fn _, _ ->
      {:ok, %Req.Response{status: status, body: Jason.encode!(body)}}
    end)
  end

  test "native chain dispatch sends the full request and returns Highlights" do
    expect(Req, :post, fn url, opts ->
      assert url == "https://api.context.dev/v1/search"
      assert opts[:auth] == {:bearer, "synthetic-secret"}

      assert opts[:json] == %{
               query: "quote " <> <<34, 92>>,
               limit: 5,
               index: %{id: "web", highlights: %{}}
             }

      assert opts[:receive_timeout] == 30_000
      assert opts[:connect_options] == [timeout: 30_000]
      assert opts[:retry] == false
      assert opts[:redirect] == false
      assert opts[:decode_body] == false
      assert is_function(opts[:into], 2)
      {:ok, %Req.Response{status: 200, body: Jason.encode!(%{"results" => [hit()]})}}
    end)

    tool = ContextSearch.new!()
    refute inspect(tool) =~ "synthetic-secret"

    call =
      ToolCall.new!(%{
        call_id: "native-call",
        name: "context_search",
        arguments: %{"query" => "quote " <> <<34, 92>>}
      })

    chain =
      LLMChain.new!(%{llm: ChatOpenAI.new!()})
      |> LLMChain.add_tools(tool)
      |> LLMChain.add_message(Message.new_assistant!(%{tool_calls: [call]}))
      |> LLMChain.execute_tool_calls()

    assert [%{is_error: false, content: [%ContentPart{content: body}]}] =
             chain.last_message.tool_results

    assert [%{"content" => "Relevant passage", "content_source" => "highlights"}] =
             Jason.decode!(body)
  end

  test "validates missing, blank, nonstring and overlong query" do
    for args <- [
          %{},
          %{"query" => "  "},
          %{"query" => 12},
          %{"query" => String.duplicate("a", 501)}
        ] do
      assert {:error, _} = ContextSearch.execute(args, nil)
    end
  end

  test "validates explicit count" do
    for count <- [0, 11, "5", nil] do
      assert {:error, _} = ContextSearch.execute(%{"query" => "test", "count" => count}, nil)
    end
  end

  test "requires a separately configured credential" do
    Application.put_env(:langchain, :context_dev_api_key, "")
    assert {:error, error} = ContextSearch.execute(%{"query" => "test"}, nil)
    assert error =~ "CONTEXT_DEV_API_KEY"
  end

  test "empty search is a valid empty result" do
    respond(%{"results" => []})
    assert {:ok, "[]"} = ContextSearch.execute(%{"query" => "test"}, nil)
  end

  test "partial responses preserve valid neighbors and distinguish descriptions" do
    respond(%{
      "results" => [
        nil,
        %{"url" => "javascript:bad"},
        hit(),
        %{
          "url" => "https://example.org/fallback",
          "highlights" => ["  "],
          "description" => "Fallback"
        }
      ]
    })

    assert {:ok, body} = ContextSearch.execute(%{"query" => "test"}, nil)

    assert [
             %{"content_source" => "highlights"},
             %{"content" => "Fallback", "content_source" => "description"}
           ] = Jason.decode!(body)
  end

  test "all malformed results are an error" do
    respond(%{"results" => [nil, %{"url" => ""}]})
    assert {:error, _} = ContextSearch.execute(%{"query" => "test"}, nil)
  end

  test "invalid envelopes and JSON fail safely" do
    for body <- ["not json", "{}", "{\"results\":{}}"] do
      stub(Req, :post, fn _, _ -> {:ok, %Req.Response{status: 200, body: body}} end)
      assert {:error, _} = ContextSearch.execute(%{"query" => "test"}, nil)
    end
  end

  for status <- [401, 402, 403, 429, 500] do
    test "HTTP #{status} never exposes provider error payload" do
      marker = "synthetic-secret \"escaped\""
      respond(%{"error" => marker}, unquote(status))

      log =
        capture_log(fn ->
          assert {:error, message} = ContextSearch.execute(%{"query" => "test"}, nil)
          refute message =~ "synthetic-secret"
          assert message =~ Integer.to_string(unquote(status))
        end)

      refute log =~ marker
    end
  end

  test "transport failure and exception do not escape to native exception telemetry" do
    for response <- [
          {:error, %Req.TransportError{reason: :timeout}},
          {:error, "synthetic-secret"}
        ] do
      stub(Req, :post, fn _, _ -> response end)
      assert {:error, error} = ContextSearch.execute(%{"query" => "test"}, nil)
      refute error =~ "synthetic-secret"
    end

    stub(Req, :post, fn _, _ -> raise "synthetic-secret" end)

    log =
      capture_log(fn ->
        assert {:error, message} = ContextSearch.execute(%{"query" => "test"}, nil)
        refute message =~ "synthetic-secret"
      end)

    refute log =~ "synthetic-secret"
  end

  test "streaming body cap halts instead of retaining unbounded bytes" do
    stub(Req, :post, fn _, opts ->
      response = %Req.Response{status: 200, body: ""}

      assert {:halt, {_request, response}} =
               opts[:into].({:data, String.duplicate("x", 2_097_153)}, {Req.new(), response})

      assert byte_size(response.body) < 2_097_153
      {:ok, response}
    end)

    assert {:error, _} = ContextSearch.execute(%{"query" => "test"}, nil)
  end

  test "credential resolver errors are static through native Function execution" do
    Application.put_env(:langchain, :context_dev_api_key, fn -> raise "synthetic-secret" end)

    log =
      capture_log(fn ->
        assert {:error, message} =
                 LangChain.Function.execute(ContextSearch.new!(), %{"query" => "test"}, nil)

        refute message =~ "synthetic-secret"
      end)

    refute log =~ "synthetic-secret"
  end

  @tag timeout: 40_000
  test "a request has a total deadline even when its transport keeps working" do
    stub(Req, :post, fn _, _ -> Process.sleep(35_000) end)
    started = System.monotonic_time(:millisecond)
    assert {:error, message} = ContextSearch.execute(%{"query" => "test"}, nil)
    elapsed = System.monotonic_time(:millisecond) - started
    assert message =~ "timed out"
    assert elapsed >= 29_000 and elapsed < 33_000
  end
end
