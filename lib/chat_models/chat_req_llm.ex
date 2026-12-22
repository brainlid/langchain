if Code.ensure_loaded?(ReqLLM) do
  defmodule LangChain.ChatModels.ChatReqLLM do
    @moduledoc """
    ChatModel adapter using the `req_llm` library as the HTTP/LLM backend.

    Provides access to any provider supported by req_llm (Anthropic, OpenAI, Google
    Gemini, Groq, Ollama, AWS Bedrock, etc.) through the unified LangChain framework.

    ## Model Specification

    The `model` field takes a req_llm-format specifier string: `"provider:model_id"`.

    ## Usage

        alias LangChain.ChatModels.ChatReqLLM
        alias LangChain.Chains.LLMChain
        alias LangChain.Message

        # Anthropic via req_llm
        llm = ChatReqLLM.new!(%{model: "anthropic:claude-haiku-4-5"})

        # OpenAI
        llm = ChatReqLLM.new!(%{model: "openai:gpt-4o"})

        # Ollama local model
        llm = ChatReqLLM.new!(%{model: "ollama:llama3", base_url: "http://localhost:11434"})

        # Groq with streaming
        llm = ChatReqLLM.new!(%{model: "groq:llama-3.3-70b-versatile", stream: true})

        {:ok, chain} =
          %{llm: llm}
          |> LLMChain.new!()
          |> LLMChain.add_message(Message.new_user!("Hello!"))
          |> LLMChain.run()

    ## Tool Use

    Tools are translated to req_llm format automatically. The `callback` field in the
    req_llm Tool struct is set to a stub — tool execution remains the LLMChain's
    responsibility, as with all other ChatModel adapters.

    ## Provider Options

    Provider-specific options (e.g. `thinking`, `tool_choice`, `seed`) can be passed
    via `provider_opts`:

        ChatReqLLM.new!(%{
          model: "anthropic:claude-haiku-4-5",
          provider_opts: %{thinking: %{type: "enabled", budget_tokens: 2000}}
        })

    ## Tool Search

    Functions marked `defer_loading: true` (see "Tool search options" in
    `LangChain.Function`) are declared on every request but kept out of the
    model's context until it searches for them. Add the search tool to the
    chain's tools:

        %{llm: ChatReqLLM.new!(%{model: "anthropic:claude-sonnet-5-5"})}
        |> LLMChain.new!()
        |> LLMChain.add_tools([NativeTool.tool_search(), deferred_functions, other_tools])

    What reaches the provider depends on the model:

    - **Anthropic** (`anthropic:` models, and Anthropic models on
      `amazon_bedrock:`): the search tool is req_llm's `:tool_search` provider
      option, BM25 or regex as `LangChain.NativeTool.tool_search/1` sets it.
      At least one tool must not be deferred; the search tool counts. A
      request where every function is deferred and there is no search tool is
      an error before it is sent.
    - **OpenAI** (`openai:` models): the hosted `tool_search` tool, and
      `defer_loading` on each deferred function. A deferred function without
      the search tool is an error before the request is sent, because the API
      rejects it. Functions that share a `:namespace` option go out as one
      `namespace` tool, described by `:namespace_description` from any of
      them, or "Tools for <namespace>." without one.
    - **Any other provider**: the search tool is left out and deferred
      functions are sent as ordinary tools.

    Any other `LangChain.NativeTool` is an error.

    ### Search blocks in the conversation

    On Anthropic models a search adds `server_tool_use` and
    `tool_search_tool_result` blocks to the assistant message. On OpenAI
    models it adds `tool_search_call` and `tool_search_output` items. Each
    becomes a `LangChain.Message.ContentPart` of type `:provider_item` in the
    position it arrived, and goes back unchanged, in place, on every later
    request. That is how a loaded tool stays loaded, so keep these parts
    wherever the conversation is stored.

    On OpenAI, a call to a function that a search loaded carries a
    `namespace`: the namespace's name, or the function's own name when it has
    none. It is kept in the `LangChain.Message.ToolCall`'s `metadata` under
    `"namespace"`, as `LangChain.ChatModels.ChatOpenAIResponses` keeps it, and
    sent back with the call. The API rejects a replayed search whose call
    comes back without its namespace.

    When streaming, thinking that follows a search block arrives twice: as
    thinking text for display, marked `stream_only: true`, and as a
    `:provider_item` holding the signed block. Only the provider item goes
    back.

    A response paused by a server tool is identified by Anthropic's
    `pause_turn` stop reason, which req_llm reports in
    `provider_meta["stop_reason"]`. It is `:complete` with
    `metadata[:end_turn]` set to `false`, so `LangChain.Chains.LLMChain` sends
    it back and the model continues. Any other `:incomplete` response is
    `:length`.

    ### Loading tools from your own tool

    A function can load tools by returning `:tool_reference` parts. On an
    Anthropic model each becomes a `tool_reference` block, and the API loads
    that tool. Every referenced tool must be declared, normally deferred. A
    tool result that holds references cannot hold anything else, so the
    result's other content is sent after the tool results as a user message.
    On other providers a reference reads as text naming the tool.

    ## Narration (Assistant Phase)

    The OpenAI Responses API labels each assistant `message` item with a
    `phase`: `"commentary"` for the model narrating what it is about to do,
    often just before a tool call, and `"final_answer"` for its reply. Each
    label becomes a marker on the text
    `LangChain.Message.ContentPart` it belongs to, `"narration"` or
    `"answer"` (see `LangChain.Message.ContentPart.utterance/1`). Text with no
    label is left unmarked, which is every other provider.

    A message whose text is entirely narration and has no tool calls is not an
    answer (`LangChain.Message.narration?/1`), so
    `LangChain.Chains.LLMChain` calls the model again to finish its turn.

    The marker goes back with assistant history, because the model degrades
    when its own commentary is replayed unlabelled. Keep it wherever the
    conversation is stored.

    req_llm labels each content part, so two items stay two parts, and a
    streaming consumer knows a part is narration from its first token. Going
    back, each text part carries its label, and req_llm groups consecutive
    parts that share one into a single message item.

    ## Reasoning Continuity

    A reasoning model's own reasoning goes back to it with the assistant
    message that produced it. OpenAI's Responses API wants its encrypted
    reasoning items alongside the function call outputs of a tool loop, and
    Anthropic needs its signed thinking blocks. req_llm reports both as the
    message's reasoning details and rebuilds the provider's form from them.

    The details are kept on the assistant message as one `:unsupported`
    `LangChain.Message.ContentPart` whose `:reasoning_details` option holds
    them as plain string-keyed maps, for streamed and non-streamed responses
    alike. Because the part holds only JSON values, it survives a conversation
    being stored and reloaded, and a reloaded message sends its reasoning back
    exactly as the original did. Other chat models skip the part.

    ## Stream Completion

    A streamed turn is finished when a chunk marks the response terminal, which
    req_llm derives from a provider's terminal event. A stream whose body simply
    ends carries no such chunk, and the accumulated text would then never become
    a message.

    The finish reason req_llm records alongside the stream says which case this
    is. When it reports a finished response (`:stop`, `:tool_calls`, `:length`,
    `:content_filter`), only the marker went missing and the turn is closed here
    with that status. When it reports anything else, including the `:incomplete`
    of a body that ended without a recognized terminal event, the response is
    left unfinished so `LangChain.Chains.LLMChain` reports it as an
    `"incomplete_stream"` error and retries rather than admitting half a
    response into the conversation. Both paths log a warning.

    ## Connection Retry Behavior

    The `retry_count` option controls how many times a request is retried when
    a pooled HTTP connection turns out to be stale (server closed it between
    requests). This is a transport-level issue where retrying with a fresh
    connection is the correct response.

    **Only closed-connection errors are retried.** Timeouts, rate limits (429),
    overloaded (529), authentication errors, and invalid requests all return
    immediately -- they are not problems that a simple retry will fix.

    Timeouts and rate limits are not retried at this level, but
    `retry_on_fallback?/1` reports them as retryable. To retry them, run the chain
    with the `:with_fallbacks` option of `LangChain.Chains.LLMChain.run/2`. Listing
    the chain's own model retries it once; listing a different model fails over to
    it:

        LLMChain.run(chain, with_fallbacks: [chain.llm])

    | `retry_count` | Total HTTP requests |
    |---|---|
    | `0` | 1 (no retries) |
    | `1` | 2 (1 initial + 1 retry) |
    | `2` (default) | 3 (1 initial + 2 retries) |

    Req's built-in HTTP retry is disabled to prevent the two retry layers from
    compounding. See [GitHub issue #503](https://github.com/brainlid/langchain/issues/503).

    When running LLM calls from a background job queue (e.g., Oban) that has its
    own retry logic, set `retry_count: 0` so there are no hidden retries:

        ChatReqLLM.new!(%{model: "...", retry_count: 0})

    """

    use Ecto.Schema
    require Logger
    import Ecto.Changeset
    alias __MODULE__
    alias LangChain.ChatModels.ChatModel
    alias LangChain.LangChainError
    alias LangChain.Message
    alias LangChain.Message.ContentPart
    alias LangChain.Message.ToolCall
    alias LangChain.Message.ToolResult
    alias LangChain.MessageDelta
    alias LangChain.TokenUsage
    alias LangChain.Function
    alias LangChain.FunctionParam
    alias LangChain.NativeTool
    alias LangChain.Callbacks
    alias LangChain.Utils

    @behaviour ChatModel

    @current_config_version 1

    # The OpenAI Responses API labels each assistant message item with a
    # `phase`. These two maps are the only place that vocabulary appears; every
    # other line reads or writes the provider-neutral marker on the content
    # part (`LangChain.Message.ContentPart.utterance/1`).
    @phase_to_utterance %{"commentary" => "narration", "final_answer" => "answer"}
    @utterance_to_phase %{"narration" => "commentary", "answer" => "final_answer"}

    @primary_key false
    embedded_schema do
      # Required: req_llm model specifier, e.g. "anthropic:claude-haiku-4-5"
      field :model, :string

      # Optional: override API key (if nil, req_llm uses its layered key resolution)
      field :api_key, :string, redact: true

      # Optional: override base URL (useful for Ollama, Azure, VLLM, etc.)
      field :base_url, :string

      # Stream the response? (Phase 2: streaming support)
      field :stream, :boolean, default: false

      # Max tokens for the response
      field :max_tokens, :integer

      # Temperature (0.0–2.0 depending on provider)
      field :temperature, :float

      # Receive timeout in ms, forwarded to req_llm as `:receive_timeout`. For a
      # streamed request it also bounds the wait for each chunk. When nil,
      # req_llm applies its own default, which varies by provider and by
      # whether thinking is enabled.
      field :receive_timeout, :integer

      # Pass-through opts forwarded verbatim to req_llm calls.
      # Allows provider-specific options: thinking, tool_choice, seed, top_p, etc.
      field :provider_opts, :map, default: %{}

      # Callbacks for LLM events (internal, treated as private)
      field :callbacks, {:array, :map}, default: []

      # Log raw req_llm requests/responses for debugging
      field :verbose_api, :boolean, default: false

      # Number of retries on closed-connection errors (stale pool). The initial
      # request always runs; this controls additional attempts only.
      field :retry_count, :integer, default: 2

      # Req options passed to req_llm as `:req_http_options` (advanced use).
      # Non-streaming requests merge them into the underlying Req.Request.
      # Streaming requests go through Finch rather than Req, so only
      # `:headers` and `:connect_options` take effect there.
      field :req_opts, :any, virtual: true, default: []
    end

    @type t :: %ChatReqLLM{}

    @create_fields [
      :model,
      :api_key,
      :base_url,
      :stream,
      :max_tokens,
      :temperature,
      :receive_timeout,
      :provider_opts,
      :verbose_api,
      :retry_count,
      :req_opts,
      :callbacks
    ]

    @required_fields [:model]

    @doc """
    Create a ChatReqLLM configuration.
    """
    @spec new(attrs :: map()) :: {:ok, t()} | {:error, Ecto.Changeset.t()}
    def new(attrs \\ %{}) do
      %ChatReqLLM{}
      |> cast(attrs, @create_fields)
      |> common_validation()
      |> apply_action(:insert)
    end

    @doc """
    Create a ChatReqLLM configuration, raising on error if invalid.
    """
    @spec new!(attrs :: map()) :: t() | no_return()
    def new!(attrs \\ %{}) do
      case new(attrs) do
        {:ok, model} -> model
        {:error, changeset} -> raise LangChainError, changeset
      end
    end

    defp common_validation(changeset) do
      changeset
      |> validate_required(@required_fields)
      |> validate_length(:model, min: 1)
      |> validate_number(:temperature, greater_than_or_equal_to: 0, less_than_or_equal_to: 2)
      |> validate_number(:max_tokens, greater_than: 0)
      # req_llm only accepts a positive timeout
      |> validate_number(:receive_timeout, greater_than: 0)
    end

    # ============================================================
    # ChatModel behaviour implementation
    # ============================================================

    @doc """
    Call the LLM via req_llm with a prompt or list of messages.
    """
    @impl ChatModel
    def call(model, prompt, functions \\ [])

    def call(%ChatReqLLM{} = model, prompt, functions) when is_binary(prompt) do
      messages = [
        Message.new_system!(),
        Message.new_user!(prompt)
      ]

      call(model, messages, functions)
    end

    def call(%ChatReqLLM{} = model, messages, functions) when is_list(messages) do
      metadata = %{
        model: model.model,
        provider: provider_from_model_spec(model.model),
        message_count: length(messages),
        tools_count: length(functions)
      }

      ChatModel.llm_telemetry_span(model, metadata, fn ->
        try do
          LangChain.Telemetry.llm_prompt(
            %{system_time: System.system_time()},
            %{model: model.model, messages: messages}
          )

          case do_api_request(model, messages, functions) do
            {:error, %LangChainError{} = error} ->
              {:error, error}

            parsed_data ->
              LangChain.Telemetry.llm_response(
                %{system_time: System.system_time()},
                %{model: model.model, response: parsed_data}
              )

              {:ok, parsed_data}
          end
        rescue
          err in LangChainError ->
            {:error, err}
        end
      end)
    end

    @doc """
    Determine if an error should be retried via a fallback LLM.
    """
    @impl ChatModel
    @spec retry_on_fallback?(LangChainError.t()) :: boolean()
    def retry_on_fallback?(%LangChainError{type: "rate_limit_exceeded"}), do: true
    def retry_on_fallback?(%LangChainError{type: "rate_limited"}), do: true
    def retry_on_fallback?(%LangChainError{type: "overloaded"}), do: true
    def retry_on_fallback?(%LangChainError{type: "timeout"}), do: true
    def retry_on_fallback?(_), do: false

    @impl ChatModel
    def serialize_config(%ChatReqLLM{} = model) do
      Utils.to_serializable_map(
        model,
        [:model, :stream, :max_tokens, :temperature, :receive_timeout, :base_url, :provider_opts],
        @current_config_version
      )
    end

    @impl ChatModel
    def restore_from_map(%{"version" => 1} = data) do
      ChatReqLLM.new(data)
    end

    # ============================================================
    # API Request
    # ============================================================

    @doc false
    @spec do_api_request(t(), [Message.t()], ChatModel.tools(), non_neg_integer()) ::
            Message.t() | {:error, LangChainError.t()} | no_return()
    def do_api_request(model, messages, tools, retry_count \\ nil)

    def do_api_request(_model, _messages, _tools, 0) do
      raise LangChainError,
        type: "retries_exceeded",
        message: "Retries exceeded. Connection failed."
    end

    def do_api_request(%ChatReqLLM{stream: false} = model, messages, tools, retry_count) do
      retry_count = retry_count || model.retry_count + 1
      context = messages_to_req_llm_context(messages, model)
      opts = build_req_llm_opts(model, tools)

      if model.verbose_api do
        IO.inspect(context, label: "CHAT_REQ_LLM CONTEXT")
        IO.inspect(opts, label: "CHAT_REQ_LLM OPTS")
      end

      case ReqLLM.generate_text(model.model, context, opts) do
        {:ok, %ReqLLM.Response{} = response} ->
          if model.verbose_api do
            IO.inspect(response, label: "CHAT_REQ_LLM RAW RESPONSE")
          end

          case do_process_response(model, response) do
            {:error, _reason} = error ->
              error

            result ->
              Callbacks.fire(model.callbacks, :on_llm_new_message, [result])
              result
          end

        {:error, %LangChainError{}} = error ->
          error

        {:error, error} ->
          handle_request_failure(model, messages, tools, retry_count, error, true)

        other ->
          Logger.warning(fn -> "Unexpected response from ReqLLM: #{inspect(other)}" end)

          {:error,
           LangChainError.exception(
             type: "unexpected_response",
             message: "Unexpected response",
             original: other
           )}
      end
    end

    def do_api_request(%ChatReqLLM{stream: true} = model, messages, tools, retry_count) do
      retry_count = retry_count || model.retry_count + 1
      context = messages_to_req_llm_context(messages, model)
      opts = build_req_llm_opts(model, tools)

      if model.verbose_api do
        IO.inspect(context, label: "CHAT_REQ_LLM STREAM CONTEXT")
        IO.inspect(opts, label: "CHAT_REQ_LLM STREAM OPTS")
      end

      LangChain.Telemetry.llm_prompt(
        %{system_time: System.system_time(), streaming: true},
        %{model: model.model, messages: messages}
      )

      case ReqLLM.stream_text(model.model, context, opts) do
        {:ok, stream_response} ->
          # req_llm builds the stream lazily, so `stream_text` reports success
          # before any bytes move. A transport failure surfaces later, as a
          # ReqLLM.Error.API.Stream raised from inside the stream, and is
          # classified here so streaming and non-streaming share one contract.
          delivered = :counters.new(1, [])

          try do
            all_deltas = consume_stream(model, stream_response, delivered)

            LangChain.Telemetry.emit_event(
              [:langchain, :llm, :response],
              %{system_time: System.system_time()},
              %{model: model.model, streaming: true}
            )

            all_deltas
          rescue
            err in ReqLLM.Error.API.Stream ->
              handle_request_failure(
                model,
                messages,
                tools,
                retry_count,
                err.cause || err,
                :counters.get(delivered, 1) == 0
              )
          end

        {:error, %LangChainError{}} = error ->
          error

        {:error, error} ->
          handle_request_failure(model, messages, tools, retry_count, error, true)

        other ->
          Logger.warning(fn -> "Unexpected response from ReqLLM stream: #{inspect(other)}" end)

          {:error,
           LangChainError.exception(
             type: "unexpected_response",
             message: "Unexpected response from stream",
             original: other
           )}
      end
    end

    # Reduce the lazy stream into MessageDeltas, firing the streaming callback as
    # each one is produced.
    #
    # Stateful reduce: assigns a monotonic content index to each new content
    # block type (thinking, text, etc.) so that MessageDelta merging places
    # each type in the correct merged_content slot. Tool call argument
    # fragments are emitted incrementally (mirroring ChatAnthropic's approach).
    #
    # `delivered` counts the deltas handed to the callback. The count survives an
    # exception raised mid-stream, which the retry decision depends on.
    defp consume_stream(model, stream_response, delivered) do
      initial_state = %{next_content_index: 0, type_index_map: %{}}

      {all_deltas, _final_state} =
        stream_response.stream
        |> Enum.reduce({[], initial_state}, fn chunk, {acc_deltas, state} ->
          {new_deltas, new_state} = process_stream_chunk(chunk, state)
          deliver_deltas(model, new_deltas, delivered)
          {acc_deltas ++ new_deltas, new_state}
        end)

      case closing_delta(stream_response, all_deltas) do
        nil ->
          all_deltas

        %MessageDelta{} = delta ->
          deliver_deltas(model, [delta], delivered)
          all_deltas ++ [delta]
      end
    end

    defp deliver_deltas(_model, [], _delivered), do: :ok

    defp deliver_deltas(model, deltas, delivered) do
      :counters.add(delivered, 1, length(deltas))
      Utils.fire_streamed_callback(model, deltas)
      :ok
    end

    # req_llm finish reasons that report a response the provider actually
    # finished. Nothing else is evidence the turn is whole: not a body that
    # ended without a recognized terminal event, not an error, and not a reason
    # that could not be read.
    @finished_reasons [:stop, :tool_calls, :length, :content_filter]

    # A streamed turn is only finished once a delta carries a terminal status;
    # that is what tells `LLMChain` to turn the accumulated delta into a
    # message. req_llm derives terminality from a recognized terminal event in
    # the response body, so a provider whose stream simply ends leaves every
    # delta `:incomplete` and the text is never converted.
    #
    # Whether that is safe to close here depends on why the stream ended, which
    # only the finish reason can say. A finished response that lost its marker
    # is completed with the status the reason maps to. A stream that ended for
    # any other reason is left alone: `LLMChain` sees the hanging delta, drops
    # it, and retries, which is the right outcome when the response may be a
    # fragment.
    defp closing_delta(_stream_response, []), do: nil

    defp closing_delta(stream_response, deltas) do
      if Enum.any?(deltas, &turn_closed?/1) do
        nil
      else
        close_turn(stream_finish_reason(stream_response))
      end
    end

    # A stream error ends the turn the same way a terminal delta does:
    # `LLMChain` turns the text streamed so far into a `:stream_error` message
    # and stops. Nothing is missing, so there is no closing delta to add.
    defp turn_closed?({:error, _reason}), do: true
    defp turn_closed?(%MessageDelta{status: status}), do: status != :incomplete

    defp close_turn(finish_reason) when finish_reason in @finished_reasons do
      Logger.warning(fn ->
        "ReqLLM stream carried no terminal chunk. Closing the turn using " <>
          "finish_reason #{inspect(finish_reason)}."
      end)

      MessageDelta.new!(%{
        role: :assistant,
        status: translate_finish_reason(finish_reason),
        index: 0
      })
    end

    defp close_turn(finish_reason) do
      Logger.warning(fn ->
        "ReqLLM stream carried no terminal chunk and finish_reason " <>
          "#{inspect(finish_reason)} does not report a finished response. " <>
          "Leaving the turn unfinished."
      end)

      nil
    end

    # req_llm collects the finish reason in a process separate from the chunk
    # stream, and it is settled by the time the stream is exhausted. A collector
    # that is gone or fails reports no reason, which leaves the turn unfinished
    # rather than closing it on a guess.
    defp stream_finish_reason(stream_response) do
      ReqLLM.StreamResponse.finish_reason(stream_response)
    rescue
      _error -> nil
    catch
      :exit, _reason -> nil
    end

    # Turn a failed request into the same shape regardless of which library
    # reported it. `retry_allowed?` is false once a streamed turn has already
    # delivered deltas to the callback: re-requesting would replay content the
    # consumer has seen, so the failure is reported instead.
    defp handle_request_failure(model, messages, tools, retry_count, error, retry_allowed?) do
      case transport_reason(error) do
        :timeout ->
          {:error,
           LangChainError.exception(
             type: "timeout",
             message: "Request timed out",
             original: error
           )}

        :closed when retry_allowed? ->
          Logger.debug(fn ->
            "Mint connection closed: retry count = #{inspect(retry_count)}"
          end)

          do_api_request(model, messages, tools, retry_count - 1)

        _other ->
          translate_req_llm_error(error)
      end
    end

    # The same network event arrives as a different struct depending on how far
    # down the stack it was caught: Req wraps Finch, which wraps Mint. All three
    # carry the reason atom in the same field. req_llm's stream consumer reports
    # a chunk that did not arrive within the receive timeout as a bare
    # `:timeout`, with no transport struct around it.
    @transport_error_modules [Req.TransportError, Finch.TransportError, Mint.TransportError]

    defp transport_reason(%mod{reason: reason}) when mod in @transport_error_modules, do: reason
    defp transport_reason(:timeout), do: :timeout
    defp transport_reason(_error), do: nil

    # Process a stream chunk with state tracking.
    # Assigns a monotonic content index per chunk type so each content block type
    # (thinking, text, image, etc.) gets a stable merged_content slot.
    # Emits tool call start and argument fragment deltas incrementally (mirroring ChatAnthropic).

    # Thinking that follows a tool search block. req_llm streams its text for
    # display and returns the block itself as a provider block when it stops,
    # so the text part is marked to be skipped on replay.
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{type: :thinking, text: text, metadata: %{stream_only?: true}},
           state
         )
         when is_binary(text) do
      {index, new_state} = get_or_assign_content_index(state, :thinking)

      delta =
        MessageDelta.new!(%{
          role: :assistant,
          content:
            ContentPart.new!(%{type: :thinking, content: text, options: [stream_only: true]}),
          status: :incomplete,
          index: index
        })

      {[delta], new_state}
    end

    # A provider block, such as a tool search's `server_tool_use` or
    # `tool_search_tool_result`, arrives whole and takes a content slot of its
    # own. It must go back in the same position relative to the text and
    # thinking around it, so the text and thinking slots are released: what
    # streams after the block gets parts after it.
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{
             type: :content_part,
             content_part: %ReqLLM.Message.ContentPart{type: :provider_block} = part
           } = chunk,
           state
         ) do
      case {chunk.metadata, provider_item_from_block(part)} do
        {%{stream_only?: true}, _item} ->
          {[], state}

        {_metadata, nil} ->
          {[], state}

        {_metadata, item} ->
          index = state.next_content_index

          delta =
            MessageDelta.new!(%{
              role: :assistant,
              content: item,
              status: :incomplete,
              index: index
            })

          new_state =
            state
            |> Map.put(:next_content_index, index + 1)
            |> close_thinking_block()

          {[delta], new_state}
      end
    end

    # Thinking chunk: get or assign a stable index for :thinking blocks
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{type: :thinking, text: text},
           state
         )
         when is_binary(text) do
      {index, new_state} = get_or_assign_content_index(state, :thinking)

      delta =
        MessageDelta.new!(%{
          role: :assistant,
          content: ContentPart.new!(%{type: :thinking, content: text}),
          status: :incomplete,
          index: index
        })

      {[delta], new_state}
    end

    # Labelled text content. A provider that reports which output item a chunk
    # belongs to gets one content slot per item, so two items stay two parts
    # instead of merging into one. The narration marker rides on every chunk
    # for the item and survives the repeated merge because `:utterance` is not
    # concatenated like other string options.
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{
             type: :content,
             text: text,
             metadata: %{output_index: output_index} = meta
           },
           state
         )
         when is_binary(text) and text != "" do
      {index, new_state} = get_or_assign_content_index(state, {:content, output_index})

      part =
        text
        |> ContentPart.text!()
        |> put_utterance_from_phase(phase_from_part_metadata(meta))

      delta =
        MessageDelta.new!(%{
          role: :assistant,
          content: part,
          status: :incomplete,
          index: index
        })

      {[delta], new_state}
    end

    # Text content: get or assign a stable index for :content blocks
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{type: :content, text: text},
           state
         )
         when is_binary(text) and text != "" do
      {index, new_state} = get_or_assign_content_index(state, :content)

      delta =
        MessageDelta.new!(%{
          role: :assistant,
          content: ContentPart.text!(text),
          status: :incomplete,
          index: index
        })

      {[delta], new_state}
    end

    # Tool call start (Anthropic streaming: metadata has start: true):
    # emit initial incomplete ToolCall delta with name/id so UI can show tool in progress
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{type: :tool_call, name: name, metadata: %{start: true} = meta},
           state
         )
         when is_binary(name) do
      id = meta[:id] || Utils.generate_tool_call_id()
      block_index = meta[:index] || 0

      tool_call =
        ToolCall.new!(%{
          type: :function,
          status: :incomplete,
          call_id: id,
          name: name,
          index: block_index
        })

      delta =
        MessageDelta.new!(%{
          role: :assistant,
          tool_calls: [tool_call],
          status: :incomplete,
          index: 0
        })

      {[delta], state}
    end

    # OpenAI-style streaming initial tool_call chunk: metadata carries :index
    # (and usually :id), and the name is present. When :arguments is an empty
    # map (placeholder for "args will arrive as tool_call_args fragments"),
    # emit an :incomplete ToolCall with :arguments left nil so subsequent
    # string fragments can be concatenated by ToolCall.append_arguments/2 and
    # later JSON-decoded by ToolCall.complete/1. When :arguments is already a
    # non-empty map (single-shot delivery — no fragments will follow), emit
    # the ToolCall as :complete. In both cases the :index is preserved so the
    # ToolCall lands in the same MessageDelta slot the fragment chunks target.
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{
             type: :tool_call,
             name: name,
             arguments: args,
             metadata: %{index: block_index} = meta
           },
           state
         )
         when is_binary(name) and is_integer(block_index) do
      id = meta[:id] || Utils.generate_tool_call_id()

      base_attrs =
        Utils.conditionally_add_to_map(
          %{type: :function, call_id: id, name: name, index: block_index},
          :metadata,
          tool_call_namespace_metadata(meta)
        )

      attrs =
        if is_map(args) and map_size(args) > 0 do
          Map.merge(base_attrs, %{status: :complete, arguments: args})
        else
          Map.put(base_attrs, :status, :incomplete)
        end

      tool_call = ToolCall.new!(attrs)

      delta =
        MessageDelta.new!(%{
          role: :assistant,
          tool_calls: [tool_call],
          status: :incomplete,
          index: 0
        })

      {[delta], state}
    end

    # Reasoning details arrive on meta chunks; there is no signature
    # StreamChunk. Anthropic reports each thinking block's details as that
    # block stops, so a response with several thinking blocks streams several
    # of these chunks, while OpenAI reports all of them on the terminal chunk.
    # The signature goes onto the thinking content slot so the merged message
    # can be replayed with signed thinking blocks during tool loops.
    #
    # Once a block is signed, the thinking and text slots are released, so the
    # next thinking block and the text after it get parts of their own, in
    # order. Each block is replayed as it was produced, with only its own
    # signature; merging two blocks into one part would send a block that
    # matches neither.
    #
    # A terminal chunk carries the usage and the finish reason too, so the
    # details are stripped and the chunk re-dispatched rather than consumed
    # here. A turn whose only output is a reasoning item streams no thinking
    # text and has no slot to sign, and still closes on its finish reason.
    #
    # The details themselves become the reasoning part, in a slot of their own,
    # which holds every detail the stream has reported so far.
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{type: :meta, metadata: %{reasoning_details: details} = meta} =
             chunk,
           state
         )
         when is_list(details) do
      {reasoning_deltas, state_with_slot} = reasoning_details_deltas(state, details)

      {deltas, new_state} =
        process_stream_chunk(
          %{chunk | metadata: Map.delete(meta, :reasoning_details)},
          state_with_slot
        )

      case signature_deltas(state, details) do
        [] -> {reasoning_deltas ++ deltas, new_state}
        signed -> {signed ++ reasoning_deltas ++ deltas, close_thinking_block(new_state)}
      end
    end

    # Tool call arg fragment: emit incomplete ToolCall delta with the partial JSON string.
    # ToolCall.merge/2 will concatenate binary arguments strings across deltas.
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{
             type: :meta,
             metadata: %{tool_call_args: %{index: block_index, fragment: fragment}}
           },
           state
         )
         when is_binary(fragment) and fragment != "" do
      tool_call =
        ToolCall.new!(%{
          type: :function,
          status: :incomplete,
          arguments: fragment,
          index: block_index
        })

      delta =
        MessageDelta.new!(%{
          role: :assistant,
          tool_calls: [tool_call],
          status: :incomplete,
          index: 0
        })

      {[delta], state}
    end

    # Metadata req_llm learns about a call once its item is done, such as the
    # namespace of a function OpenAI tool search loaded. It merges into the
    # call at that index.
    defp process_stream_chunk(
           %ReqLLM.StreamChunk{
             type: :meta,
             metadata: %{tool_call_metadata: %{index: block_index, metadata: call_meta}}
           },
           state
         )
         when is_integer(block_index) do
      case tool_call_namespace_metadata(call_meta) do
        nil ->
          {[], state}

        metadata ->
          tool_call =
            ToolCall.new!(%{
              type: :function,
              status: :incomplete,
              index: block_index,
              metadata: metadata
            })

          delta =
            MessageDelta.new!(%{
              role: :assistant,
              tool_calls: [tool_call],
              status: :incomplete,
              index: 0
            })

          {[delta], state}
      end
    end

    # All other chunks: delegate to stateless translation
    defp process_stream_chunk(chunk, state) do
      {translate_stream_chunk(chunk), state}
    end

    # A signature delta for the thinking slot, or none when there is no
    # signature or no thinking text streamed to attach it to.
    defp signature_deltas(state, details) do
      signature =
        Enum.find_value(details, fn
          %{signature: signature} when is_binary(signature) and signature != "" -> signature
          _ -> nil
        end)

      thinking_index = Map.get(state.type_index_map, :thinking)

      if is_nil(signature) or is_nil(thinking_index) do
        []
      else
        [
          MessageDelta.new!(%{
            role: :assistant,
            content: ContentPart.new!(%{type: :thinking, options: [signature: signature]}),
            status: :incomplete,
            index: thinking_index
          })
        ]
      end
    end

    # A delta placing the reasoning part in its own slot, or none when no
    # detail can be kept. The slot is only claimed when a part fills it, so no
    # empty position is left in the merged content.
    #
    # A list option replaces the one before it when deltas merge, so each delta
    # carries every detail reported so far rather than only the newest.
    defp reasoning_details_deltas(state, details) do
      reported = Map.get(state, :reasoning_details, []) ++ details
      state = Map.put(state, :reasoning_details, reported)

      case reasoning_details_part(reported) do
        nil ->
          {[], state}

        part ->
          {index, new_state} = get_or_assign_content_index(state, :reasoning_details)

          delta =
            MessageDelta.new!(%{
              role: :assistant,
              content: part,
              status: :incomplete,
              index: index
            })

          {[delta], new_state}
      end
    end

    # Releases the thinking and text slots, so the next chunk of either type
    # starts a new part after the ones already streamed.
    defp close_thinking_block(state) do
      %{state | type_index_map: Map.drop(state.type_index_map, [:thinking, :content])}
    end

    # Assigns a monotonic content index per chunk type. The first time a chunk type
    # is seen it gets the next available index; subsequent chunks of the same type
    # reuse that index so MessageDelta merging accumulates into the correct slot.
    defp get_or_assign_content_index(state, chunk_type) do
      case Map.get(state.type_index_map, chunk_type) do
        nil ->
          index = state.next_content_index

          new_state = %{
            state
            | next_content_index: index + 1,
              type_index_map: Map.put(state.type_index_map, chunk_type, index)
          }

          {index, new_state}

        existing_index ->
          {existing_index, state}
      end
    end

    @doc """
    Translate a single `ReqLLM.StreamChunk` to a list of `LangChain.MessageDelta` structs.

    Returns an empty list for chunks that produce no LangChain deltas (e.g. empty content,
    non-terminal metadata).
    """
    @spec translate_stream_chunk(ReqLLM.StreamChunk.t()) :: [MessageDelta.t()]
    def translate_stream_chunk(%ReqLLM.StreamChunk{type: :content, text: text})
        when is_binary(text) and text != "" do
      delta =
        MessageDelta.new!(%{
          role: :assistant,
          content: ContentPart.text!(text),
          status: :incomplete,
          index: 0
        })

      [delta]
    end

    def translate_stream_chunk(%ReqLLM.StreamChunk{type: :thinking, text: text})
        when is_binary(text) do
      delta =
        MessageDelta.new!(%{
          role: :assistant,
          content: ContentPart.new!(%{type: :thinking, content: text}),
          status: :incomplete,
          index: 0
        })

      [delta]
    end

    def translate_stream_chunk(%ReqLLM.StreamChunk{
          type: :tool_call,
          name: name,
          arguments: args,
          metadata: meta
        })
        when is_binary(name) do
      id = (meta || %{})[:id] || Utils.generate_tool_call_id()

      args_map = if is_map(args), do: args, else: %{}

      tool_call =
        %{type: :function, status: :complete, call_id: id, name: name, arguments: args_map}
        |> Utils.conditionally_add_to_map(:metadata, tool_call_namespace_metadata(meta))
        |> ToolCall.new!()

      delta =
        MessageDelta.new!(%{
          role: :assistant,
          tool_calls: [tool_call],
          status: :incomplete,
          index: 0
        })

      [delta]
    end

    def translate_stream_chunk(%ReqLLM.StreamChunk{type: :meta, metadata: meta})
        when is_map(meta) do
      usage_deltas =
        case meta[:usage] do
          nil ->
            []

          usage_map ->
            case translate_usage(usage_map) do
              nil ->
                []

              token_usage ->
                [MessageDelta.new!(%{role: :assistant, metadata: %{usage: token_usage}})]
            end
        end

      finish_deltas =
        cond do
          meta[:terminal?] != true ->
            []

          meta[:finish_reason] == :error ->
            # The provider reported the stream as failed (e.g. OpenAI Responses
            # `response.failed`). Emitting a :complete finish delta here would
            # present the partial text as a finished answer and drop the
            # provider's error message. An error tuple routes through
            # LLMChain's cancel_delta path instead: the partial text becomes a
            # :stream_error message carrying this error in metadata.
            [
              {:error,
               LangChainError.exception(
                 type: "stream_error",
                 message: meta[:error] || "stream error"
               )}
            ]

          true ->
            provider_meta = meta[:provider_meta]
            status = message_status(meta[:finish_reason], provider_meta)

            [
              %{role: :assistant, status: status, index: 0}
              |> Utils.conditionally_add_to_map(
                :metadata,
                provider_meta
                |> provider_message_metadata()
                |> turn_open_metadata(provider_meta)
              )
              |> MessageDelta.new!()
            ]
        end

      usage_deltas ++ finish_deltas
    end

    def translate_stream_chunk(_), do: []

    # req_llm passes response fields it does not model through in
    # `provider_meta`. Two of them become message metadata:
    #
    # - `end_turn` states whether the model ended its turn and is read as
    #   `LangChain.Message.end_turn/1`.
    # - `stop_details` names the policy category behind a refusal, with an
    #   explanation. It is null for every other stop reason, so the key is
    #   present only on a refused message, as `ChatAnthropic` reports it.
    defp provider_message_metadata(%{} = provider_meta) do
      metadata =
        %{}
        |> put_end_turn(provider_meta_field(provider_meta, :end_turn))
        |> put_stop_details(provider_meta_field(provider_meta, :stop_details))

      if map_size(metadata) == 0, do: nil, else: metadata
    end

    defp provider_message_metadata(_provider_meta), do: nil

    # A server tool can pause a turn partway: Anthropic's `pause_turn` stop
    # reason, which req_llm reports in `provider_meta["stop_reason"]` beside a
    # finish reason of `:incomplete`. The message is whole and the turn is
    # not. It is `:complete`, and `end_turn: false` makes
    # `LangChain.Message.continues_turn?/1` true, so the chain calls the model
    # again with the paused content. Any other `:incomplete` response did not
    # finish and keeps the status `translate_finish_reason/1` gives it.
    defp message_status(finish_reason, provider_meta) do
      if paused_turn?(provider_meta),
        do: :complete,
        else: translate_finish_reason(finish_reason)
    end

    defp turn_open_metadata(metadata, provider_meta) do
      if paused_turn?(provider_meta),
        do: Map.put(metadata || %{}, :end_turn, false),
        else: metadata
    end

    defp paused_turn?(%{} = provider_meta),
      do: provider_meta_field(provider_meta, :stop_reason) == "pause_turn"

    defp paused_turn?(_provider_meta), do: false

    defp provider_meta_field(provider_meta, key),
      do: Map.get(provider_meta, Atom.to_string(key), Map.get(provider_meta, key))

    defp put_end_turn(metadata, end_turn) when is_boolean(end_turn),
      do: Map.put(metadata, :end_turn, end_turn)

    defp put_end_turn(metadata, _end_turn), do: metadata

    defp put_stop_details(metadata, details) when is_map(details),
      do: Map.put(metadata, :stop_details, details)

    defp put_stop_details(metadata, _details), do: metadata

    defp build_req_llm_opts(%ChatReqLLM{} = model, tools) do
      {native_tools, functions} = Enum.split_with(tools || [], &match?(%NativeTool{}, &1))
      validate_deferred_tools!(model, functions, native_tools)
      {search_tools, search_opts} = tool_search_for_provider(model, native_tools)
      req_llm_tools = functions_to_req_llm_tools(functions) ++ search_tools

      []
      |> then(fn opts ->
        if req_llm_tools != [], do: Keyword.put(opts, :tools, req_llm_tools), else: opts
      end)
      |> maybe_put(:max_tokens, model.max_tokens)
      |> maybe_put(:temperature, model.temperature)
      |> maybe_put(:api_key, model.api_key)
      |> maybe_put(:base_url, model.base_url)
      |> maybe_put(:receive_timeout, model.receive_timeout)
      |> maybe_put_req_opts(model.req_opts)
      |> merge_provider_opts(model.provider_opts)
      |> merge_request_provider_options(search_opts)
    end

    # The search tool reaches each provider in the form req_llm reads for it.
    # Anthropic takes a request option, OpenAI a built-in tool in the tools
    # list. A provider without tool search gets nothing, and its deferred
    # functions go out as ordinary tools.
    #
    # Returns `{extra_tools, extra_provider_options}`.
    defp tool_search_for_provider(%ChatReqLLM{} = model, native_tools) do
      Enum.reduce(native_tools, {[], []}, fn tool, {tools, provider_options} ->
        cond do
          not NativeTool.tool_search?(tool) ->
            raise LangChainError,
                  "ChatReqLLM does not support the native tool #{inspect(tool.name)}."

          anthropic_model?(model.model) ->
            variant = Map.get(tool.configuration || %{}, "variant", "bm25")

            {tools,
             Keyword.put(provider_options, :tool_search, %{variant: search_variant(variant)})}

          provider_from_model_spec(model.model) == "openai" ->
            {tools ++ [%{"type" => "tool_search"}], provider_options}

          true ->
            Logger.debug(fn ->
              "#{model.model} has no tool search; deferred tools are sent as ordinary tools."
            end)

            {tools, provider_options}
        end
      end)
    end

    defp search_variant("regex"), do: :regex
    defp search_variant(_bm25), do: :bm25

    # Anthropic rejects a request where every tool is deferred. The search tool
    # counts as a tool that is not deferred. OpenAI rejects any deferred
    # function unless the request also declares the search tool.
    defp validate_deferred_tools!(%ChatReqLLM{} = model, [_ | _] = functions, []) do
      cond do
        anthropic_model?(model.model) and Enum.all?(functions, &Function.deferred?/1) ->
          raise LangChainError,
            type: "invalid_tools",
            message:
              "Every tool is deferred. Anthropic requires at least one tool that is not. " <>
                "Add `LangChain.NativeTool.tool_search/1` or leave a function undeferred."

        provider_from_model_spec(model.model) == "openai" and
            Enum.any?(functions, &Function.deferred?/1) ->
          raise LangChainError,
            type: "invalid_tools",
            message:
              "OpenAI requires the search tool when a function is deferred. " <>
                "Add `LangChain.NativeTool.tool_search/1` or leave every function undeferred."

        true ->
          :ok
      end
    end

    defp validate_deferred_tools!(_model, _functions, _native_tools), do: :ok

    # Adds options to the request's `:provider_options`, keeping any the caller
    # set through `provider_opts`, whether given as a keyword list or a map.
    defp merge_request_provider_options(opts, []), do: opts

    defp merge_request_provider_options(opts, extra) do
      Keyword.update(opts, :provider_options, extra, fn
        existing when is_list(existing) -> Keyword.merge(existing, extra)
        existing when is_map(existing) -> Map.merge(existing, Map.new(extra))
      end)
    end

    # Models served through Anthropic's Messages API, where tool search blocks
    # and tool references are understood. Bedrock serves Anthropic models under
    # ids starting `anthropic.` or a regional prefix such as `us.anthropic.`.
    @doc false
    @spec anthropic_model?(String.t() | nil) :: boolean()
    def anthropic_model?(model_spec) when is_binary(model_spec) do
      case String.split(model_spec, ":", parts: 2) do
        ["anthropic", _id] -> true
        ["amazon_bedrock", id] -> String.contains?(id, "anthropic.")
        _other -> false
      end
    end

    def anthropic_model?(_model_spec), do: false

    defp maybe_put(opts, _key, nil), do: opts
    defp maybe_put(opts, key, value), do: Keyword.put(opts, key, value)

    # An empty list adds nothing, so req_llm applies its own defaults.
    defp maybe_put_req_opts(opts, req_opts) when req_opts in [nil, []], do: opts
    defp maybe_put_req_opts(opts, req_opts), do: Keyword.put(opts, :req_http_options, req_opts)

    defp merge_provider_opts(opts, nil), do: opts
    defp merge_provider_opts(opts, provider_opts) when provider_opts == %{}, do: opts

    defp merge_provider_opts(opts, provider_opts) when is_map(provider_opts) do
      extra =
        Enum.map(provider_opts, fn {k, v} ->
          key = if is_binary(k), do: String.to_existing_atom(k), else: k
          {key, v}
        end)

      Keyword.merge(opts, extra)
    end

    defp translate_req_llm_error(error) do
      case error do
        %{status: 401} ->
          {:error,
           LangChainError.exception(
             type: "authentication_error",
             message: "Authentication failed",
             original: error
           )}

        %{status: 429} ->
          {:error,
           LangChainError.exception(
             type: "rate_limit_exceeded",
             message: "Rate limit exceeded",
             original: error
           )}

        %{status: 529} ->
          {:error,
           LangChainError.exception(
             type: "overloaded",
             message: "Service overloaded",
             original: error
           )}

        %{status: status} when is_integer(status) and status >= 500 ->
          {:error,
           LangChainError.exception(
             type: "server_error",
             message: "Server error",
             original: error
           )}

        _ ->
          Logger.warning(fn -> "Unhandled error from ReqLLM: #{inspect(error)}" end)

          {:error,
           LangChainError.exception(
             type: "unhandled_error",
             message: "Unhandled error from ReqLLM",
             original: error
           )}
      end
    end

    # ============================================================
    # Outbound Translation: LangChain → ReqLLM
    # ============================================================

    @doc """
    Convert a list of LangChain messages to a `ReqLLM.Context`.

    Tool messages are expanded: a single LangChain `:tool` message (which may carry
    multiple `ToolResult` structs) becomes one `ReqLLM.Message` per result, matching
    the one-result-per-message convention expected by OpenAI-compatible providers.

    Pass the model so tool references are encoded for its provider. On an
    Anthropic model they become `tool_reference` blocks; see
    `message_to_req_llm_messages/2`. Without a model they read as text.
    """
    @spec messages_to_req_llm_context([Message.t()], t() | nil) :: ReqLLM.Context.t()
    def messages_to_req_llm_context(messages, model \\ nil) do
      references? = match?(%ChatReqLLM{}, model) and anthropic_model?(model.model)

      req_llm_messages =
        messages
        |> Enum.flat_map(&message_to_req_llm_messages(&1, references?))

      ReqLLM.Context.new(req_llm_messages)
    end

    @doc """
    Convert a single LangChain `Message` to a list of `ReqLLM.Message` structs.

    Most roles map 1-to-1. The `:tool` role expands to one message per `ToolResult`.

    With `references?` true (an Anthropic model), a result's `:tool_reference`
    parts become `tool_reference` blocks, which make the API load those tools.
    A tool result holding references cannot hold anything else, so the result's
    other parts follow all the tool results as a user message.
    """
    @spec message_to_req_llm_messages(Message.t(), boolean()) :: [ReqLLM.Message.t()]
    def message_to_req_llm_messages(message, references? \\ false)

    def message_to_req_llm_messages(%Message{role: :tool, tool_results: results}, references?)
        when is_list(results) do
      {tool_messages, following} =
        Enum.map_reduce(results, [], fn %ToolResult{} = result, following ->
          {content, others} = tool_result_parts(result.content, references?)

          message = %ReqLLM.Message{
            role: :tool,
            tool_call_id: result.tool_call_id,
            content: content
          }

          {message, following ++ others}
        end)

      case following do
        [] -> tool_messages
        parts -> tool_messages ++ [%ReqLLM.Message{role: :user, content: parts}]
      end
    end

    def message_to_req_llm_messages(
          %Message{role: :assistant, tool_calls: calls} = msg,
          _references?
        )
        when is_list(calls) and calls != [] do
      content = lc_content_to_req_llm(msg.content)
      req_tool_calls = Enum.map(calls, &lc_tool_call_to_req_llm/1)

      [
        %ReqLLM.Message{
          role: :assistant,
          content: content,
          tool_calls: req_tool_calls,
          reasoning_details: reasoning_details(msg)
        }
      ]
    end

    def message_to_req_llm_messages(%Message{role: :assistant} = msg, _references?) do
      content = lc_content_to_req_llm(msg.content)

      [
        %ReqLLM.Message{
          role: :assistant,
          content: content,
          reasoning_details: reasoning_details(msg)
        }
      ]
    end

    def message_to_req_llm_messages(%Message{} = msg, _references?) do
      content = lc_content_to_req_llm(msg.content)
      [%ReqLLM.Message{role: msg.role, content: content}]
    end

    # The details kept in the message's reasoning part, rebuilt as the structs
    # req_llm's encoders read, or nil when there are none or when the
    # message's own thinking parts already carry all of them.
    defp reasoning_details(%Message{content: parts}) when is_list(parts) do
      parts
      |> Enum.flat_map(fn
        %ContentPart{} = part -> stored_reasoning_details(part)
        _other -> []
      end)
      |> Enum.flat_map(&decode_reasoning_detail/1)
      |> case do
        [] ->
          nil

        details ->
          if carried_by_thinking_parts?(details, parts), do: nil, else: details
      end
    end

    defp reasoning_details(_msg), do: nil

    # Reasoning goes back in the order the model produced it. Given details,
    # req_llm's Anthropic encoder builds every thinking block from them and
    # places them all ahead of the message's text and tool calls, so a
    # response that interleaves thinking with text would go back reordered.
    # Given none, it encodes each signed thinking part where it sits in the
    # content. When the thinking parts carry every detail, matched by
    # signature, the parts go back on their own.
    #
    # A detail with no part of its own, such as a redacted block or several
    # streamed blocks merged into one part, sends the details instead: a
    # complete message in another order, rather than one missing a block.
    #
    # Only the Anthropic encoder replays thinking parts. Every other provider's
    # reasoning is rebuilt from the details alone, so its details always go.
    defp carried_by_thinking_parts?(details, parts) do
      signatures =
        for %ContentPart{type: :thinking, options: options} <- parts,
            signature = Keyword.get(options || [], :signature),
            is_binary(signature),
            into: MapSet.new(),
            do: signature

      Enum.all?(details, fn detail ->
        detail.provider == :anthropic and MapSet.member?(signatures, detail.signature)
      end)
    end

    defp stored_reasoning_details(%ContentPart{type: :unsupported, options: options})
         when is_list(options) do
      case Keyword.get(options, :reasoning_details) do
        details when is_list(details) -> details
        _other -> []
      end
    end

    defp stored_reasoning_details(_part), do: []

    # The reasoning part for a response's details, or nil when none can be
    # kept. Each detail is stored as the string-keyed map a JSON round trip
    # would produce anyway, so a reloaded message reads exactly like a fresh
    # one.
    defp reasoning_details_part(details) when is_list(details) do
      case Enum.flat_map(details, &encode_reasoning_detail/1) do
        [] -> nil
        encoded -> ContentPart.new!(%{type: :unsupported, options: [reasoning_details: encoded]})
      end
    end

    defp reasoning_details_part(_details), do: nil

    defp encode_reasoning_detail(%ReqLLM.Message.ReasoningDetails{} = detail) do
      [
        %{
          "text" => detail.text,
          "signature" => detail.signature,
          "encrypted" => detail.encrypted?,
          "provider" => detail.provider && Atom.to_string(detail.provider),
          "format" => detail.format,
          "index" => detail.index,
          "provider_data" => detail.provider_data || %{}
        }
      ]
    end

    defp encode_reasoning_detail(_detail), do: []

    # The provider decides which encoder replays a detail, so a detail whose
    # provider is not a known atom is dropped rather than sent unattributed.
    defp decode_reasoning_detail(%{"provider" => provider} = stored) when is_binary(provider) do
      [
        %ReqLLM.Message.ReasoningDetails{
          text: stored["text"],
          signature: stored["signature"],
          encrypted?: stored["encrypted"] == true,
          provider: String.to_existing_atom(provider),
          format: stored["format"],
          index: stored["index"] || 0,
          provider_data: stored["provider_data"] || %{}
        }
      ]
    rescue
      ArgumentError -> []
    end

    defp decode_reasoning_detail(_stored), do: []

    defp lc_content_to_req_llm(nil), do: []

    defp lc_content_to_req_llm(content) when is_binary(content) do
      [ReqLLM.Message.ContentPart.text(content)]
    end

    defp lc_content_to_req_llm(parts) when is_list(parts) do
      parts
      |> Enum.map(&content_part_to_req_llm/1)
      |> Enum.reject(&is_nil/1)
    end

    @doc """
    Convert a LangChain `ContentPart` to a `ReqLLM.Message.ContentPart`.

    Returns `nil` for unsupported types (they are filtered out of the content list).
    """
    @spec content_part_to_req_llm(ContentPart.t()) :: ReqLLM.Message.ContentPart.t() | nil
    def content_part_to_req_llm(%ContentPart{type: :text, content: text} = part) do
      metadata =
        %{}
        |> put_present(:phase, Map.get(@utterance_to_phase, ContentPart.utterance(part)))
        |> put_present(:cache_control, cache_control(part.options))
        |> put_present(
          :prompt_cache_breakpoint,
          Keyword.get(part.options || [], :prompt_cache_breakpoint)
        )

      ReqLLM.Message.ContentPart.text(text || "", metadata)
    end

    # Anthropic refuses replayed thinking blocks that lack their original
    # signature ("thinking.signature: Field required"), which kills the
    # tool loop. Do what ChatAnthropic does: pass the signature through,
    # and drop unsigned blocks rather than send one the API will reject.
    def content_part_to_req_llm(%ContentPart{type: :thinking, content: text} = part) do
      options = part.options || []

      cond do
        # Thinking that follows a tool search block streams for display only.
        # The block itself goes back as its provider item.
        Keyword.get(options, :stream_only) == true ->
          nil

        is_binary(Keyword.get(options, :signature)) and Keyword.get(options, :signature) != "" ->
          ReqLLM.Message.ContentPart.thinking(text || "", %{
            signature: Keyword.get(options, :signature)
          })

        true ->
          Logger.warning(
            "Thinking ContentPart without signature will be omitted: #{inspect(part)}"
          )

          nil
      end
    end

    def content_part_to_req_llm(%ContentPart{type: :image_url, content: url}) do
      ReqLLM.Message.ContentPart.image_url(url)
    end

    def content_part_to_req_llm(%ContentPart{type: :image, content: b64, options: opts}) do
      media_type = opts |> Keyword.get(:media, :png) |> media_to_mime()
      decoded = Base.decode64!(b64)
      ReqLLM.Message.ContentPart.image(decoded, media_type)
    end

    def content_part_to_req_llm(%ContentPart{type: :file, content: b64, options: opts}) do
      media_type =
        (opts || []) |> Keyword.get(:media, "application/octet-stream") |> media_to_mime()

      filename = (opts || []) |> Keyword.get(:filename, "file")
      decoded = Base.decode64!(b64)
      ReqLLM.Message.ContentPart.file(decoded, filename, media_type)
    end

    def content_part_to_req_llm(%ContentPart{type: :file_url, content: url}) do
      Logger.warning(
        "ContentPart type :file_url is not directly supported by ReqLLM; converting to text URL reference"
      )

      ReqLLM.Message.ContentPart.text("URL: #{url}")
    end

    # The reasoning part goes back as the message's reasoning details, not as
    # content.
    def content_part_to_req_llm(%ContentPart{type: :unsupported, options: options}) do
      unless is_list(options) and Keyword.has_key?(options, :reasoning_details) do
        Logger.warning("Unsupported ContentPart type skipped during ChatReqLLM translation")
      end

      nil
    end

    # A provider item goes back as the provider block it came from. req_llm's
    # encoder for that provider replays it in place, and every other encoder
    # drops it. An item naming a provider req_llm does not know is dropped
    # here.
    def content_part_to_req_llm(%ContentPart{type: :provider_item, options: options} = part) do
      ReqLLM.Message.ContentPart.provider_block(
        String.to_existing_atom(Keyword.get(options || [], :provider, "")),
        ContentPart.provider_item_block(part)
      )
    rescue
      ArgumentError -> nil
    end

    # A tool reference outside an Anthropic tool result has no block of its
    # own. Every deferred function is declared to providers that cannot load
    # by reference, so the reference reads as text. Tool results for Anthropic
    # models are handled in `message_to_req_llm_messages/2`.
    def content_part_to_req_llm(%ContentPart{type: :tool_reference} = part) do
      ReqLLM.Message.ContentPart.text(ContentPart.tool_reference_text(part))
    end

    # A text part's cache options, in the form each req_llm encoder reads from the part's
    # metadata: `cache_control` for Anthropic and `prompt_cache_breakpoint` for the OpenAI
    # Responses API. `cache_control: true` is the default ephemeral block, as in ChatAnthropic.
    defp cache_control(options) do
      case Keyword.get(options || [], :cache_control) do
        true -> %{"type" => "ephemeral"}
        setting when is_map(setting) -> setting
        _other -> nil
      end
    end

    defp put_present(metadata, _key, nil), do: metadata
    defp put_present(metadata, key, value), do: Map.put(metadata, key, value)

    # A tool result's content, and the parts to send after the tool results.
    # Only a result holding tool references for an Anthropic model has any.
    defp tool_result_parts(parts, true = _references?) when is_list(parts) do
      if Enum.any?(parts, &match?(%ContentPart{type: :tool_reference}, &1)) do
        {references, others} =
          Enum.split_with(parts, &match?(%ContentPart{type: :tool_reference}, &1))

        {Enum.map(references, &tool_reference_block/1), tool_result_content_to_req_llm(others)}
      else
        {tool_result_content_to_req_llm(parts), []}
      end
    end

    defp tool_result_parts(content, _references?),
      do: {tool_result_content_to_req_llm(content), []}

    defp tool_reference_block(%ContentPart{type: :tool_reference, content: name}) do
      ReqLLM.Message.ContentPart.provider_block(:anthropic, %{
        "type" => "tool_reference",
        "tool_name" => name
      })
    end

    defp tool_result_content_to_req_llm(nil) do
      [ReqLLM.Message.ContentPart.text("")]
    end

    defp tool_result_content_to_req_llm(content) when is_binary(content) do
      [ReqLLM.Message.ContentPart.text(content)]
    end

    defp tool_result_content_to_req_llm(parts) when is_list(parts) do
      parts
      |> Enum.map(&content_part_to_req_llm/1)
      |> Enum.reject(&is_nil/1)
    end

    defp lc_tool_call_to_req_llm(%ToolCall{call_id: id, name: name, arguments: args} = call) do
      args_json = Jason.encode!(args || %{})

      id
      |> ReqLLM.ToolCall.new(name, args_json)
      |> ReqLLM.ToolCall.put_metadata(req_llm_namespace_metadata(call))
    end

    # A call to a function that OpenAI tool search loaded carries the namespace
    # it was loaded under, and the API rejects the call on replay without it.
    # It is kept in `ToolCall.metadata["namespace"]`, the key
    # `LangChain.ChatModels.ChatOpenAIResponses` uses, so it survives JSON
    # persistence. req_llm carries it as `%{namespace: name}`.
    defp req_llm_namespace_metadata(%ToolCall{metadata: metadata}) do
      case namespace_from_metadata(metadata) do
        nil -> %{}
        namespace -> %{namespace: namespace}
      end
    end

    defp tool_call_namespace_metadata(metadata) do
      case namespace_from_metadata(metadata) do
        nil -> nil
        namespace -> %{"namespace" => namespace}
      end
    end

    defp namespace_from_metadata(%{} = metadata) do
      case Map.get(metadata, "namespace", Map.get(metadata, :namespace)) do
        namespace when is_binary(namespace) and namespace != "" -> namespace
        _other -> nil
      end
    end

    defp namespace_from_metadata(_metadata), do: nil

    @doc """
    Convert a list of LangChain `Function` structs to `ReqLLM.Tool` structs.

    Each tool gets a stub callback — tool execution remains the LLMChain's responsibility.
    """
    @spec functions_to_req_llm_tools([Function.t()] | nil) :: [ReqLLM.Tool.t()]
    def functions_to_req_llm_tools(nil), do: []
    def functions_to_req_llm_tools([]), do: []

    def functions_to_req_llm_tools(functions) when is_list(functions) do
      Enum.map(functions, &function_to_req_llm_tool/1)
    end

    @doc """
    Convert a single `LangChain.Function` to a `ReqLLM.Tool` with a stub callback.

    The stub callback is never invoked in normal LangChain operation — the tool
    definition is only used for schema generation (telling the LLM what tools exist).

    The `:strict` flag is passed through so providers that support it (e.g. OpenAI
    structured outputs) can enforce the parameter schema. A function deferred
    for tool search (`LangChain.Function.deferred?/1`) is marked
    `defer_loading` for Anthropic and OpenAI. Both the `:parameters`
    (list of `LangChain.FunctionParam`) and `:parameters_schema` (raw JSONSchema
    map) forms are supported, mirroring `LangChain.ChatModels.ChatOpenAI`.
    """
    @spec function_to_req_llm_tool(Function.t()) :: ReqLLM.Tool.t()
    def function_to_req_llm_tool(%Function{} = fun) do
      ReqLLM.Tool.new!(
        name: fun.name,
        description: fun.description || "",
        parameter_schema: get_parameter_schema(fun),
        strict: fun.strict,
        provider_options: tool_provider_options(fun),
        callback: fn _ -> {:ok, "stub"} end
      )
    end

    # A deferred function is marked for every provider whose tool search req_llm
    # encodes. Each provider reads only its own key. A namespace applies only to
    # OpenAI, which sends the functions sharing one as a single `namespace` tool.
    defp tool_provider_options(%Function{} = fun) do
      defer_loading = if Function.deferred?(fun), do: true

      anthropic = maybe_put([], :defer_loading, defer_loading)

      openai =
        []
        |> maybe_put(:defer_loading, defer_loading)
        |> maybe_put(:namespace, Function.namespace(fun))
        |> maybe_put(:namespace_description, Function.namespace_description(fun))

      case Enum.reject([anthropic: anthropic, openai: openai], &match?({_provider, []}, &1)) do
        [] -> %{}
        options -> options
      end
    end

    # Build the JSONSchema parameter map for a Function, supporting both the
    # `:parameters` (FunctionParam list) and `:parameters_schema` (raw map) forms.
    # Mirrors the shared Chat Completions `get_parameters/1`.
    @spec get_parameter_schema(Function.t()) :: map()
    defp get_parameter_schema(%Function{parameters: [], parameters_schema: nil}) do
      %{"type" => "object", "properties" => %{}}
    end

    defp get_parameter_schema(%Function{parameters: [], parameters_schema: schema})
         when is_map(schema) do
      schema
    end

    defp get_parameter_schema(%Function{parameters: params}) do
      FunctionParam.to_parameters_schema(params)
    end

    defp media_to_mime(:png), do: "image/png"
    defp media_to_mime(:jpg), do: "image/jpeg"
    defp media_to_mime(:jpeg), do: "image/jpeg"
    defp media_to_mime(:gif), do: "image/gif"
    defp media_to_mime(:webp), do: "image/webp"
    defp media_to_mime(:pdf), do: "application/pdf"
    defp media_to_mime(:text), do: "text/plain"
    defp media_to_mime(s) when is_binary(s), do: s
    defp media_to_mime(_), do: "application/octet-stream"

    # ============================================================
    # Inbound Translation: ReqLLM → LangChain
    # ============================================================

    @doc """
    Convert a `ReqLLM.Response` to a `LangChain.Message`.
    """
    @spec do_process_response(t(), ReqLLM.Response.t()) ::
            Message.t() | {:error, LangChainError.t()}
    def do_process_response(%ChatReqLLM{} = _model, %ReqLLM.Response{error: error})
        when not is_nil(error) do
      {:error,
       LangChainError.exception(
         type: "api_error",
         message: "API returned an error",
         original: error
       )}
    end

    # A refusal can arrive with no content block at all (Anthropic answers
    # `stop_reason: "refusal"` with `content: []`), and req_llm then reports no
    # message. It is still the model's reply, so it becomes an empty assistant
    # message with the `:content_filtered` status and the provider's stop
    # details, which `LangChain.Chains.LLMChain` ends the run on as a
    # `"content_filtered"` error while keeping the message.
    def do_process_response(
          %ChatReqLLM{} = _model,
          %ReqLLM.Response{message: nil, finish_reason: :content_filter} = response
        ) do
      %{role: :assistant, content: [], status: :content_filtered}
      |> Utils.conditionally_add_to_map(
        :metadata,
        provider_message_metadata(response.provider_meta)
      )
      |> Message.new()
      |> TokenUsage.set_wrapped(translate_usage(response.usage))
      |> unwrap_message()
    end

    def do_process_response(%ChatReqLLM{} = _model, %ReqLLM.Response{message: nil}) do
      {:error,
       LangChainError.exception(
         type: "unexpected_response",
         message: "Response contained no message"
       )}
    end

    def do_process_response(%ChatReqLLM{} = _model, %ReqLLM.Response{} = response) do
      content_parts =
        response.message.content
        |> translate_response_content()
        |> attach_reasoning_signature(response.message)
        |> append_reasoning_details_part(response.message)

      status = message_status(response.finish_reason, response.provider_meta)
      tool_calls = translate_response_tool_calls(response.message.tool_calls, status)
      usage = translate_usage(response.usage)

      %{
        role: :assistant,
        content: content_parts,
        tool_calls: tool_calls,
        status: status
      }
      |> Utils.conditionally_add_to_map(
        :metadata,
        response.provider_meta
        |> provider_message_metadata()
        |> turn_open_metadata(response.provider_meta)
      )
      |> Message.new()
      |> TokenUsage.set_wrapped(usage)
      |> unwrap_message()
    end

    defp append_reasoning_details_part(parts, %ReqLLM.Message{reasoning_details: details}) do
      case reasoning_details_part(details) do
        nil -> parts
        part -> parts ++ [part]
      end
    end

    defp unwrap_message({:ok, message}), do: message

    defp unwrap_message({:error, %Ecto.Changeset{} = changeset}) do
      {:error, LangChainError.exception(changeset)}
    end

    # In non-streaming responses the signature lives on the message's
    # reasoning_details, not on the thinking content part. Copy it over so
    # tool-loop replays send a signed block.
    #
    # A response can carry several thinking blocks (adaptive and interleaved
    # thinking). Each one has its own signature, and Anthropic rejects a replay
    # where any block carries another block's signature. Each thinking part
    # takes the signature of the detail holding the same thinking text, and
    # each detail is used once, in order, so blocks with identical text pair by
    # position. A part with no matching detail stays unsigned rather than take
    # another block's signature. A lone thinking part takes the first
    # signature, the shape of a provider that reports a single detail.
    defp attach_reasoning_signature(parts, %ReqLLM.Message{reasoning_details: details})
         when is_list(details) do
      case Enum.count(parts, &match?(%ContentPart{type: :thinking}, &1)) do
        1 ->
          signature = Enum.find_value(details, &detail_signature/1)

          Enum.map(parts, fn
            %ContentPart{type: :thinking} = part -> put_thinking_signature(part, signature)
            part -> part
          end)

        _count ->
          sign_thinking_parts_by_text(parts, details)
      end
    end

    defp attach_reasoning_signature(parts, _message), do: parts

    defp sign_thinking_parts_by_text(parts, details) do
      {signed, _unused} =
        Enum.map_reduce(parts, details, fn
          %ContentPart{type: :thinking} = part, remaining ->
            case Enum.split_while(remaining, &(not same_thinking_text?(&1, part))) do
              {before, [detail | rest]} ->
                {put_thinking_signature(part, detail_signature(detail)), before ++ rest}

              {_no_match, []} ->
                {part, remaining}
            end

          part, remaining ->
            {part, remaining}
        end)

      signed
    end

    defp same_thinking_text?(%{text: detail_text}, %ContentPart{content: part_text}),
      do: (detail_text || "") == (part_text || "")

    defp same_thinking_text?(_detail, _part), do: false

    defp put_thinking_signature(%ContentPart{} = part, nil), do: part

    defp put_thinking_signature(%ContentPart{options: opts} = part, signature) do
      if Keyword.has_key?(opts || [], :signature) do
        part
      else
        %ContentPart{part | options: Keyword.put(opts || [], :signature, signature)}
      end
    end

    defp detail_signature(%{signature: signature}) when is_binary(signature) and signature != "",
      do: signature

    defp detail_signature(_detail), do: nil

    # A provider block becomes a provider item naming its provider, or nil when
    # the block has no provider or is not a map.
    defp provider_item_from_block(%ReqLLM.Message.ContentPart{
           type: :provider_block,
           data: block,
           metadata: %{provider: provider}
         })
         when is_map(block) and is_atom(provider) and not is_nil(provider) do
      ContentPart.provider_item!(Atom.to_string(provider), stringify_keys(block))
    end

    defp provider_item_from_block(other) do
      Logger.warning("Provider block without a provider skipped: #{inspect(other)}")
      nil
    end

    # Provider blocks come from decoded JSON and have string keys. Normalizing
    # keeps a block built in code the same shape as one reloaded from storage.
    defp stringify_keys(%{} = map),
      do: Map.new(map, fn {k, v} -> {to_string(k), stringify_keys(v)} end)

    defp stringify_keys(list) when is_list(list), do: Enum.map(list, &stringify_keys/1)
    defp stringify_keys(value), do: value

    defp phase_from_part_metadata(%{phase: phase}) when is_binary(phase), do: phase
    defp phase_from_part_metadata(_meta), do: nil

    defp put_utterance_from_phase(%ContentPart{} = part, phase) do
      case Map.get(@phase_to_utterance, phase) do
        nil -> part
        utterance -> ContentPart.put_utterance(part, utterance)
      end
    end

    defp translate_response_content(nil), do: []
    defp translate_response_content([]), do: []

    defp translate_response_content(parts) when is_list(parts) do
      parts
      |> Enum.map(&req_llm_content_part_to_lc/1)
      |> Enum.reject(&is_nil/1)
    end

    defp req_llm_content_part_to_lc(%ReqLLM.Message.ContentPart{
           type: :text,
           text: text,
           metadata: meta
         }) do
      text
      |> Kernel.||("")
      |> ContentPart.text!()
      |> put_utterance_from_phase(phase_from_part_metadata(meta))
    end

    defp req_llm_content_part_to_lc(%ReqLLM.Message.ContentPart{
           type: :thinking,
           text: text,
           metadata: meta
         }) do
      signature = (meta || %{})[:signature]
      opts = if signature, do: [signature: signature], else: []
      ContentPart.new!(%{type: :thinking, content: text, options: opts})
    end

    defp req_llm_content_part_to_lc(%ReqLLM.Message.ContentPart{type: :image_url, url: url}) do
      ContentPart.new!(%{type: :image_url, content: url})
    end

    defp req_llm_content_part_to_lc(%ReqLLM.Message.ContentPart{
           type: :image,
           data: data,
           media_type: media_type
         }) do
      ContentPart.new!(%{
        type: :image,
        content: Base.encode64(data),
        options: [media: media_type]
      })
    end

    defp req_llm_content_part_to_lc(%ReqLLM.Message.ContentPart{
           type: :file,
           data: data,
           media_type: media_type,
           filename: filename
         }) do
      ContentPart.new!(%{
        type: :file,
        content: Base.encode64(data),
        options: [media: media_type, filename: filename]
      })
    end

    defp req_llm_content_part_to_lc(%ReqLLM.Message.ContentPart{type: :provider_block} = part) do
      provider_item_from_block(part)
    end

    defp req_llm_content_part_to_lc(other) do
      Logger.warning("Unknown ReqLLM ContentPart type skipped: #{inspect(other)}")
      nil
    end

    defp translate_response_tool_calls(nil, _status), do: nil
    defp translate_response_tool_calls([], _status), do: nil

    # A response cut off by its provider can end partway through a call's
    # arguments. In a truncated response, a call whose arguments do not parse
    # stays incomplete with the text it received, rather than becoming a
    # complete call with no arguments that could be run.
    defp translate_response_tool_calls(tool_calls, status) when is_list(tool_calls) do
      Enum.map(tool_calls, fn %ReqLLM.ToolCall{
                                id: id,
                                function: %{name: name, arguments: args_json}
                              } = req_llm_call ->
        {call_status, arguments} =
          case Jason.decode(args_json || "{}") do
            {:ok, map} when is_map(map) ->
              {:complete, map}

            _unparsed when status in [:length, :content_filtered] ->
              {:incomplete, args_json}

            _unparsed ->
              {:complete, %{}}
          end

        %{
          type: :function,
          status: call_status,
          call_id: id,
          name: name,
          arguments: arguments
        }
        |> Utils.conditionally_add_to_map(
          :metadata,
          tool_call_namespace_metadata(ReqLLM.ToolCall.metadata(req_llm_call))
        )
        |> ToolCall.new!()
      end)
    end

    @doc """
    Translate a `req_llm` `finish_reason` atom to a `LangChain.Message` status atom.
    """
    @spec translate_finish_reason(atom() | nil) :: atom()
    def translate_finish_reason(:stop), do: :complete
    def translate_finish_reason(:tool_calls), do: :complete
    def translate_finish_reason(:length), do: :length
    def translate_finish_reason(:content_filter), do: :content_filtered
    def translate_finish_reason(:cancelled), do: :complete
    # A response that did not finish. A turn paused by a server tool is also
    # reported as `:incomplete`; its stop reason identifies it where the
    # message is built, and it becomes `:complete` there.
    def translate_finish_reason(:incomplete), do: :length
    def translate_finish_reason(:error), do: :complete
    def translate_finish_reason(:unknown), do: :complete
    def translate_finish_reason(nil), do: :complete

    def translate_finish_reason(other) do
      Logger.warning("Unknown finish_reason from ReqLLM: #{inspect(other)}")
      :complete
    end

    @doc """
    Translate a `req_llm` usage map to a `LangChain.TokenUsage` struct.

    req_llm hands every provider's usage over as a complete snapshot of the
    message so far, and a provider may report more than one over a stream.
    Anthropic reports two, one opening the message and one closing it, which
    `TokenUsage.add/2` combines by keeping the larger count per class.

    An unreported class arrives normalized to zero rather than omitted, so the
    derived `:total_tokens` a snapshot carries describes only that snapshot.
    Read a combined total from `TokenUsage.total/1`.
    """
    @spec translate_usage(map() | nil) :: TokenUsage.t() | nil
    def translate_usage(nil), do: nil

    def translate_usage(usage) when is_map(usage) do
      input = usage[:input_tokens] || 0
      output = usage[:output_tokens] || 0

      case TokenUsage.new(%{input: input, output: output, raw: usage}) do
        {:ok, token_usage} -> token_usage
        _ -> nil
      end
    end

    # ReqLLM model specs are `"provider:model_id"` (e.g. `"anthropic:claude-..."`),
    # so the provider varies per call and can't be a static `provider/0`. Derive it
    # from the spec prefix for telemetry (`"anthropic"`, `"openai"`, `"ollama"`, ...
    # already map correctly through `ProviderMapping`). Returns `nil` when the spec
    # carries no recognizable provider prefix.
    @spec provider_from_model_spec(String.t() | nil) :: String.t() | nil
    defp provider_from_model_spec(model) when is_binary(model) do
      case String.split(model, ":", parts: 2) do
        [provider, _model_id] when provider != "" -> provider
        _ -> nil
      end
    end

    defp provider_from_model_spec(_), do: nil
  end
end
