defmodule LangChain.Chains.LLMChain do
  @moduledoc """
  Define an LLMChain. This is the heart of the LangChain library.

  The chain deals with tools, a tool map, delta tracking, tracking the messages
  exchanged during a run, the last_message tracking, conversation messages, and
  verbose logging. Messages and tool results support multi-modal ContentParts,
  enabling richer responses (text, images, files, thinking, etc.). ToolResult
  content can be a list of ContentParts. The chain also supports
  `async_tool_timeout` and improved fallback handling.

  ## Callbacks

  Callbacks are fired as specific events occur in the chain as it is running.
  The set of events are defined in `LangChain.Chains.ChainCallbacks`.

  To be notified of an event you care about, register a callback handler with
  the chain. Multiple callback handlers can be assigned.

  Callbacks can be registered on the chain or directly on the chat model, and
  both fire. The difference is the arguments they receive. A handler registered
  on the chain is given the chain as its first argument; a handler registered on
  the chat model is fired by the model and receives only the event's argument:

      # on the chain
      LLMChain.add_callback(chain, %{on_llm_ratelimit_info: fn _chain, headers -> ... end})

      # on the model
      ChatOpenAI.new!(%{callbacks: [%{on_llm_ratelimit_info: fn headers -> ... end}]})

  For the LLM-level events, the chain forwards its own handlers down to the
  model for the duration of a run. Handlers already assigned to the model are
  kept, so both sets run.

  ### Registering a callback handler

  A handler is a map with key name for the callback to fire. A function is
  assigned to the map key. Refer to the documentation for each function as they
  arguments vary.

  If we want to be notified when an LLM Assistant chat response message has been
  processed and it is complete, this is how we could receive that event in our
  running LiveView:

      live_view_pid = self()

      handler = %{
        on_message_processed: fn _chain, message ->
          send(live_view_pid, {:new_assistant_response, message})
        end
      }

      LLMChain.new!(%{...})
      |> LLMChain.add_callback(handler)
      |> LLMChain.run()

  In the LiveView, a `handle_info` function executes with the received message.

  ## Fallbacks

  When running a chain, the `:with_fallbacks` option can be used to provide a
  list of fallback chat models to try when a failure is encountered.

  When working with language models, you may often encounter issues from the
  underlying APIs, whether these be rate limiting, downtime, or something else.
  Therefore, as you go to move your LLM applications into production it becomes
  more and more important to safeguard against these. That's what fallbacks are
  designed to provide.

  A **fallback** is an alternative plan that may be used in an emergency.

  A `before_fallback` function can be provided to alter or return a different
  chain to use with the fallback LLM model. This is important because often, the
  prompts needed for will differ for a fallback LLM. This means if your OpenAI
  completion fails, a different prompt may be needed when retrying it with an
  Anthropic fallback.

  ### Fallback for LLM API Errors

  This is perhaps the most common use case for fallbacks. A request to an LLM
  API can fail for a variety of reasons - the API could be down, you could have
  hit rate limits, any number of things. Therefore, using fallbacks can help
  protect against these types of failures.

  ## Fallback Examples

  A simple fallback that tries a different LLM chat model

      fallback_llm = ChatAnthropic.new!(%{stream: false})

      {:ok, updated_chain} =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_system!("OpenAI system prompt"))
        |> LLMChain.add_message(Message.new_user!("Why is the sky blue?"))
        |> LLMChain.run(with_fallbacks: [fallback_llm])

  Note the `with_fallbacks: [fallback_llm]` option when running the chain.

  This example uses the `:before_fallback` option to provide a function that can
  modify or return an alternate chain when used with a certain LLM. Also note
  the utility function `LangChain.Utils.replace_system_message!/2` is used for
  swapping out the system message when falling back to a different LLM.

      fallback_llm = ChatAnthropic.new!(%{stream: false})

      {:ok, updated_chain} =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_system!("OpenAI system prompt"))
        |> LLMChain.add_message(Message.new_user!("Why is the sky blue?"))
        |> LLMChain.run(
          with_fallbacks: [fallback_llm],
          before_fallback: fn chain ->
            case chain.llm do
              %ChatAnthropic{} ->
                # replace the system message
                %LLMChain{
                  chain
                  | messages:
                      Utils.replace_system_message!(
                        chain.messages,
                        Message.new_system!("Anthropic system prompt")
                      )
                }

              _open_ai ->
                chain
            end
          end
        )

  See `LangChain.Chains.LLMChain.run/2` for more details.

  ## Run Until Tool Used

  The `run_until_tool_used/3` function makes it easy to instruct an LLM to use a
  set of tools and then call a specific tool to present the results. This is
  particularly useful for complex workflows where you want the LLM to perform
  multiple operations and then finalize with a specific action.

  This works well for receiving a final structured output after multiple tools
  are used.

  When the specified tool is successfully called, the chain stops processing and
  returns the result. This prevents unnecessary additional LLM calls and
  provides a clear termination point for your workflow.

      {:ok, %LLMChain{} = updated_chain, %ToolResult{} = tool_result} =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_tools([special_search, report_results])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("..."))
        |> LLMChain.run_until_tool_used("final_summary")

  The function returns a tuple with three elements:
  - `:ok` - Indicating success
  - The updated chain with all messages and tool calls
  - The specific tool result that matched the requested tool name

  ### Using Multiple Tool Names

  You can also provide a list of tool names to stop when any one of them is called:

      {:ok, %LLMChain{} = updated_chain, %ToolResult{} = tool_result} =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_tools([search_tool, summary_tool, report_tool])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("..."))
        |> LLMChain.run_until_tool_used(["summary_tool", "report_tool"])

  This variant is useful when you have multiple tools that could serve as valid
  endpoints for your workflow, and you want the LLM to choose the most appropriate
  one based on the context.

  To prevent runaway function calls, a default `max_runs` value of 25 is set.
  You can adjust this as needed:

      # Allow up to 50 runs before timing out
      LLMChain.run_until_tool_used(chain, "final_summary", max_runs: 50)

  The function also supports fallbacks, allowing you to gracefully handle LLM
  failures:

      LLMChain.run_until_tool_used(chain, "final_summary",
        max_runs: 10,
        with_fallbacks: [fallback_llm],
        before_fallback: fn chain ->
          # Modify chain before using fallback LLM
          chain
        end
      )

  See `LangChain.Chains.LLMChain.run_until_tool_used/3` for more details.

  ## Async Tool Timeout

  When tools are defined with `async: true`, they execute in parallel using Elixir's
  `Task.async/1`. The `async_tool_timeout` setting controls how long to wait for
  these parallel tasks to complete.

  **Important**: This timeout only applies to tools with `async: true`. Synchronous
  tools (the default) run inline and are not subject to this timeout.

  ### Default Behavior

  The default is `:infinity`, meaning async tools can run indefinitely. This is
  appropriate for human-interactive agents where the user can manually stop
  execution if needed.

  For automated or unattended agents, consider setting a finite timeout.

  ### Configuration Levels

  Timeout can be configured at three levels (highest precedence first):

  1. **Chain-level** - Set when creating an LLMChain:

         LLMChain.new!(%{
           llm: model,
           async_tool_timeout: 10 * 60 * 1000  # 10 minutes
         })

  2. **Application-level** - Set in config/runtime.exs:

         config :langchain, async_tool_timeout: 5 * 60 * 1000  # 5 minutes

  3. **Library default** - `:infinity` (no timeout)

  ### When to Use Async Tools

  Mark a tool as `async: true` when:
  - The operation may take significant time (web requests, file processing)
  - Multiple such operations can run in parallel safely
  - The tool has no side effects that depend on ordering

  Each async call fires `:on_tool_execution_completed` (or
  `:on_tool_execution_failed`) as soon as its own Task finishes, so a quick
  async call reports promptly even when it shares a batch with a slow one.
  Sync calls run one at a time after every async call in the batch is done,
  so a sync tool never runs while another call of its batch is in flight.
  Marking quick, read-only tools `async: true` lets them report without
  waiting on the rest of the batch.

      Function.new!(%{
        name: "web_search",
        async: true,  # Enables parallel execution
        function: fn args, ctx -> ... end
      })

  ### Timeout Values

  - `:infinity` - No timeout (wait forever)
  - Integer - Milliseconds (e.g., `300_000` for 5 minutes)

  ## Failure Limits

  A chain stops with an `"exceeded_failure_count"` error, and fires
  `:on_retries_exceeded`, once too many rounds in a row have failed. The check
  runs before each LLM call.

  - `:max_retry_count` (default `3`) - Consecutive failed rounds allowed. A tool
    round fails when any of its results is an error. An LLM response a message
    processor rejects also fails. A clean tool round, or an assistant message that
    is not tool related, resets the count.

  - `:max_refusal_count` (default `nil`) - Consecutive refusal rounds allowed: tool
    rounds whose errors are all refusals, calls turned down before they changed
    anything (see `LangChain.Message.ToolResult`). With `nil`, a refusal round
    counts as a failed round. When set, refusal rounds are counted apart and stop
    the chain with the message `"Exceeded max refusal count"`.

  When `:max_refusal_count` is set, a round with any error that is not a refusal
  counts against `:max_retry_count` and leaves the refusal count as it is. A
  refusal round leaves the failure count as it is. A chain therefore makes at
  most `max_retry_count + max_refusal_count - 1` failing rounds in a row before
  it stops.

  """
  use Ecto.Schema
  import Ecto.Changeset
  require Logger
  alias LangChain.Callbacks
  alias LangChain.Chains.ChainCallbacks
  alias LangChain.PromptTemplate
  alias __MODULE__
  alias LangChain.Message
  alias LangChain.Message.ContentPart
  alias LangChain.Message.ToolCall
  alias LangChain.Message.ToolResult
  alias LangChain.MessageDelta
  alias LangChain.Function
  alias LangChain.TokenUsage
  alias LangChain.LangChainError
  alias LangChain.Utils
  alias LangChain.NativeTool
  alias LangChain.Chains.LLMChain.Modes

  @primary_key false
  embedded_schema do
    field :llm, :any, virtual: true
    field :verbose, :boolean, default: false
    # verbosely log each delta message.
    field :verbose_deltas, :boolean, default: false
    field :tools, {:array, :any}, default: [], virtual: true
    # set and managed privately through tools
    field :_tool_map, :map, default: %{}, virtual: true

    # List of `Message` structs for creating the conversation with the LLM.
    field :messages, {:array, :any}, default: [], virtual: true

    # Custom context data made available to tools when executed.
    # Could include information like account ID, user data, etc.
    field :custom_context, :any, virtual: true

    # A set of message pre-processors to execute on received messages.
    field :message_processors, {:array, :any}, default: [], virtual: true

    # The maximum consecutive LLM response failures permitted before failing the
    # process.
    field :max_retry_count, :integer, default: 3
    # Internal failure count tracker. Is reset on a successful assistant
    # response.
    field :current_failure_count, :integer, default: 0
    # The maximum consecutive refusal rounds (tool rounds whose errors are all
    # refusals) permitted before failing the process. When nil, a refusal round
    # counts as a failure.
    field :max_refusal_count, :integer
    # Internal refusal count tracker. Only used when max_refusal_count is set.
    field :current_refusal_count, :integer, default: 0

    # Track the current merged `%MessageDelta{}` struct received when streamed.
    # Set to `nil` when there is no current delta being tracked. This happens
    # when the final delta is received that completes the message. At that point,
    # the delta is converted to a message and the delta is set to nil. An LLM
    # call neither starts nor finishes with a delta attached, so a delta never
    # outlives the call that produced it.
    field :delta, :any, virtual: true

    # Track the last `%Message{}` received in the chain.
    field :last_message, :any, virtual: true
    # Internally managed. The list of exchanged messages during a `run` function
    # execution. A single run can result in a number of newly created messages.
    # It generates an Assistant message with one or more ToolCalls, the message
    # with tool results where some of them may have failed, requiring the LLM to
    # try again. This list tracks the full set of exchanged messages during a
    # single run.
    field :exchanged_messages, {:array, :any}, default: [], virtual: true
    # Track if the state of the chain expects a response from the LLM. This
    # happens after sending a user message, when a tool_call is received, or
    # when we've provided a tool response and the LLM needs to respond.
    field :needs_response, :boolean, default: false

    # The timeout for async tool execution. An async Task execution is used when
    # running a tool that has `async: true` set. Accepts an integer (milliseconds)
    # or :infinity. Defaults to :infinity for human-interactive use cases.
    # Configure via Application.get_env(:langchain, :async_tool_timeout).
    field :async_tool_timeout, :any, virtual: true

    # A list of maps for callback handlers
    field :callbacks, {:array, :map}, default: []
  end

  # default to infinity for human-interactive use cases
  @default_task_await_timeout :infinity

  # Get the async tool timeout from application config or use library default
  defp default_async_tool_timeout do
    Application.get_env(:langchain, :async_tool_timeout, @default_task_await_timeout)
  end

  @type t :: %LLMChain{}

  @typedoc """
  The expected return types for a Message processor function. When successful,
  it returns a `:cont` with an Message to use as a replacement. When it
  fails, a `:halt` is returned along with an updated `LLMChain.t()` and a new
  user message to be returned to the LLM reporting the error.
  """
  @type processor_return :: {:cont, Message.t()} | {:halt, t(), Message.t()}

  @typedoc """
  A message processor is an arity 2 function that takes an
  `LangChain.Chains.LLMChain` and a `LangChain.Message`. It is used to
  "pre-process" the received message from the LLM. Processors can be chained
  together to perform a sequence of transformations.

  The return of the processor is a tuple with a keyword and a message. The
  keyword is either `:cont` or `:halt`. If `:cont` is returned, the
  message is used as the next message in the chain. If `:halt` is returned, the
  halting message is returned to the LLM as an error and no further processors
  will handle the message.

  An example of this is the `LangChain.MessageProcessors.JsonProcessor` which
  parses the message content as JSON and returns the parsed data as a map. If
  the content is not valid JSON, the processor returns a halting message with an
  error message for the LLM to respond to.
  """
  @type message_processor :: (t(), Message.t() -> processor_return())

  @create_fields [
    :llm,
    :tools,
    :custom_context,
    :max_retry_count,
    :max_refusal_count,
    :callbacks,
    :verbose,
    :verbose_deltas,
    :async_tool_timeout
  ]
  @required_fields [:llm]

  @doc """
  Start a new LLMChain configuration.

      {:ok, chain} = LLMChain.new(%{
        llm: %ChatOpenAI{model: "gpt-3.5-turbo", stream: true},
        messages: [%Message.new_system!("You are a helpful assistant.")]
      })
  """
  @spec new(attrs :: map()) :: {:ok, t} | {:error, Ecto.Changeset.t()}
  def new(attrs \\ %{}) do
    %LLMChain{}
    |> cast(attrs, @create_fields)
    |> common_validation()
    |> apply_action(:insert)
  end

  @doc """
  Start a new LLMChain configuration and return it or raise an error if invalid.

      chain = LLMChain.new!(%{
        llm: %ChatOpenAI{model: "gpt-3.5-turbo", stream: true},
        messages: [%Message.new_system!("You are a helpful assistant.")]
      })
  """
  @spec new!(attrs :: map()) :: t() | no_return()
  def new!(attrs \\ %{}) do
    case new(attrs) do
      {:ok, chain} ->
        chain

      {:error, changeset} ->
        raise LangChainError, changeset
    end
  end

  def common_validation(changeset) do
    changeset
    |> validate_required(@required_fields)
    |> validate_number(:max_refusal_count, greater_than: 0)
    |> Utils.validate_llm_is_struct()
    |> build_tools_map_from_tools()
  end

  @doc false
  def build_tools_map_from_tools(changeset) do
    tools = get_field(changeset, :tools, [])

    # get a list of all the tools indexed into a map by name
    fun_map =
      Enum.reduce(tools, %{}, fn f, acc ->
        Map.put(acc, f.name, f)
      end)

    put_change(changeset, :_tool_map, fun_map)
  end

  @doc """
  Add a tool to an LLMChain.
  """
  @spec add_tools(t(), NativeTool.t() | Function.t() | [Function.t()]) :: t() | no_return()
  def add_tools(%LLMChain{tools: existing} = chain, tools) do
    updated = existing ++ List.wrap(tools)

    chain
    |> change()
    |> cast(%{tools: updated}, [:tools])
    |> build_tools_map_from_tools()
    |> apply_action!(:update)
  end

  @doc """
  Register a set of processors to be applied to received assistant messages.
  """
  @spec message_processors(t(), [message_processor()]) :: t()
  def message_processors(%LLMChain{} = chain, processors) do
    %LLMChain{chain | message_processors: processors}
  end

  @doc """
  Execute a single LLM call step.

  This is the core primitive that modes use to call the LLM. It:

  1. Sends the chain's messages and tools to the LLM
  2. Processes the LLM's response (message or streaming deltas)
  3. Adds the response to the chain's messages
  4. Sets `needs_response` based on whether the model's turn is still open:
     tool calls are pending, or the assistant message leaves the turn open (see
     `LangChain.Message.continues_turn?/1`)

  Returns `{:ok, updated_chain}` or `{:error, chain, reason}`.

  This function does NOT execute tool calls — use `execute_tool_calls/1` for that.

  ## Usage in Custom Modes

      def run(chain, opts) do
        case LLMChain.execute_step(chain) do
          {:ok, updated_chain} ->
            updated_chain = LLMChain.execute_tool_calls(updated_chain)
            if updated_chain.needs_response, do: run(updated_chain, opts), else: {:ok, updated_chain}

          {:error, _chain, _reason} = error ->
            error
        end
      end

  """
  @spec execute_step(t()) :: {:ok, t()} | {:error, t(), LangChainError.t()}
  def execute_step(%LLMChain{} = chain) do
    do_run(chain)
  end

  @doc """
  Run the chain on the LLM using messages and any registered functions. This
  formats the request for a ChatLLMChain where messages are passed to the API.

  When successful, it returns `{:ok, updated_chain}`

  ## Options

  - `:mode` - It defaults to run the chain one time, stopping after receiving a
    response from the LLM. Supports `:until_success`, `:while_needs_response`,
    `:step`, or a module implementing the `LangChain.Chains.LLMChain.Mode`
    behaviour.

  - `mode: :until_success` - (for non-interactive processing done by the LLM
    where it may repeatedly fail and need to re-try) Repeatedly evaluates a
    received message through any message processors, returning any errors to the
    LLM until it either succeeds or exceeds the `max_retry_count`. This includes
    evaluating received `ToolCall`s until they succeed. If an LLM makes 3
    ToolCalls in a single message and 2 succeed while 1 fails, the success
    responses are returned to the LLM with the failure response of the remaining
    `ToolCall`, giving the LLM an opportunity to resend the failed `ToolCall`,
    and only the failed `ToolCall` until it succeeds or exceeds the
    `max_retry_count`. In essence, once we have a successful response from the
    LLM, we don't return any more to it and don't want any further responses.
    An assistant message that leaves the turn open (see
    `LangChain.Message.continues_turn?/1`) is not a response, so the LLM is
    called again. Bounded by `:max_runs`, which defaults to 25.

  - `mode: :while_needs_response` - (for interactive chats that make
    `ToolCalls`) Repeatedly evaluates functions and submits to the LLM so long
    as we still expect to get a response. Best fit for conversational LLMs where
    a `ToolResult` is used by the LLM to continue. After all `ToolCall` messages
    are evaluated, the `ToolResult` messages are returned to the LLM giving it
    an opportunity to use the `ToolResult` information in an assistant response
    message. In essence, this mode always gives the LLM the last word.

    An assistant message that leaves the turn open is not the last word, so
    the LLM is called again rather than the run ending on it. That is a
    message the provider reported as not ending the turn, or one whose text is
    entirely narration (the model saying what it is about to do). See
    `LangChain.Message.continues_turn?/1`.

    The loop is bounded by `:max_runs`, the number of LLM calls allowed in one
    run. It defaults to 25. When exceeded, a
    `%LangChainError{type: "exceeded_max_runs"}` is returned.

  - `mode: :step` - (for step-by-step execution control) Executes one step of
    the chain: makes an LLM call, processes the message, executes any tool
    calls, and then stops. This allows the caller to inspect messages and
    modify the chain between steps before deciding whether to continue by
    calling `run` again. Perfect for scenarios where you need to examine
    each message, update context, or modify the chain state before proceeding.

  - `mode: MyCustomMode` - Pass a module implementing the
    `LangChain.Chains.LLMChain.Mode` behaviour to use a custom execution loop.
    The module's `run/2` callback receives the chain and the full opts keyword
    list.

  - `should_continue?` - (for automated stepped execution with conditional
    stopping) Needs to be used with `mode: :step`, this option accepts a function
    that receives the updated chain after each step and returns a boolean
    indicating whether to continue. This internally handles the loop logic,
    making stepped execution more streamlined for scenarios where you need
    to inspect the chain state to determine when to stop (e.g., max iterations,
    completion conditions, error thresholds). The function signature is
    `(LLMChain.t() -> boolean())`.

  - `with_fallbacks: [...]` - Provide a list of chat models to use as a fallback
    when one fails. This helps a production system remain operational when an
    API limit is reached, an LLM service is overloaded or down, or something
    else new an exciting goes wrong.

    When all fallbacks fail, a `%LangChainError{type: "all_fallbacks_failed"}`
    is returned in the error response.

  - `before_fallback: fn chain -> modified_chain end` - A `before_fallback`
    function is called before the LLM call is made. **NOTE: When provided, it
    also fires for the first attempt.** This allows a chain to be modified or
    replaced before running against the configured LLM. This is helpful, for
    example, when a different system prompt is needed for Anthropic vs OpenAI.

  ## Mode Examples

  **Use Case**: A chat with an LLM where functions are available to the LLM:

      LLMChain.run(chain, mode: :while_needs_response)

  This will execute any LLM called functions, returning the result to the LLM,
  and giving it a chance to respond to the results.

  **Use Case**: An application that exposes a function to the LLM, but we want
  to stop once the function is successfully executed. When errors are
  encountered, the LLM should be given error feedback and allowed to try again.

      LLMChain.run(chain, mode: :until_success)

  **Use Case**: Automated stepped execution with a continuation function.
  When you want step-by-step control but prefer the loop to be handled
  internally based on a condition function.

      should_continue_fn = fn updated_chain ->
        # Continue while we need a response and haven't hit max iterations
        updated_chain.needs_response && Enum.count(updated_chain.exchanged_messages) < 10
      end

      {:ok, final_chain} = LLMChain.run(chain, mode: :step, should_continue?: should_continue_fn)

  **Use Case**: Step-by-step execution where you need control of the loop.
  In case you want to inspect the result of each step and decide whether to
  continue or not, This is useful for debugging, to stop when you receive a
  signal of a guardrail or a specific condition.

      {:ok, updated_chain} = LLMChain.run(chain, mode: :step)
      # Inspect the result, check tool calls, etc.
      if should_continue?(updated_chain) do
        # Optionally modify the chain before continuing
        modified_chain = updated_chain
          |> LLMChain.update_custom_context(%{iteration_count: get_iteration_count() + 1})
          |> LLMChain.add_message(Message.new_user!("Continue with the next step"))

        {:ok, final_chain} = LLMChain.run(modified_chain, mode: :step)
      end

  **Use Case**: Custom execution mode:

      LLMChain.run(chain, mode: MyApp.Modes.Custom)

  """
  @spec run(t(), Keyword.t()) ::
          {:ok, t()}
          | {:ok, t(), term()}
          | {:pause, t()}
          | {:interrupt, t(), term()}
          | {:error, t(), LangChainError.t()}
  def run(chain, opts \\ [])

  def run(%LLMChain{} = chain, opts) do
    try do
      raise_on_obsolete_run_opts(opts)
      raise_when_no_messages(chain)
      initial_run_logging(chain)

      # clear the set of exchanged messages.
      chain = clear_exchanged_messages(chain)

      # determine which function to run based on the mode.
      function_to_run =
        case Keyword.get(opts, :mode, nil) do
          nil ->
            &do_run/1

          :while_needs_response ->
            fn chain ->
              Modes.WhileNeedsResponse.run(chain, opts)
            end

          :until_success ->
            fn chain ->
              Modes.UntilSuccess.run(chain, opts)
            end

          :step ->
            fn chain ->
              Modes.Step.run(chain, opts)
            end

          # When "mode" is a module, execute the run/2 function on it.
          module when is_atom(module) ->
            fn chain -> module.run(chain, opts) end
        end

      # Add telemetry for chain execution
      metadata = %{
        chain_type: "llm_chain",
        mode: Keyword.get(opts, :mode, "default"),
        message_count: length(chain.messages),
        tools_count: length(chain.tools),
        custom_context: chain.custom_context
      }

      result =
        LangChain.Telemetry.span(
          [:langchain, :chain, :execute],
          metadata,
          fn ->
            # Run the chain and return the success or error results. NOTE: We do not add
            # the current LLM to the list and process everything through a single
            # codepath because failing after attempted fallbacks returns a different
            # error.
            if Keyword.has_key?(opts, :with_fallbacks) do
              # run function and using fallbacks as needed.
              with_fallbacks(chain, opts, function_to_run)
            else
              # run it directly right now and return the success or error
              function_to_run.(chain)
            end
          end,
          enrich_stop: &chain_stop_metadata/1
        )

      case result do
        {:error, error_chain, reason} ->
          Callbacks.fire(error_chain.callbacks, :on_error, [error_chain, reason])
          result

        _other ->
          result
      end
    rescue
      err in LangChainError ->
        Callbacks.fire(chain.callbacks, :on_error, [chain, err])
        {:error, chain, err}
    end
  end

  defp chain_stop_metadata({:ok, %LLMChain{} = chain}), do: chain_stop_from_chain(chain)

  # `:until_tool_used` terminates with a 3-tuple `{:ok, chain, tool_result}` when
  # the target tool is found (the common success path). Enrich from the chain the
  # same way so this path doesn't lose `last_message`/aggregated token usage.
  defp chain_stop_metadata({:ok, %LLMChain{} = chain, _extra}), do: chain_stop_from_chain(chain)

  defp chain_stop_metadata(_result), do: %{last_message: nil, token_usage: nil}

  defp chain_stop_from_chain(%LLMChain{last_message: %Message{} = msg} = chain) do
    # Aggregate token usage across the assistant messages produced by *this run*
    # — not the whole conversation history. A single run can make several LLM
    # calls (e.g. a tool-call loop), and each contributes usage that would be
    # lost if we only read the last message. But summing `chain.messages` would
    # re-count every earlier turn each time a persisted chain is run again (the
    # normal `add_message |> run` agent loop), inflating the per-run `:stop`
    # event. `exchanged_messages` is reset at the start of every run and holds
    # only the messages exchanged during it, which is exactly this run's scope.
    token_usage = aggregate_token_usage(chain.exchanged_messages)
    %{last_message: msg, token_usage: token_usage}
  end

  defp chain_stop_from_chain(_chain), do: %{last_message: nil, token_usage: nil}

  defp aggregate_token_usage(messages) do
    messages
    |> Enum.reduce(nil, fn
      %Message{role: :assistant} = msg, acc ->
        # Each assembled assistant message's usage is already the final total for
        # that message, so these are per-message totals being summed rather than
        # several readings of one message. `add_total/2` is the combination that
        # models that; `add/2` would keep the largest turn instead of the sum.
        LangChain.TokenUsage.add_total(acc, LangChain.TokenUsage.get(msg))

      _, acc ->
        acc
    end)
  end

  defp initial_run_logging(%LLMChain{verbose: false} = _chain), do: :ok

  defp initial_run_logging(%LLMChain{verbose: true} = chain) do
    IO.inspect(chain.llm, label: "LLM")
    IO.inspect(chain.messages, label: "MESSAGES")
    IO.inspect(chain.tools, label: "TOOLS")
    :ok
  end

  defp with_fallbacks(%LLMChain{} = chain, opts, run_fn) do
    # Sources of inspiration:
    # - https://python.langchain.com/v0.1/docs/guides/productionization/fallbacks/
    # - https://python.langchain.com/docs/how_to/fallbacks/
    # - https://python.langchain.com/docs/how_to/fallbacks/

    llm_list = Keyword.fetch!(opts, :with_fallbacks)
    before_fallback_fn = Keyword.get(opts, :before_fallback, nil)

    # try the chain where we go through the full list of LLMs to try. Add the
    # current LLM as the first so all are processed the same way.
    try_chain_with_llm(chain, [chain.llm | llm_list], before_fallback_fn, run_fn)
  end

  # nothing left to try
  defp try_chain_with_llm(%LLMChain{} = chain, [], _before_fallback_fn, _run_fn) do
    {:error, chain,
     LangChainError.exception(
       type: "all_fallbacks_failed",
       message: "Failed all attempts to generate response"
     )}
  end

  defp try_chain_with_llm(%LLMChain{} = chain, [llm | tail], before_fallback_fn, run_fn) do
    %llm_module{} = llm

    use_chain = %LLMChain{chain | llm: llm}

    use_chain =
      if before_fallback_fn do
        # use the returned chain from the before_fallback function.
        before_fallback_fn.(use_chain)
      else
        use_chain
      end

    try do
      case run_fn.(use_chain) do
        {:ok, _chain} = ok ->
          ok

        {:ok, _chain, _extra} = ok ->
          ok

        {:interrupt, _chain, _data} = interrupt ->
          # Interrupt is a deliberate pause for human-in-the-loop or similar
          # workflows. It is not an error and should not be retried.
          interrupt

        {:pause, _chain} = pause ->
          # Pause is a clean checkpoint that can be resumed later.
          # It is not an error and should not be retried.
          pause

        {:error, _error_chain, reason} = error ->
          # Check with the chat model if this error should be retried on a
          # fallback model or not.
          if llm_module.retry_on_fallback?(reason) do
            # run attempt received an error. Try again with the next LLM
            Logger.warning("LLM call failed, using next fallback. Reason: #{inspect(reason)}")

            try_chain_with_llm(use_chain, tail, before_fallback_fn, run_fn)
          else
            # error should not be retried. Return the error.
            error
          end
      end
    rescue
      err ->
        # Log the error and stack trace, then try again.
        Logger.warning(fn ->
          "Rescued from exception during with_fallback processing. Error: #{inspect(err)}\nStack trace:\n#{Exception.format(:error, err, __STACKTRACE__)}"
        end)

        try_chain_with_llm(use_chain, tail, before_fallback_fn, run_fn)
    end
  end

  @doc """
  Run the chain until a specific tool call is made. This makes it easy for an
  LLM to make multiple tool calls and call a specific tool to return a result,
  signaling the end of the operation.

  This function accepts either a single tool name as a string, or a list of tool
  names. When provided with a list, the chain stops when any one of the specified
  tools is called successfully.

  A call to a target tool that fails, including one whose arguments the tool's
  `:parse_args` parser rejected, does not stop the chain. The error goes back to
  the LLM so it can correct the call, and counts toward the chain's
  `max_retry_count` like any other tool error.

  ## Examples

  With a single tool name:

      {:ok, %LLMChain{} = updated_chain, %ToolResult{} = tool_result} =
        chain
        |> LLMChain.run_until_tool_used("final_summary")

  With multiple tool names:

      {:ok, %LLMChain{} = updated_chain, %ToolResult{} = tool_result} =
        chain
        |> LLMChain.run_until_tool_used(["summary_tool", "report_tool"])

  ## Options

  - `max_runs`: The maximum number of times to run the chain. To prevent runaway
    calls, it defaults to 25. When exceeded, a `%LangChainError{type: "exceeded_max_runs"}`
    is returned in the error response.

  - `require_tool_success`: When `false`, any call to a target tool stops the
    chain, including a failed one, and its error `ToolResult` is returned.
    Defaults to `true`.

  - `with_fallbacks: [...]` - Provide a list of chat models to use as a fallback
    when one fails. This helps a production system remain operational when an
    API limit is reached, an LLM service is overloaded or down, or something
    else new an exciting goes wrong.

    When all fallbacks fail, a `%LangChainError{type: "all_fallbacks_failed"}`
    is returned in the error response.

  - `before_fallback: fn chain -> modified_chain end` - A `before_fallback`
    function is called before the LLM call is made. **NOTE: When provided, it
    also fires for the first attempt.** This allows a chain to be modified or
    replaced before running against the configured LLM. This is helpful, for
    example, when a different system prompt is needed for Anthropic vs OpenAI.
  """
  @spec run_until_tool_used(t(), [String.t()] | String.t(), Keyword.t()) ::
          {:ok, t(), Message.t()} | {:error, t(), LangChainError.t()}

  def run_until_tool_used(chain, tool_name, opts \\ [])

  def run_until_tool_used(%LLMChain{} = chain, tool_name, opts) when is_binary(tool_name) do
    run_until_tool_used(chain, [tool_name], opts)
  end

  def run_until_tool_used(%LLMChain{} = chain, tool_names, opts) do
    try do
      raise_when_no_messages(chain)
      initial_run_logging(chain)

      chain = clear_exchanged_messages(chain)

      mode_opts =
        opts
        |> Keyword.put(:tool_names, tool_names)
        |> Keyword.put_new(:max_runs, 25)

      metadata = %{
        chain_type: "llm_chain",
        mode: "run_until_tool_used",
        message_count: length(chain.messages),
        tools_count: length(chain.tools),
        custom_context: chain.custom_context
      }

      result =
        LangChain.Telemetry.span(
          [:langchain, :chain, :execute],
          metadata,
          fn ->
            Modes.UntilToolUsed.run(chain, mode_opts)
          end,
          enrich_stop: &chain_stop_metadata/1
        )

      case result do
        {:error, error_chain, reason} ->
          Callbacks.fire(error_chain.callbacks, :on_error, [error_chain, reason])
          result

        _other ->
          result
      end
    rescue
      err in LangChainError ->
        Callbacks.fire(chain.callbacks, :on_error, [chain, err])
        {:error, chain, err}
    end
  end

  # internal reusable function for running the chain
  @spec do_run(t()) :: {:ok, t()} | {:error, t(), LangChainError.t()}
  defp do_run(%LLMChain{} = chain) do
    case exceeded_retry_limit(chain) do
      nil ->
        chain
        |> call_llm_and_process()
        |> end_on_truncated_response()

      stop ->
        stop
    end
  end

  @doc false
  # The stop for a chain that has reached a failure limit, or `nil` when it may
  # call the LLM again. Fires `:on_retries_exceeded` when it stops. Every mode
  # that checks the limits goes through here, so they stop the same way.
  @spec exceeded_retry_limit(t()) :: nil | {:error, t(), LangChainError.t()}
  def exceeded_retry_limit(%LLMChain{} = chain) do
    message =
      cond do
        chain.current_failure_count >= chain.max_retry_count ->
          "Exceeded max failure count"

        is_integer(chain.max_refusal_count) and
            chain.current_refusal_count >= chain.max_refusal_count ->
          "Exceeded max refusal count"

        true ->
          nil
      end

    if message do
      Callbacks.fire(chain.callbacks, :on_retries_exceeded, [chain])

      {:error, chain, LangChainError.exception(type: "exceeded_failure_count", message: message)}
    end
  end

  # A received assistant message whose status says the provider cut the
  # response off (`:length` when it ran out of output tokens or context,
  # `:content_filtered` when it was filtered) ends the run as an error. Its
  # tool calls may be partial and must not run, and any text in it is not the
  # model's finished turn. The message stays in the chain so the caller can
  # show what was received.
  defp end_on_truncated_response(
         {:ok, %LLMChain{last_message: %Message{role: :assistant, status: status}} = chain}
       )
       when status in [:length, :content_filtered] do
    {type, message} =
      case status do
        :length ->
          {"response_truncated",
           "The LLM response was cut off before it finished, by its output token limit or context window"}

        :content_filtered ->
          {"content_filtered", "The LLM response was stopped by the provider's content filter"}
      end

    reason = LangChainError.exception(type: type, message: message)
    Callbacks.fire(chain.callbacks, :on_llm_error, [chain, reason])
    {:error, chain, reason}
  end

  defp end_on_truncated_response(result), do: result

  defp call_llm_and_process(%LLMChain{} = chain) do
    chain = drop_stale_delta(chain)

    # submit to LLM. The "llm" is a struct. Match to get the name of the module
    # then execute the `.call` function on that module.
    %module{} = chain.llm

    # wrap and link the model's callbacks.
    use_llm = Utils.rewrap_callbacks_for_model(chain.llm, chain.callbacks, chain)

    # filter out any empty lists in the list of messages.
    message_response =
      case module.call(use_llm, chain.messages, chain.tools) do
        {:ok, messages} when is_list(messages) ->
          {:ok, Enum.reject(messages, &(&1 == []))}

        non_list_or_error ->
          non_list_or_error
      end

    # handle and output response
    case message_response do
      {:ok, [%Message{} = message]} ->
        if chain.verbose, do: IO.inspect(message, label: "SINGLE MESSAGE RESPONSE")
        {:ok, process_message(chain, message)}

      {:ok, [%Message{} = message | _others] = messages} ->
        if chain.verbose, do: IO.inspect(messages, label: "MULTIPLE MESSAGE RESPONSE")
        # return the list of message responses. Happens when multiple
        # "choices" are returned from LLM by request.
        {:ok, process_message(chain, message)}

      {:ok, %Message{} = message} ->
        if chain.verbose,
          do: IO.inspect(message, label: "SINGLE MESSAGE RESPONSE NO WRAPPED ARRAY")

        {:ok, process_message(chain, message)}

      {:ok, [%MessageDelta{} | _] = deltas} ->
        if chain.verbose_deltas, do: IO.inspect(deltas, label: "DELTA MESSAGE LIST RESPONSE")
        apply_deltas_from_ended_stream(chain, deltas)

      {:ok, [[%MessageDelta{} | _] | _] = deltas} ->
        if chain.verbose_deltas, do: IO.inspect(deltas, label: "DELTA MESSAGE LIST RESPONSE")
        apply_deltas_from_ended_stream(chain, deltas)

      {:error, %LangChainError{} = reason} ->
        if chain.verbose, do: IO.inspect(reason, label: "ERROR")
        Callbacks.fire(chain.callbacks, :on_llm_error, [chain, reason])
        {:error, chain, reason}

      {:error, string_reason} when is_binary(string_reason) ->
        if chain.verbose, do: IO.inspect(string_reason, label: "ERROR")
        reason = LangChainError.exception(message: string_reason)
        Callbacks.fire(chain.callbacks, :on_llm_error, [chain, reason])
        {:error, chain, reason}

      {:ok, []} ->
        # Empty response — all choices were filtered out (e.g., thinking model
        # streaming where all chunks produce empty parsed results). Treat as
        # an error rather than crashing with CaseClauseError.
        Logger.warning("LLM returned an empty response (no messages or deltas)")

        {:error, chain,
         LangChainError.exception(
           type: "empty_response",
           message:
             "LLM returned an empty response with no messages. " <>
               "This can happen with thinking/reasoning models during streaming."
         )}

      {:ok, [[error: %LangChainError{} = reason] | _]} ->
        if chain.verbose, do: IO.inspect(reason, label: "ERROR")
        Logger.error("Error during chat call. Reason: #{inspect(reason)}")
        {:error, chain, reason}

      # A streamed response can fail before producing any delta (e.g. a
      # provider error frame as the first event), arriving as a flat list
      # whose head is an error tuple.
      {:ok, [{:error, %LangChainError{} = reason} | _]} ->
        if chain.verbose, do: IO.inspect(reason, label: "ERROR")
        Callbacks.fire(chain.callbacks, :on_llm_error, [chain, reason])
        {:error, chain, reason}

      {:ok, unexpected} ->
        Logger.warning("Unexpected LLM response format: #{inspect(unexpected)}")

        {:error, chain,
         LangChainError.exception(
           type: "unexpected_response",
           message: "Unexpected response format from LLM: #{inspect(unexpected)}"
         )}

      {:error, reason} ->
        Logger.error("Error during chat call. Reason: #{inspect(reason)}")

        {:error, chain,
         LangChainError.exception(
           type: "unknown_error",
           message: "LLM error: #{inspect(reason)}"
         )}
    end
  end

  @doc """
  Update the LLMChain's `custom_context` map. Passing in a `context_update` map
  will by default merge the map into the existing `custom_context`.

  Use the `:as` option to:
  - `:merge` - Merge update changes in. Default.
  - `:replace` - Replace the context with the `context_update`.
  """
  @spec update_custom_context(t(), context_update :: %{atom() => any()}, opts :: Keyword.t()) ::
          t() | no_return()
  def update_custom_context(chain, context_update, opts \\ [])

  def update_custom_context(
        %LLMChain{custom_context: %{} = context} = chain,
        %{} = context_update,
        opts
      ) do
    new_context =
      case Keyword.get(opts, :as) || :merge do
        :merge ->
          Map.merge(context, context_update)

        :replace ->
          context_update

        other ->
          raise LangChain.LangChainError,
                "Invalid update_custom_context :as option of #{inspect(other)}"
      end

    %LLMChain{chain | custom_context: new_context}
  end

  def update_custom_context(
        %LLMChain{custom_context: nil} = chain,
        %{} = context_update,
        _opts
      ) do
    # can't merge a map with `nil`. Replace it.
    %LLMChain{chain | custom_context: context_update}
  end

  @doc """
  Apply a list of deltas to the chain. When the final delta is received that
  completes the message, the LLMChain is updated to clear the `delta` and the
  `last_message` and list of messages are updated. The message is processed and
  fires any registered callbacks.
  """
  @spec apply_deltas(t(), list()) :: {:ok, t()} | {:error, t(), LangChainError.t()}
  def apply_deltas(%LLMChain{} = chain, deltas) when is_list(deltas) do
    case merge_deltas(chain, deltas) do
      {:error, _chain, _reason} = error ->
        error

      %LLMChain{} = merged_chain ->
        delta_to_message_when_complete(merged_chain)
    end
  end

  @doc """
  Merge a list of deltas into the chain.
  """
  @spec merge_deltas(t(), list()) :: t() | {:error, t(), LangChainError.t()}
  def merge_deltas(%LLMChain{} = chain, deltas) do
    deltas
    |> List.flatten()
    |> Enum.reduce(chain, fn
      _d, {:error, _chain, _reason} = error -> error
      d, %LLMChain{} = acc -> merge_delta(acc, d)
    end)
  end

  @doc """
  Merge a received MessageDelta struct into the chain's current delta. The
  LLMChain tracks the current merged MessageDelta state. This is able to merge
  in TokenUsage received after the final delta.
  """
  @spec merge_delta(t(), MessageDelta.t() | TokenUsage.t() | {:error, LangChainError.t()}) :: t()
  def merge_delta(%LLMChain{} = chain, %MessageDelta{} = new_delta) do
    merged = MessageDelta.merge_delta(chain.delta, new_delta)
    updated_chain = %LLMChain{chain | delta: merged}

    # Augment tool calls with display_text and fire early identification callbacks.
    # Uses display_text presence on ToolCall as the "already processed" signal.
    augmented_delta = augment_and_notify_tool_calls(updated_chain, updated_chain.delta)
    %LLMChain{updated_chain | delta: augmented_delta}
  end

  def merge_delta(%LLMChain{} = chain, %TokenUsage{} = usage) do
    # OpenAI returns the token usage in a separate chunk after the last delta. We want to merge it into the final delta.
    fake_delta = MessageDelta.new!(%{role: :assistant, metadata: %{usage: usage}})

    merged = MessageDelta.merge_delta(chain.delta, fake_delta)
    %LLMChain{chain | delta: merged}
  end

  # Handle when the server is overloaded and ended the stream on the server side.
  def merge_delta(%LLMChain{} = chain, {:error, %LangChainError{type: "overloaded"} = error}) do
    cancel_delta(chain, :stream_error, error)
  end

  # Handle any other error received during streaming (e.g. content filtering, invalid_request_error).
  def merge_delta(%LLMChain{} = chain, {:error, %LangChainError{} = error}) do
    Logger.warning("Received error during streaming: #{error.message}")
    cancel_delta(chain, :stream_error, error)
  end

  # Unified function to augment tool calls with display_text and optionally
  # fire :on_tool_call_identified callbacks. Works on any struct with a
  # `tool_calls` field (both MessageDelta and Message).
  #
  # Uses the presence of `display_text` on each ToolCall as the "already
  # processed" signal — no separate tracking map needed.
  #
  # Options:
  #   - notify: true (default) — fire :on_tool_call_identified for new tool calls
  #   - notify: false — only augment display_text, don't fire callbacks
  @spec augment_and_notify_tool_calls(t(), struct(), keyword()) :: struct()
  defp augment_and_notify_tool_calls(chain, struct, opts \\ [])

  defp augment_and_notify_tool_calls(
         %LLMChain{} = chain,
         %{tool_calls: tool_calls} = struct,
         opts
       )
       when is_list(tool_calls) and tool_calls != [] do
    notify = Keyword.get(opts, :notify, true)

    augmented_calls =
      Enum.map(tool_calls, fn call ->
        cond do
          # Already augmented — skip
          call.display_text != nil ->
            call

          # No name yet — can't look up
          call.name == nil ->
            call

          # New tool call to augment. A call whose arguments are already parsed
          # (a message received whole) is labelled from them right away; a
          # streamed call's arguments are still a partial string here, so it
          # gets the static label and is relabelled when the message completes.
          true ->
            func = chain._tool_map[call.name]

            display_text =
              display_text_from_args(func, call.arguments) ||
                resolve_display_text(chain._tool_map, call.name)

            augmented_call = %{call | display_text: display_text}

            if notify do
              case func do
                %Function{} = func ->
                  Callbacks.fire(chain.callbacks, :on_tool_call_identified, [
                    chain,
                    augmented_call,
                    func
                  ])

                nil ->
                  :ok
              end
            end

            augmented_call
        end
      end)

    %{struct | tool_calls: augmented_calls}
  end

  defp augment_and_notify_tool_calls(_chain, struct, _opts), do: struct

  # Relabel tool calls that were labelled before their arguments were complete
  # (a streamed message), using each Function's `display_text_from_args`. A
  # call whose label changes is announced again through
  # :on_tool_call_identified so live observers update it.
  #
  # Runs only on a message the model just produced. Messages added through
  # `add_message/2`, such as restored history, keep the label they carry.
  @spec relabel_tool_calls_from_args(t(), Message.t()) :: Message.t()
  defp relabel_tool_calls_from_args(
         %LLMChain{} = chain,
         %Message{tool_calls: tool_calls} = message
       )
       when is_list(tool_calls) and tool_calls != [] do
    relabelled =
      Enum.map(tool_calls, fn call ->
        with %Function{display_text_from_args: resolver} = func when resolver != nil <-
               chain._tool_map[call.name],
             label when is_binary(label) <- display_text_from_args(func, call.arguments),
             true <- label != call.display_text do
          updated_call = %{call | display_text: label}
          Callbacks.fire(chain.callbacks, :on_tool_call_identified, [chain, updated_call, func])
          updated_call
        else
          _unchanged -> call
        end
      end)

    %Message{message | tool_calls: relabelled}
  end

  defp relabel_tool_calls_from_args(_chain, message), do: message

  # The label a Function's `display_text_from_args` gives a call, or nil when
  # there is no resolver, the arguments are not parsed yet, or the resolver
  # returns nothing usable or raises.
  @spec display_text_from_args(Function.t() | nil, any()) :: String.t() | nil
  defp display_text_from_args(
         %Function{display_text_from_args: resolver, name: name},
         arguments
       )
       when is_function(resolver, 1) and is_map(arguments) do
    case resolver.(arguments) do
      label when is_binary(label) ->
        case String.trim(label) do
          "" -> nil
          trimmed -> trimmed
        end

      _other ->
        nil
    end
  rescue
    err ->
      Logger.warning(fn ->
        "Function #{name} :display_text_from_args raised an exception. " <>
          "Keeping the static display_text. Exception: #{Exception.message(err)}"
      end)

      nil
  end

  defp display_text_from_args(_func, _arguments), do: nil

  @doc """
  Drop the current delta. This is useful when needing to ignore a partial or
  complete delta because the message may be handled in a different way.
  """
  @spec drop_delta(t()) :: t()
  def drop_delta(%LLMChain{} = chain) do
    reset_streaming_state(chain)
  end

  @spec reset_streaming_state(t()) :: t()
  defp reset_streaming_state(%LLMChain{} = chain) do
    %LLMChain{chain | delta: nil}
  end

  # Every path that consumes or rejects a streamed delta clears it from the
  # chain, so a delta present at the start of an LLM call can only be leftover
  # state from a caller re-running a chain after an errored stream, or from a
  # host that accumulated deltas onto the chain itself. Drop it: merging it
  # with the new call's deltas would put text from two responses into one
  # message.
  @spec drop_stale_delta(t()) :: t()
  defp drop_stale_delta(%LLMChain{delta: nil} = chain), do: chain

  defp drop_stale_delta(%LLMChain{} = chain) do
    Logger.warning("Starting an LLM call with a leftover streaming delta; dropping it")
    drop_delta(chain)
  end

  # The streamed response has fully ended by the time apply_deltas/2 runs here,
  # so a delta still on the chain means the response carried no terminal delta.
  # Reporting that as success adds no message, which leaves `needs_response`
  # unchanged and the hanging delta ready to merge with the next call's text:
  # a looping mode re-invokes the model and several separate generations arrive
  # as one run-on message. Treat it as a retryable LLM error instead.
  #
  # The partial text is discarded rather than salvaged. The chain cannot tell a
  # response cut off partway through from one that finished and lost only its
  # terminator, and half-streamed text or an incomplete set of tool calls must
  # not enter the transcript. A ChatModel that can tell the difference is
  # expected to close the turn itself.
  @spec apply_deltas_from_ended_stream(t(), list()) ::
          {:ok, t()} | {:error, t(), LangChainError.t()}
  defp apply_deltas_from_ended_stream(%LLMChain{} = chain, deltas) do
    case apply_deltas(chain, deltas) do
      {:ok, %LLMChain{delta: nil} = updated_chain} ->
        if chain.verbose,
          do: IO.inspect(updated_chain.last_message, label: "COMBINED DELTA MESSAGE RESPONSE")

        {:ok, updated_chain}

      {:ok, %LLMChain{delta: %MessageDelta{status: status}} = updated_chain} ->
        Logger.warning(
          "LLM stream ended without a terminal delta (delta status: #{inspect(status)})"
        )

        handle_delta_error(
          {:error, drop_delta(updated_chain),
           LangChainError.exception(
             type: "incomplete_stream",
             message: "LLM stream ended without completing the message"
           )}
        )

      {:error, _chain, _reason} = error ->
        handle_delta_error(error)
    end
  end

  # Handle a delta-conversion error like a retryable LLM error: fire
  # :on_llm_error, increment the failure count, and recurse into do_run/1 if
  # retries remain. Streaming state is already cleared by
  # delta_to_message_when_complete/1 before this is called, so the retry starts
  # from a clean chain. On final failure we propagate the original `reason`
  # (e.g. "delta_conversion_failed") rather than letting do_run/1's guard
  # convert it to a generic "exceeded_failure_count" — downstream apps
  # pattern-match on the original type for user-facing copy.
  @spec handle_delta_error({:error, t(), LangChainError.t()}) ::
          {:ok, t()} | {:error, t(), LangChainError.t()}
  defp handle_delta_error({:error, error_chain, reason}) do
    Callbacks.fire(error_chain.callbacks, :on_llm_error, [error_chain, reason])
    bumped = increment_current_failure_count(error_chain)

    if bumped.current_failure_count >= bumped.max_retry_count do
      Callbacks.fire(bumped.callbacks, :on_retries_exceeded, [bumped])
      {:error, bumped, reason}
    else
      do_run(bumped)
    end
  end

  # Resolve display text for a tool call by looking up the Function definition.
  # Falls back to a humanized version of the tool name.
  @spec resolve_display_text(map(), String.t()) :: String.t()
  defp resolve_display_text(tool_map, tool_name) do
    case tool_map[tool_name] do
      %Function{display_text: dt} when not is_nil(dt) -> dt
      _ -> Utils.humanize_tool_name(tool_name)
    end
  end

  @doc """
  Convert any hanging delta of the chain to a message and append to the chain.

  If the delta is `nil`, the chain is returned unmodified.
  """
  @spec delta_to_message_when_complete(t()) ::
          {:ok, t()} | {:error, t(), LangChainError.t()}
  def delta_to_message_when_complete(
        %LLMChain{delta: %MessageDelta{status: status} = delta} = chain
      )
      when status in [:complete, :length, :content_filtered] do
    # it's complete. Attempt to convert delta to a message
    case MessageDelta.to_message(delta) do
      {:ok, %Message{} = message} ->
        {:ok, process_message(reset_streaming_state(chain), message)}

      {:error, reason} ->
        # Delta conversion failed. Log the error and clear the delta to prevent
        # it from interfering with subsequent API calls.
        Logger.warning("Error applying delta message. Reason: #{inspect(reason)}")

        {:error, reset_streaming_state(chain),
         LangChainError.exception(
           type: "delta_conversion_failed",
           message: "Error applying delta message: #{inspect(reason)}"
         )}
    end
  end

  def delta_to_message_when_complete(%LLMChain{} = chain) do
    # either no delta or incomplete
    {:ok, chain}
  end

  # Process an assistant message sequentially through each message processor.
  @doc false
  @spec run_message_processors(t(), Message.t()) ::
          Message.t() | {:halted, Message.t(), Message.t()}
  def run_message_processors(
        %LLMChain{message_processors: processors} = chain,
        %Message{role: :assistant, content: message_content} = message
      )
      when is_list(processors) and processors != [] and is_list(message_content) and message_content != [] do
    # start `processed_content` with the message's content as a string
    message = %Message{
      message
      | processed_content: ContentPart.content_to_string(message.content) || ""
    }

    processors
    |> Enum.reduce_while(message, fn proc, m = _acc ->
      try do
        case proc.(chain, m) do
          {:cont, updated_msg} ->
            if chain.verbose, do: IO.inspect(proc, label: "MESSAGE PROCESSOR EXECUTED")
            {:cont, updated_msg}

          {:halt, %Message{} = returned_message} ->
            if chain.verbose, do: IO.inspect(proc, label: "MESSAGE PROCESSOR HALTED")
            # for debugging help, return the message so-far that failed in the
            # processor
            {:halt, {:halted, m, returned_message}}
        end
      rescue
        err ->
          Logger.warning(fn -> "Exception raised in processor #{inspect(proc)}" end)

          {:halt,
           {:halted, m,
            Message.new_user!("ERROR: An exception was raised! Exception: #{inspect(err)}")}}
      end
    end)
  end

  # the message is not an assistant message or there is no content to process. Skip message processing.
  def run_message_processors(%LLMChain{} = _chain, %Message{} = message) do
    message
  end

  @doc """
  Process a newly message received from the LLM. Messages with a role of
  `:assistant` may be processed through the `message_processors` before being
  generally available or being notified through a callback.
  """
  @spec process_message(t(), Message.t()) :: t()
  def process_message(%LLMChain{} = chain, %Message{} = message) do
    case run_message_processors(chain, message) do
      {:halted, failed_message, new_message} ->
        if chain.verbose do
          IO.inspect(failed_message, label: "PROCESSOR FAILED ON MESSAGE")
          IO.inspect(new_message, label: "PROCESSOR FAILURE RESPONSE MESSAGE")
        end

        # add the received assistant message, then add the newly created user
        # return message and return the updated chain
        chain
        |> increment_current_failure_count()
        |> add_message(failed_message)
        |> add_message(new_message)
        |> fire_callback_and_return(:on_message_processing_error, [failed_message])
        |> fire_callback_and_return(:on_error_message_created, [new_message])

      %Message{role: :assistant} = updated_message ->
        if chain.verbose, do: IO.inspect(updated_message, label: "MESSAGE PROCESSED")

        # Augment tool_calls with display_text and fire :on_tool_call_identified.
        # For non-streaming, this is the first time we see the tool calls. For
        # streaming, display_text was set during merge_delta, before the
        # arguments were complete, so calls are relabelled from their
        # now-complete arguments.
        augmented_message =
          chain
          |> augment_and_notify_tool_calls(updated_message)
          |> then(&relabel_tool_calls_from_args(chain, &1))

        chain
        |> add_message(augmented_message)
        |> report_turn_without_answer(augmented_message)
        |> reset_failure_counts_if(!Message.is_tool_related?(augmented_message))
        |> fire_callback_and_return(:on_message_processed, [augmented_message])
        |> fire_usage_callback_and_return(:on_llm_token_usage, [augmented_message])
    end
  end

  # A run that has narrated and then ends on an assistant message holding no
  # answer text finishes with the model's last visible words being narration:
  # it said what it would do next and the turn closed without it. The provider
  # reported nothing wrong, so the result is still `{:ok, chain}`. This reports
  # it, as the `[:langchain, :chain, :turn, :no_answer]` telemetry event and a
  # warning, carrying the shape of the message and of the run's last narration
  # but none of their text.
  defp report_turn_without_answer(
         %LLMChain{needs_response: false} = chain,
         %Message{role: :assistant} = message
       ) do
    with true <- blank?(Message.answer_content(message)),
         %Message{} = narration <- last_narration_in_run(chain, message) do
      metadata = %{
        custom_context: chain.custom_context,
        message: message_shape(message),
        last_narration: message_shape(narration)
      }

      Logger.warning(fn ->
        "LLM turn ended without an answer after narration. #{inspect(Map.delete(metadata, :custom_context))}"
      end)

      LangChain.Telemetry.emit_event(
        [:langchain, :chain, :turn, :no_answer],
        %{system_time: System.system_time()},
        metadata
      )
    end

    chain
  end

  defp report_turn_without_answer(%LLMChain{} = chain, _message), do: chain

  defp blank?(nil), do: true
  defp blank?(text) when is_binary(text), do: String.trim(text) == ""

  # The most recent assistant message of this run, before `message`, holding a
  # narration part. `exchanged_messages` starts empty on every run.
  defp last_narration_in_run(%LLMChain{exchanged_messages: exchanged}, message) do
    exchanged
    |> Enum.reverse()
    |> Enum.reject(&(&1 == message))
    |> Enum.find(fn
      %Message{role: :assistant, content: parts} when is_list(parts) ->
        Enum.any?(parts, &ContentPart.narration?/1)

      _other ->
        false
    end)
  end

  # For assistance when needing to log a message with a possible issue.
  defp message_shape(%Message{} = message) do
    %{
      response_id: (message.metadata || %{})[:response_id],
      status: message.status,
      end_turn: Message.end_turn(message),
      tool_call_count: length(message.tool_calls || []),
      parts:
        for %ContentPart{} = part <- List.wrap(message.content) do
          %{
            type: part.type,
            utterance: ContentPart.utterance(part),
            length: if(is_binary(part.content), do: String.length(part.content), else: 0)
          }
        end
    }
  end

  @doc """
  Add a received Message struct to the chain. The LLMChain tracks the
  `last_message` received and the complete list of messages exchanged. Depending
  on the message role, the chain may be in a pending or incomplete state where
  a response from the LLM is anticipated.

  For assistant messages with tool_calls, the tool_calls are automatically
  augmented with display_text from the corresponding Function definitions.
  This ensures display_text is available to all downstream consumers.
  """
  @spec add_message(t(), Message.t()) :: t()
  def add_message(%LLMChain{} = chain, %Message{} = new_message) do
    # Label tool calls that have no display_text yet and fire
    # :on_tool_call_identified for each. Calls labelled earlier (in
    # merge_delta or process_message, or restored with a label) are left as
    # they are and not announced again.
    new_message = augment_and_notify_tool_calls(chain, new_message, notify: true)

    needs_response =
      cond do
        new_message.role in [:user, :tool] -> true
        Message.is_tool_call?(new_message) -> true
        # The provider reported the turn is not over, or the model narrated
        # what it is about to do and has not answered.
        Message.continues_turn?(new_message) -> true
        new_message.role in [:system, :assistant] -> false
      end

    %LLMChain{
      chain
      | messages: chain.messages ++ [new_message],
        last_message: new_message,
        exchanged_messages: chain.exchanged_messages ++ [new_message],
        needs_response: needs_response
    }
  end

  def add_message(%LLMChain{} = _chain, %PromptTemplate{} = template) do
    raise LangChain.LangChainError,
          "PromptTemplates must be converted to messages. You can use LLMChain.apply_prompt_templates/3. Received: #{inspect(template)}"
  end

  @doc """
  Add a set of Message structs to the chain. This enables quickly building a chain
  for submitting to an LLM.
  """
  @spec add_messages(t(), [Message.t()]) :: t()
  def add_messages(%LLMChain{} = chain, messages) do
    Enum.reduce(messages, chain, fn msg, acc ->
      add_message(acc, msg)
    end)
  end

  @doc """
  Apply a set of PromptTemplates to the chain. The list of templates can also
  include Messages with no templates. Provide the inputs to apply to the
  templates for rendering as a message. The prepared messages are applied to the
  chain.
  """
  @spec apply_prompt_templates(t(), [Message.t() | PromptTemplate.t()], %{atom() => any()}) ::
          t() | no_return()
  def apply_prompt_templates(%LLMChain{} = chain, templates, %{} = inputs) do
    messages = PromptTemplate.to_messages!(templates, inputs)
    add_messages(chain, messages)
  end

  @doc """
  Convenience function for setting the prompt text for the LLMChain using
  prepared text.
  """
  @spec quick_prompt(t(), String.t()) :: t()
  def quick_prompt(%LLMChain{} = chain, text) do
    messages = [
      Message.new_system!(),
      Message.new_user!(text)
    ]

    add_messages(chain, messages)
  end

  @doc """
  If the `last_message` from the Assistant includes one or more `ToolCall`s, then the linked
  tool is executed. If there is no `last_message` or the `last_message` is
  not a `tool_call`, the LLMChain is returned with no action performed.
  This makes it safe to call any time.

  The `context` is additional data that will be passed to the executed tool.
  The value given here will override any `custom_context` set on the LLMChain.
  If not set, the global `custom_context` is used.

  When the model resends a call that failed in the round just before, with the
  same name and arguments, and it fails again, its error is prefixed with a
  sentence telling the model so. The call still runs. The same applies to
  calls run by `execute_tool_calls_with_decisions/3`.
  """
  @spec execute_tool_calls(t(), context :: nil | %{atom() => any()}) :: t()
  def execute_tool_calls(chain, context \\ nil)
  def execute_tool_calls(%LLMChain{last_message: nil} = chain, _context), do: chain

  def execute_tool_calls(
        %LLMChain{last_message: %Message{} = message} = chain,
        context
      ) do
    if Message.is_tool_call?(message) do
      # context to use
      use_context = context || chain.custom_context

      # What review handlers are told about the circumstances of the call. On
      # this path no human has weighed in on it.
      review_context = %{human_decision: nil, custom_context: use_context}

      # Resolve every tool call to a disposition, keeping the order the model
      # asked for them in. Review settles a call here, so one it turns away is
      # never announced as started and never reaches a Task: a denial leaves
      # no trace of a tool that appeared to run.
      dispositions =
        Enum.map(message.tool_calls, fn call ->
          case chain._tool_map[call.name] do
            %Function{} = func ->
              case review_tool_call(chain, call, func, review_context) do
                {:execute, reviewed_call} -> {:execute, reviewed_call, func}
                settled -> {:settled, reviewed_tool_result(chain, settled, func)}
              end

            nil ->
              {:settled, tool_not_found_result(chain, call)}
          end
        end)

      run_dispositions(chain, dispositions, use_context)
    else
      # Not a complete tool call
      chain
    end
  end

  @doc """
  Execute tool calls with human decisions (approve, edit, reject).

  This is used for Human-in-the-Loop workflows where tool calls need human approval
  before execution. Each decision controls how the corresponding tool call is handled:

  - `:approve` - Execute the tool with original arguments
  - `:edit` - Execute the tool with modified arguments from the decision
  - `:reject` - Create a result without executing the tool. By default it says
    a human reviewer rejected the call and is not an error. A decision may
    carry `:message` to replace that text, and `:is_error` to mark the result
    as an error, for a rejection made because the call could not run. An error
    result counts toward the chain's failure count like any other tool error.

  An approved or edited call is still put to any `:on_tool_call_review`
  handlers, which are told the answer the user gave. A user agreeing to a call is
  not the same as policy agreeing to it, and a handler that asked the user about
  the call reads the answer to know not to ask again. A rejected call is not
  reviewed, since it does not run.

  The calls that will run are executed the way `execute_tool_calls/2` executes
  them. Every one is announced with `:on_tool_execution_started` before any of
  them runs. Calls to `async: true` tools run concurrently, each in its own
  Task, under one shared `async_tool_timeout` deadline, and each one's
  completion callbacks fire as soon as it finishes. The rest run after them,
  in call order. Results keep the order of `tool_calls` whatever order the
  calls finish in.

  Returns the updated chain with tool results added and callbacks fired.

  ## Parameters

    * `chain` - The LLMChain instance
    * `tool_calls` - List of ToolCall structs to execute
    * `decisions` - List of decision maps, one per tool call. Each decision must have:
      - `:type` - One of `:approve`, `:edit`, or `:reject`
      - `:arguments` - (optional, required for `:edit`) The modified arguments map
      - `:message` - (optional, `:reject` only) The result's content in place of
        the default rejection text
      - `:is_error` - (optional, `:reject` only) Whether the result is an error.
        Defaults to `false`. A rejected call never runs, so a rejection reported
        as an error is also marked `is_refusal: true` (see `LangChain.Message.ToolResult`)

  ## Examples

      decisions = [
        %{type: :approve},
        %{type: :edit, arguments: %{"path" => "modified.txt"}},
        %{type: :reject},
        %{type: :reject, message: "That account is closed.", is_error: true}
      ]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)
  """
  @spec execute_tool_calls_with_decisions(t(), [ToolCall.t()], [map()]) :: t()
  def execute_tool_calls_with_decisions(%LLMChain{} = chain, tool_calls, decisions)
      when is_list(tool_calls) and is_list(decisions) do
    use_context = chain.custom_context

    # Resolve every call to a disposition from its decision, keeping call
    # order. From here a decided call runs exactly as a model-requested one
    # does, including concurrently with other async calls.
    dispositions =
      tool_calls
      |> Enum.zip(decisions)
      |> Enum.map(fn {tool_call, decision} ->
        decided_disposition(chain, tool_call, decision, use_context)
      end)

    run_dispositions(chain, dispositions, use_context)
  end

  # Runs tool calls that have been resolved to dispositions, one per call in the
  # order the calls were made: `{:execute, call, func}` for a call that will
  # run, `{:settled, result}` for one whose result is already decided (denied
  # by review, rejected by a human, or naming a tool the chain does not have).
  # Both the model-driven and the human-decided paths end here, so a call runs
  # the same way whichever path it came from.
  defp run_dispositions(%LLMChain{} = chain, dispositions, use_context) do
    verbose = chain.verbose
    # Announce every call that is going to run, before any of them does. This
    # is the ONLY place :on_tool_execution_started fires; :on_tool_call_identified
    # already fired during streaming. A call review settled is not announced.
    Enum.each(dispositions, fn
      {:execute, call, func} ->
        Callbacks.fire(chain.callbacks, :on_tool_execution_started, [chain, call, func])

      {:settled, _result} ->
        :ok
    end)

    # Start a Task for each async call, leaving it in the slot its call
    # occupies. Everything downstream stays in call order as a result.
    spawned =
      Enum.map(dispositions, fn
        {:execute, call, %Function{async: true} = func} ->
          # Capture the current OpenTelemetry context in THIS (parent) process. It
          # lives in the process dictionary and is NOT inherited by a spawned Task,
          # so without this the async tool's span would orphan into its own root
          # trace instead of nesting under the chain span. Re-attached inside the
          # Task below. No-op (returns nil) when OTel isn't loaded or set up.
          otel_ctx = capture_otel_context()

          task =
            Task.async(fn ->
              # Re-attach the parent OTel context before anything telemetry-bearing
              # runs, so the tool-call span (opened inside execute_tool_call) and any
              # callback work parent correctly.
              attach_otel_context(otel_ctx)

              # Fires inside the spawned Task so handlers (e.g. tenancy/OTel
              # propagation) can re-apply per-process state before the tool runs.
              Callbacks.fire(chain.callbacks, :on_tool_pre_execution, [chain, call, func])
              execute_tool_call(call, func, verbose: verbose, context: use_context)
            end)

          {:await, call, task}

        disposition ->
          disposition
      end)

    # Each async call's callbacks fire as its Task finishes, under one shared
    # deadline for the whole batch. The batch is done before any sync tool runs.
    # An executed call's result is checked for an identical retry before its
    # callbacks fire, so they report the content the model is given. A settled
    # result was checked where it was made.
    async_results =
      await_async_tools(
        chain,
        for({:await, call, task} <- spawned, do: {call, task}),
        chain.async_tool_timeout || default_async_tool_timeout()
      )

    # Walk the slots in call order, placing each async result in its slot and
    # running each sync call in place.
    combined_results =
      Enum.map(spawned, fn
        {:await, _call, task} ->
          Map.fetch!(async_results, task.ref)

        {:execute, call, func} ->
          Callbacks.fire(chain.callbacks, :on_tool_pre_execution, [chain, call, func])

          result =
            call
            |> execute_tool_call(func, verbose: verbose, context: use_context)
            |> then(&note_identical_retry(chain, &1))

          fire_tool_execution_callbacks(chain, call, result)

        {:settled, result} ->
          result
      end)

    # Fire interrupt callback if any tools interrupted
    interrupted_results = Enum.filter(combined_results, & &1.is_interrupt)

    if interrupted_results != [] do
      Callbacks.fire(chain.callbacks, :on_tool_interrupted, [chain, interrupted_results])
    end

    # create a single tool message that contains all the tool results
    result_message =
      Message.new_tool_result!(%{content: nil, tool_results: combined_results})

    # add the tool result message to the chain
    updated_chain = LLMChain.add_message(chain, result_message)

    updated_chain = count_tool_round(updated_chain, result_message)

    # fire the callbacks
    if chain.verbose, do: IO.inspect(result_message, label: "TOOL RESULTS")

    updated_chain
    |> fire_callback_and_return(:on_message_processed, [result_message])
    |> fire_callback_and_return(:on_tool_response_created, [result_message])
  end

  # Awaits the async tool Tasks of one batch, handling each reply as it
  # arrives: the result is checked for an identical retry and the call's
  # callbacks fire then, from this process, while slower Tasks keep running.
  # Returns the results keyed by Task ref.
  #
  # One deadline covers the batch. When it passes, or when a Task goes down
  # without replying, this exits with the same reason `Task.await_many/2`
  # gives, and the linked Tasks still running exit with it.
  @spec await_async_tools(t(), [{ToolCall.t(), Task.t()}], timeout()) :: %{
          reference() => ToolResult.t()
        }
  defp await_async_tools(_chain, [], _timeout), do: %{}

  defp await_async_tools(%LLMChain{} = chain, calls_and_tasks, timeout) do
    tasks = Enum.map(calls_and_tasks, fn {_call, task} -> task end)
    pending = Map.new(calls_and_tasks, fn {call, task} -> {task.ref, call} end)
    timeout_ref = make_ref()

    timer_ref =
      if timeout != :infinity, do: Process.send_after(self(), timeout_ref, timeout)

    try do
      collect_async_tools(chain, pending, %{}, {timeout_ref, tasks, timeout})
    after
      timer_ref && Process.cancel_timer(timer_ref)

      receive do
        ^timeout_ref -> :ok
      after
        0 -> :ok
      end
    end
  end

  defp collect_async_tools(_chain, pending, results, _deadline) when map_size(pending) == 0,
    do: results

  defp collect_async_tools(chain, pending, results, {timeout_ref, tasks, timeout} = deadline) do
    receive do
      ^timeout_ref ->
        demonitor_pending(pending)
        exit({:timeout, {Task, :await_many, [tasks, timeout]}})

      {:DOWN, ref, _, _proc, reason} when is_map_key(pending, ref) ->
        demonitor_pending(pending)
        exit({reason, {Task, :await_many, [tasks, timeout]}})

      {ref, result} when is_map_key(pending, ref) ->
        Process.demonitor(ref, [:flush])
        {call, pending} = Map.pop!(pending, ref)
        result = note_identical_retry(chain, result)
        fire_tool_execution_callbacks(chain, call, result)
        collect_async_tools(chain, pending, Map.put(results, ref, result), deadline)
    end
  end

  defp demonitor_pending(pending) do
    Enum.each(pending, fn {ref, _call} -> Process.demonitor(ref, [:flush]) end)
  end

  @doc """
  Replace a tool result in the chain's messages by `tool_call_id`.

  Delegates to `Message.replace_tool_result/3`, and applies the same replacement
  to the chain's other views of the conversation.

  `exchanged_messages` holds what this run exchanged and feeds token
  aggregation; `last_message` is what a mode reads to decide whether the run is
  over. A replacement that reached `messages` alone would leave the three
  disagreeing about what the tool returned.
  """
  @spec replace_tool_result(t(), String.t(), ToolResult.t()) :: t()
  def replace_tool_result(%LLMChain{} = chain, tool_call_id, %ToolResult{} = new_result) do
    %LLMChain{
      chain
      | messages: Message.replace_tool_result(chain.messages, tool_call_id, new_result),
        exchanged_messages:
          Message.replace_tool_result(chain.exchanged_messages, tool_call_id, new_result),
        last_message: replace_last_message_result(chain.last_message, tool_call_id, new_result)
    }
  end

  defp replace_last_message_result(%Message{role: :tool} = message, tool_call_id, new_result) do
    case Message.replace_tool_result([message], tool_call_id, new_result) do
      [updated] -> updated
      _other -> message
    end
  end

  defp replace_last_message_result(last_message, _tool_call_id, _new_result), do: last_message

  # Best-effort OpenTelemetry context propagation for async tools. LangChain does
  # not depend on OpenTelemetry, so these dispatch at runtime only when the
  # `opentelemetry_api` module is actually loaded (i.e. the host app opted into
  # OTel). Otherwise they are no-ops and cost only a cached `ensure_loaded?` check.
  # `apply/3` keeps `OpenTelemetry.Ctx` from being a compile-time dependency.
  defp capture_otel_context do
    if Code.ensure_loaded?(OpenTelemetry.Ctx) do
      apply(OpenTelemetry.Ctx, :get_current, [])
    end
  end

  defp attach_otel_context(nil), do: :ok

  defp attach_otel_context(ctx) do
    if Code.ensure_loaded?(OpenTelemetry.Ctx) do
      apply(OpenTelemetry.Ctx, :attach, [ctx])
    end

    :ok
  end

  # Fires the per-result tool callbacks for one executed tool call and returns the
  # result unchanged, so call sites can use it inline.
  #
  # `:on_tool_execution_exception` fires in addition to `:on_tool_execution_failed`
  # rather than instead of it. A rescued exception is still a failure, and handlers
  # registered for the lifecycle event must keep seeing it.
  @spec fire_tool_execution_callbacks(t(), ToolCall.t(), ToolResult.t()) :: ToolResult.t()
  defp fire_tool_execution_callbacks(
         %LLMChain{} = chain,
         %ToolCall{} = call,
         %ToolResult{} = result
       ) do
    cond do
      result.is_interrupt ->
        :ok

      result.is_error ->
        Callbacks.fire(chain.callbacks, :on_tool_execution_failed, [chain, call, result.content])

      true ->
        Callbacks.fire(chain.callbacks, :on_tool_execution_completed, [chain, call, result])
    end

    case result.exception do
      {exception, stacktrace} ->
        Callbacks.fire(chain.callbacks, :on_tool_execution_exception, [
          chain,
          call,
          exception,
          stacktrace
        ])

      nil ->
        :ok
    end

    result
  end

  # A call naming a tool the chain does not have. Review never sees it: there is
  # no Function to hand a handler, so there is nothing to allow or deny.
  defp tool_not_found_result(%LLMChain{} = chain, %ToolCall{} = call) do
    text = "Tool call made to #{call.name} but tool not found"
    Logger.warning(text)

    text = note_identical_retry_text(chain, call, text)

    Callbacks.fire(chain.callbacks, :on_tool_execution_failed, [chain, call, text])

    ToolResult.new!(%{
      tool_call_id: call.call_id,
      name: call.name,
      content: text,
      is_error: true,
      is_refusal: true
    })
  end

  @identical_retry_notice "This is the same call that just failed, with the same arguments. " <>
                            "Change it before trying again."

  # Prefixes an error result with a notice when the model sent the same call,
  # by name and arguments, that failed in the round just before this one. A
  # model that resends a failed call unchanged usually gets the same error, and
  # a second identical error message does not tell it that it repeated itself.
  #
  # The call still ran: a transient failure such as a timeout can succeed on a
  # retry, so only the message changes. The comparison uses the arguments the
  # model sent, found by `tool_call_id` in the assistant message, so a review
  # handler's argument rewrite neither hides nor creates a match.
  @spec note_identical_retry(t(), ToolResult.t()) :: ToolResult.t()
  defp note_identical_retry(%LLMChain{} = chain, %ToolResult{is_error: true} = result) do
    if identical_retry?(chain, result.tool_call_id) do
      %ToolResult{result | content: prefix_content(@identical_retry_notice, result.content)}
    else
      result
    end
  end

  defp note_identical_retry(%LLMChain{}, %ToolResult{} = result), do: result

  # The same check for an error result that is settled before it is built,
  # whose callbacks are given the message as a string.
  @spec note_identical_retry_text(t(), ToolCall.t(), String.t()) :: String.t()
  defp note_identical_retry_text(%LLMChain{} = chain, %ToolCall{} = call, text) do
    if identical_retry?(chain, call.call_id),
      do: prefix_content(@identical_retry_notice, text),
      else: text
  end

  defp identical_retry?(%LLMChain{} = chain, tool_call_id) do
    with %Message{role: :assistant, tool_calls: [_ | _] = calls} <- chain.last_message,
         %ToolCall{} = call <- Enum.find(calls, &(&1.call_id == tool_call_id)) do
      MapSet.member?(previous_failed_calls(chain), call_signature(call))
    else
      _no_match -> false
    end
  end

  # The `{name, arguments}` of each call that failed in the previous round. The
  # previous round is strictly the assistant message and tool message just
  # before the current assistant message. Anything else between the rounds means
  # there is no previous round to compare with.
  defp previous_failed_calls(%LLMChain{messages: messages}) do
    case Enum.take(messages, -3) do
      [
        %Message{role: :assistant, tool_calls: [_ | _] = calls},
        %Message{role: :tool, tool_results: [_ | _] = results},
        %Message{role: :assistant}
      ] ->
        failed_ids = for %ToolResult{is_error: true} = r <- results, do: r.tool_call_id

        for %ToolCall{} = call <- calls,
            call.call_id in failed_ids,
            into: MapSet.new(),
            do: call_signature(call)

      _other ->
        MapSet.new()
    end
  end

  # An LLM can send `nil` instead of an empty map for a no-argument call.
  defp call_signature(%ToolCall{name: name, arguments: arguments}),
    do: {name, arguments || %{}}

  defp prefix_content(notice, content) when is_binary(content),
    do: notice <> "\n\n" <> content

  defp prefix_content(notice, [%ContentPart{type: :text, content: text} = part | rest])
       when is_binary(text),
       do: [%ContentPart{part | content: notice <> "\n\n" <> text} | rest]

  defp prefix_content(notice, parts) when is_list(parts),
    do: [ContentPart.text!(notice) | parts]

  # Consult every :on_tool_call_review handler in turn. Argument rewrites thread
  # forward so a later handler reviews what an earlier one produced; the first
  # handler to deny or interrupt settles the call and the rest are skipped.
  defp review_tool_call(
         %LLMChain{} = chain,
         %ToolCall{} = call,
         %Function{} = func,
         review_context
       ) do
    Callbacks.reduce(
      chain.callbacks,
      :on_tool_call_review,
      {:execute, call},
      &apply_review_decision(&1, &2, chain, func, review_context)
    )
  end

  defp apply_review_decision(
         invoke,
         {:execute, %ToolCall{} = current} = acc,
         chain,
         func,
         review_context
       ) do
    case invoke.([chain, current, func, review_context]) do
      :ok ->
        {:cont, acc}

      {:update_arguments, arguments} when is_map(arguments) ->
        {:cont, {:execute, %ToolCall{current | arguments: arguments}}}

      {:deny, reason} when is_binary(reason) ->
        {:halt, {:deny, reason, current}}

      {:interrupt, message, interrupt_data} when is_binary(message) ->
        {:halt, {:interrupt, message, interrupt_data, current}}

      other ->
        raise LangChainError,
              "Unexpected :on_tool_call_review result for tool #{inspect(func.name)}. " <>
                "Expected :ok, {:update_arguments, map}, {:deny, reason} with a " <>
                "string reason, or {:interrupt, message, data} with a string " <>
                "message. Got: #{inspect(other)}"
    end
  end

  # A denial is a decision about the call, not a fault in it, so it reports
  # `is_error: false` and leaves the chain's failure counter untouched. A policy
  # that turns down many calls in a row must not exhaust `max_retry_count`.
  defp reviewed_tool_result(
         %LLMChain{} = chain,
         {:deny, reason, %ToolCall{} = call},
         %Function{} = func
       ) do
    Callbacks.fire(chain.callbacks, :on_tool_execution_failed, [chain, call, reason])

    ToolResult.new!(%{
      tool_call_id: call.call_id,
      name: func.name,
      content: reason,
      display_text: func.display_text,
      is_error: false
    })
  end

  defp reviewed_tool_result(
         %LLMChain{},
         {:interrupt, message, interrupt_data, %ToolCall{} = call},
         %Function{} = func
       ) do
    ToolResult.new!(%{
      tool_call_id: call.call_id,
      name: func.name,
      content: message,
      display_text: func.display_text,
      is_interrupt: true,
      interrupt_data: interrupt_data
    })
  end

  # The disposition for one call given the human decision about it.
  defp decided_disposition(chain, %ToolCall{} = call, %{type: :approve}, use_context) do
    resolve_decided_call(chain, call, use_context, :approve)
  end

  defp decided_disposition(chain, %ToolCall{} = call, %{type: :edit} = decision, use_context) do
    edited_call = %{call | arguments: Map.get(decision, :arguments, %{})}
    resolve_decided_call(chain, edited_call, use_context, :edit)
  end

  # A rejected call does not run, so its result is settled here.
  defp decided_disposition(chain, %ToolCall{} = call, %{type: :reject} = decision, _use_context) do
    rejection_msg =
      Map.get(decision, :message) ||
        "Tool call '#{call.name}' was rejected by a human reviewer."

    is_error = Map.get(decision, :is_error, false)

    rejection_msg =
      if is_error, do: note_identical_retry_text(chain, call, rejection_msg), else: rejection_msg

    Callbacks.fire(chain.callbacks, :on_tool_execution_failed, [chain, call, rejection_msg])

    # A rejected call never ran, so as an error it is a refusal.
    {:settled,
     ToolResult.new!(%{
       tool_call_id: call.call_id,
       name: call.name,
       content: rejection_msg,
       is_error: is_error,
       is_refusal: is_error
     })}
  end

  # Resolve one call that a human decision cleared. Review still applies: an
  # approval says a person agreed, not that policy did. The decision is passed
  # on so a handler that escalated to a human can recognize the answer coming
  # back and stand aside rather than escalating the same call again.
  defp resolve_decided_call(%LLMChain{} = chain, %ToolCall{} = call, use_context, human_decision) do
    case chain._tool_map[call.name] do
      %Function{} = func ->
        review_context = %{human_decision: human_decision, custom_context: use_context}

        case review_tool_call(chain, call, func, review_context) do
          {:execute, reviewed_call} -> {:execute, reviewed_call, func}
          settled -> {:settled, reviewed_tool_result(chain, settled, func)}
        end

      nil ->
        error_msg = note_identical_retry_text(chain, call, decided_tool_not_found_message(call))

        Callbacks.fire(chain.callbacks, :on_tool_execution_failed, [chain, call, error_msg])

        {:settled,
         ToolResult.new!(%{
           tool_call_id: call.call_id,
           name: call.name,
           content: error_msg,
           is_error: true,
           is_refusal: true
         })}
    end
  end

  @doc """
  Parse a tool call's arguments with its tool's parser, without executing it.

  Looks the tool up by name and runs `LangChain.Function.parse_arguments/3`
  with the context the tool body would receive for this call: the chain's
  `custom_context` with the call's `:tool_call_id` added. A caller deciding
  something about a call before it runs, such as whether to ask a human to
  approve it, gets the same answer execution would give.

  Returns `{:ok, parsed_arguments}`, or `{:error, message}` with the message
  the model would be given, including when the chain has no tool by that name.
  """
  @spec parse_tool_call_arguments(t(), ToolCall.t()) :: {:ok, map()} | {:error, String.t()}
  def parse_tool_call_arguments(%LLMChain{} = chain, %ToolCall{} = call) do
    case chain._tool_map[call.name] do
      %Function{} = func ->
        Function.parse_arguments(func, call.arguments, tool_context(chain.custom_context, call))

      nil ->
        {:error, decided_tool_not_found_message(call)}
    end
  end

  # The context a tool receives for one call. The call's tool_call_id is added
  # so tool implementations can correlate side-effects (e.g. spawned
  # sub-processes) back to the originating tool call without threading it
  # through arguments.
  defp tool_context(nil, %ToolCall{} = call), do: %{tool_call_id: call.call_id}

  defp tool_context(context, %ToolCall{} = call) when is_map(context),
    do: Map.put(context, :tool_call_id, call.call_id)

  defp tool_context(context, _call), do: context

  defp decided_tool_not_found_message(%ToolCall{} = call), do: "Tool '#{call.name}' not found"

  @doc """
  Execute the tool call with the tool. Returns the tool's message response.
  """
  @spec execute_tool_call(ToolCall.t(), Function.t(), Keyword.t()) :: ToolResult.t()
  def execute_tool_call(%ToolCall{} = call, %Function{} = function, opts \\ []) do
    verbose = Keyword.get(opts, :verbose, false)
    context = Keyword.get(opts, :context, nil)

    metadata = %{
      tool_name: function.name,
      tool_call_id: call.call_id,
      tool_description: function.description,
      async: function.async,
      custom_context: context,
      arguments: call.arguments
    }

    enrich_stop = fn result ->
      %{tool_result: result}
    end

    enriched_context = tool_context(context, call)

    LangChain.Telemetry.span(
      [:langchain, :tool, :call],
      metadata,
      fn ->
        try do
          if verbose, do: IO.inspect(function.name, label: "EXECUTING FUNCTION")

          case Function.execute_call(function, call.arguments, enriched_context) do
            {:ok, %ToolResult{} = result} ->
              # allow the tool execution to return a ToolResult. Just set the
              # tool_call_id and fallback settings for name and display_text. This
              # allows the tool to explicitly set the options for the ToolResult.
              # A refusal is always an error, including in a struct the tool
              # built without `ToolResult.new/1`.
              %{
                result
                | tool_call_id: call.call_id,
                  name: result.name || function.name,
                  display_text: result.display_text || function.display_text,
                  is_error: result.is_error or result.is_refusal
              }

            {:ok, llm_result, processed_result} ->
              if verbose, do: IO.inspect(processed_result, label: "FUNCTION PROCESSED RESULT")
              # successful execution and storage of processed_content.
              ToolResult.new!(%{
                tool_call_id: call.call_id,
                content: llm_result,
                processed_content: processed_result,
                name: function.name,
                display_text: function.display_text
              })

            {:ok, result} ->
              if verbose, do: IO.inspect(result, label: "FUNCTION RESULT")
              # successful execution.
              ToolResult.new!(%{
                tool_call_id: call.call_id,
                content: result,
                name: function.name,
                display_text: function.display_text
              })

            {:interrupt, display_message, interrupt_data} ->
              if verbose, do: IO.inspect(display_message, label: "FUNCTION INTERRUPTED")

              ToolResult.new!(%{
                tool_call_id: call.call_id,
                content: display_message,
                name: function.name,
                display_text: function.display_text,
                is_interrupt: true,
                interrupt_data: interrupt_data
              })

            {:refused, reason} ->
              if verbose, do: IO.inspect(reason, label: "FUNCTION ARGUMENTS REFUSED")

              ToolResult.new!(%{
                tool_call_id: call.call_id,
                content: reason,
                name: function.name,
                display_text: function.display_text,
                is_error: true,
                is_refusal: true
              })

            {:error, reason} when is_binary(reason) ->
              if verbose, do: IO.inspect(reason, label: "FUNCTION ERROR")

              ToolResult.new!(%{
                tool_call_id: call.call_id,
                content: reason,
                name: function.name,
                display_text: function.display_text,
                is_error: true
              })

            {:error, reason, {_exception, _stacktrace} = rescued} when is_binary(reason) ->
              if verbose, do: IO.inspect(reason, label: "FUNCTION RAISED")

              ToolResult.new!(%{
                tool_call_id: call.call_id,
                content: reason,
                name: function.name,
                display_text: function.display_text,
                is_error: true,
                is_exception: true,
                exception: rescued
              })
          end
        rescue
          err ->
            stacktrace = __STACKTRACE__

            Logger.warning(fn ->
              "Function #{function.name} failed in execution. Exception: #{LangChainError.format_exception(err, stacktrace)}"
            end)

            ToolResult.new!(%{
              tool_call_id: call.call_id,
              name: function.name,
              content: "ERROR executing tool: #{inspect(err)}",
              is_error: true,
              is_exception: true,
              exception: {err, stacktrace}
            })
        end
      end,
      enrich_stop: enrich_stop
    )
  end

  @doc """
  Remove an incomplete MessageDelta from `delta` and add a Message with the
  desired status to the chain.

  The partial content produced so far is preserved on the message rather than
  discarded. Pass `:cancelled` for a caller-initiated stop and `:stream_error`
  for a stream that died. See `LangChain.Message` for the full set.
  """
  def cancel_delta(%LLMChain{delta: nil} = chain, _message_status), do: chain

  def cancel_delta(%LLMChain{} = chain, message_status) do
    cancel_delta(chain, message_status, nil)
  end

  @doc """
  Same as `cancel_delta/2` but stores an optional error in the message's
  metadata under `:streaming_error`. This preserves the error reason through the
  chain so higher layers (like the Sagents Agent and AgentServer) can detect and
  surface it.
  """
  def cancel_delta(%LLMChain{delta: nil} = chain, _message_status, _error), do: chain

  def cancel_delta(%LLMChain{delta: %MessageDelta{} = delta} = chain, message_status, error) do
    # remove the in-progress delta and reset streaming state
    updated_chain = reset_streaming_state(chain)

    case MessageDelta.to_message(%MessageDelta{delta | status: :complete}) do
      {:ok, %Message{} = message} ->
        message = %Message{message | status: message_status}

        message =
          if error do
            metadata = (message.metadata || %{}) |> Map.put(:streaming_error, error)
            %Message{message | metadata: metadata}
          else
            message
          end

        add_message(updated_chain, message)

      {:error, reason} ->
        Logger.warning(
          "Failed to convert delta to message during cancel_delta. Reason: #{inspect(reason)}"
        )

        {:error, updated_chain,
         LangChainError.exception(
           type: "delta_conversion_failed",
           message:
             "Failed to convert streaming delta to message during cancellation: #{inspect(reason)}"
         )}
    end
  end

  # A clean round resets both counts. A round whose errors are all refusals
  # counts as a refusal round when the chain has a refusal limit. Any other
  # error is a failure. Each count leaves the other alone, so a refusal round
  # between two failures does not reset the failure count.
  defp count_tool_round(%LLMChain{} = chain, %Message{tool_results: results}) do
    errors = Enum.filter(results || [], & &1.is_error)

    cond do
      errors == [] ->
        reset_failure_counts_if(chain, true)

      is_integer(chain.max_refusal_count) and Enum.all?(errors, & &1.is_refusal) ->
        increment_current_refusal_count(chain)

      true ->
        increment_current_failure_count(chain)
    end
  end

  defp reset_failure_counts_if(%LLMChain{} = chain, true),
    do: %LLMChain{chain | current_failure_count: 0, current_refusal_count: 0}

  defp reset_failure_counts_if(%LLMChain{} = chain, false), do: chain

  @doc """
  Increments the internal current_failure_count. Returns and incremented and
  updated struct.
  """
  @spec increment_current_failure_count(t()) :: t()
  def increment_current_failure_count(%LLMChain{} = chain) do
    %LLMChain{chain | current_failure_count: chain.current_failure_count + 1}
  end

  @doc """
  Reset the internal current_failure_count to 0. Useful after receiving a
  successfully returned and processed message from the LLM.
  """
  @spec reset_current_failure_count(t()) :: t()
  def reset_current_failure_count(%LLMChain{} = chain) do
    %LLMChain{chain | current_failure_count: 0}
  end

  @doc """
  Reset the internal current_failure_count to 0 if the function provided returns
  `true`. Helps to make the change conditional.
  """
  @spec reset_current_failure_count_if(t(), (-> boolean())) :: t()
  def reset_current_failure_count_if(%LLMChain{} = chain, fun) do
    if fun.() == true do
      %LLMChain{chain | current_failure_count: 0}
    else
      chain
    end
  end

  @doc """
  Increments the internal current_refusal_count. Only consulted when
  `max_refusal_count` is set.
  """
  @spec increment_current_refusal_count(t()) :: t()
  def increment_current_refusal_count(%LLMChain{} = chain) do
    %LLMChain{chain | current_refusal_count: chain.current_refusal_count + 1}
  end

  @doc """
  Reset the internal current_refusal_count to 0.
  """
  @spec reset_current_refusal_count(t()) :: t()
  def reset_current_refusal_count(%LLMChain{} = chain) do
    %LLMChain{chain | current_refusal_count: 0}
  end

  @doc """
  Add another callback to the list of callbacks.
  """
  @spec add_callback(t(), ChainCallbacks.chain_callback_handler()) :: t()
  def add_callback(%LLMChain{callbacks: callbacks} = chain, additional_callback) do
    %LLMChain{chain | callbacks: callbacks ++ [additional_callback]}
  end

  # a pipe-friendly execution of callbacks that returns the chain
  defp fire_callback_and_return(%LLMChain{} = chain, callback_name, additional_arguments)
       when is_list(additional_arguments) do
    Callbacks.fire(chain.callbacks, callback_name, [chain] ++ additional_arguments)
    chain
  end

  # fire token usage callback in a pipe-friendly function
  defp fire_usage_callback_and_return(
         %LLMChain{} = chain,
         callback_name,
         [%{metadata: %{usage: %TokenUsage{} = usage}}]
       ) do
    Callbacks.fire(chain.callbacks, callback_name, [chain, usage])
    chain
  end

  defp fire_usage_callback_and_return(%LLMChain{} = chain, _callback_name, _additional_arguments),
    do: chain

  defp clear_exchanged_messages(%LLMChain{} = chain) do
    %LLMChain{chain | exchanged_messages: []}
  end

  defp raise_on_obsolete_run_opts(opts) do
    if Keyword.has_key?(opts, :callback_fn) do
      raise LangChainError,
            "The LLMChain.run option `:callback_fn` was removed; see `add_callback/2` instead."
    end
  end

  # Raise an exception when there are no messages in the LLMChain (checked when running)
  defp raise_when_no_messages(%LLMChain{messages: []} = _chain) do
    raise LangChainError, "LLMChain cannot be run without messages"
  end

  defp raise_when_no_messages(%LLMChain{} = chain), do: chain
end
