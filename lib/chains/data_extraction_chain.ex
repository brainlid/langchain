defmodule LangChain.Chains.DataExtractionChain do
  @moduledoc """
  Defines an LLMChain for performing data extraction from a body of text.

  Provide the schema for desired information to be parsed into. It is treated as
  though there are 0 to many instances of the data structure being described so
  information is returned as an array.

  The result is always a list. If the LLM returns a single map instead of an
  array, it is automatically wrapped in a list so callers can rely on a
  consistent return type.

  Originally based on:
  - https://github.com/langchain-ai/langchainjs/blob/main/langchain/src/chains/openai_functions/extraction.ts#L43

  ## Example

      # JSONSchema definition of data we want to capture or extract.
      schema_parameters = %{
        type: "object",
        properties: %{
          person_name: %{type: "string"},
          person_age: %{type: "number"},
          person_hair_color: %{type: "string"},
          dog_name: %{type: "string"},
          dog_breed: %{type: "string"}
        },
        required: []
      }

      # Model setup
      {:ok, chat} = ChatOpenAI.new(%{temperature: 0})

      # run the chain on the text information
      data_prompt =
        "Alex is 5 feet tall. Claudia is 4 feet taller than Alex and jumps higher than him.
        Claudia is a brunette and Alex is blonde. Alex's dog Frosty is a labrador and likes to play hide and seek."

      {:ok, result} = LangChain.Chains.DataExtractionChain.run(chat, schema_parameters, data_prompt)

      # Example result
      [
        %{
          "dog_breed" => "labrador",
          "dog_name" => "Frosty",
          "person_age" => nil,
          "person_hair_color" => "blonde",
          "person_name" => "Alex"
        },
        %{
          "dog_breed" => nil,
          "dog_name" => nil,
          "person_age" => nil,
          "person_hair_color" => "brunette",
          "person_name" => "Claudia"
        }
      ]

  If the LLM returns a single map (e.g. when only one entity is found), it is
  wrapped in a list automatically:

      # Single-entity result normalised to a list
      [
        %{
          "person_name" => "Alex",
          "person_age" => nil,
          ...
        }
      ]

  ## Accessing the LLMChain

  `run/4` returns only the extracted data. When more than the data is needed,
  for instance to log or report the token usage of the extraction, use
  `run_chain/4` to get the executed `LangChain.Chains.LLMChain` and
  `extract_result/1` to pull the data out of it:

      {:ok, chain} = LangChain.Chains.DataExtractionChain.run_chain(chat, schema_parameters, data_prompt)

      usage = LangChain.TokenUsage.get(chain.last_message)
      {:ok, result} = LangChain.Chains.DataExtractionChain.extract_result(chain)

  ## Forcing the Extraction Call

  When the chat model has a `tool_choice` setting and it is not already set,
  it is set so the model must call the extraction function rather than answer
  in text. A `tool_choice` you set yourself is left as it is.
  `LangChain.ChatModels.ChatGoogleAI` and `LangChain.ChatModels.ChatVertexAI`
  send it as Gemini's `toolConfig.functionCallingConfig` with mode `ANY`,
  limited to the extraction function.

  Models without a `tool_choice` setting are left to decide for themselves.
  `LangChain.ChatModels.ChatAnthropic` is not forced either, because Anthropic
  rejects a forced tool call while thinking is on, and Sonnet 5 and later think
  by default.

  ## Callbacks

  The `LLMChain` used for the extraction is built internally, so handlers
  registered on the `llm` itself are not used. Pass `:callbacks` to observe the
  run as it happens, which is the only way to see streamed deltas:

      LangChain.Chains.DataExtractionChain.run(chat, schema_parameters, data_prompt,
        callbacks: [%{on_llm_token_usage: fn _chain, usage -> log_usage(usage) end}]
      )

  Handlers are registered on the internally run `LLMChain`, so the full set of
  `LangChain.Chains.ChainCallbacks` events is available.

  The `schema_parameters` in the previous example can also be expressed using a
  list of `LangChain.FunctionParam` structs. An equivalent version looks like
  this:

      alias LangChain.FunctionParam

      schema_parameters = [
        FunctionParam.new!(%{name: "person_name", type: :string}),
        FunctionParam.new!(%{name: "person_age", type: :number}),
        FunctionParam.new!(%{name: "person_hair_color", type: :string}),
        FunctionParam.new!(%{name: "dog_name", type: :string}),
        FunctionParam.new!(%{name: "dog_breed", type: :string})
      ]
      |> FunctionParam.to_parameters_schema()

  ## Custom Context

  Pass `:custom_context` to set the `custom_context` of the internally run
  `LLMChain`. Callback handlers receive that chain, so they can read it to
  attribute the run, for instance to the conversation or request the data was
  extracted for. The OpenTelemetry integration reads it too:
  `:agent_name` and `:agent_id` set here land on the run's chain span, and
  `:conversation_id` and `:otel_attributes` also reach the `chat` span nested
  under it. Defaults to `nil`.

      LangChain.Chains.DataExtractionChain.run(chat, schema_parameters, data_prompt,
        callbacks: [%{on_llm_token_usage: &record_usage/2}],
        custom_context: %{conversation_id: conversation_id}
      )

  """
  use Ecto.Schema
  require Logger
  alias LangChain.PromptTemplate
  alias LangChain.Message
  alias LangChain.Message.ToolCall
  alias LangChain.LangChainError
  alias LangChain.Chains.LLMChain
  alias LangChain.ChatModels.ChatAnthropic
  alias LangChain.ChatModels.ChatModel
  alias LangChain.ChatModels.ChatOpenAIResponses

  @function_name "information_extraction"
  @extraction_template ~s"Extract and save the relevant entities mentioned in the following passage together with their properties. Use the value `null` when missing in the passage.

Passage:
<%= @input %>"

  @doc """
  Coerces the extraction tool's `info` argument to a list of rows.

  Models sometimes return one JSON object instead of a one-element array; `run/4`
  uses this so callers always get `{:ok, list}`.
  """
  @spec normalize_extraction_info(term()) :: {:ok, [any()]} | {:error, LangChainError.t()}
  def normalize_extraction_info(info) when is_list(info), do: {:ok, info}

  def normalize_extraction_info(info) when is_map(info), do: {:ok, [info]}

  def normalize_extraction_info(other) do
    {:error,
     LangChainError.exception("Extracted data must be a list or map, got: #{inspect(other)}")}
  end

  @doc """
  Run the data extraction chain and return the executed `LangChain.Chains.LLMChain`.

  Use this instead of `run/4` when the chain itself is needed and not just the
  extracted data. The chain gives access to the returned messages, token usage,
  and everything else recorded during execution.

      {:ok, chain} = DataExtractionChain.run_chain(chat, schema_parameters, data_prompt)

      # inspect the token usage of the extraction
      usage = LangChain.TokenUsage.get(chain.last_message)

      # get the extracted data from the chain
      {:ok, result} = DataExtractionChain.extract_result(chain)

  Follows the same return pattern as `LangChain.Chains.LLMChain.run/2`.

  ## Options

  - `:verbose` - when `true`, enables verbose logging on the internally run
    `LLMChain`. Defaults to `false`.
  - `:callbacks` - a list of callback handler maps to register on the
    internally run `LLMChain`. See `LangChain.Chains.ChainCallbacks` for the
    available events. Defaults to `[]`.
  - `:custom_context` - set as the `custom_context` of the internally run
    `LLMChain`. See "Custom Context" in the module documentation. Defaults to
    `nil`.
  """
  @spec run_chain(ChatModel.t(), json_schema :: map(), prompt :: [any()], opts :: Keyword.t()) ::
          {:ok, LLMChain.t()} | {:error, LLMChain.t(), LangChainError.t()}
  def run_chain(llm, json_schema, prompt, opts \\ []) do
    verbose = Keyword.get(opts, :verbose, false)
    callbacks = Keyword.get(opts, :callbacks, [])
    custom_context = Keyword.get(opts, :custom_context)

    messages =
      [
        Message.new_system!(
          "You are a helpful assistant that extracts structured data from text passages. Only use the functions you have been provided with. Extract the data in a single tool use."
        ),
        PromptTemplate.new!(%{role: :user, text: @extraction_template})
      ]
      |> PromptTemplate.to_messages!(%{input: prompt})

    %{
      llm: force_extraction_call(llm),
      verbose: verbose,
      callbacks: callbacks,
      custom_context: custom_context
    }
    |> LLMChain.new!()
    |> LLMChain.add_tools(build_extract_function(json_schema))
    |> LLMChain.add_messages(messages)
    |> LLMChain.run()
  end

  @doc """
  Return the extracted data from an executed `LangChain.Chains.LLMChain` that
  was run by `run_chain/4`.

  Returns an error when the LLM did not respond with the expected extraction
  tool call.
  """
  @spec extract_result(LLMChain.t()) :: {:ok, result :: [any()]} | {:error, LangChainError.t()}
  def extract_result(%LLMChain{
        last_message: %Message{
          role: :assistant,
          tool_calls: [
            %ToolCall{
              name: @function_name,
              arguments: %{"info" => info}
            }
          ]
        }
      }) do
    normalize_extraction_info(info)
  end

  def extract_result(%LLMChain{} = chain) do
    {:error, LangChainError.exception("Unexpected response. #{inspect({:ok, chain})}")}
  end

  @doc """
  Run the data extraction chain and return the extracted data.

  When the executed chain is needed as well, for instance to report token usage,
  use `run_chain/4` with `extract_result/1`.

  Accepts the same options as `run_chain/4`.
  """
  @spec run(ChatModel.t(), json_schema :: map(), prompt :: [any()], opts :: Keyword.t()) ::
          {:ok, result :: [any()]} | {:error, LangChainError.t()}
  def run(llm, json_schema, prompt, opts \\ []) do
    try do
      case run_chain(llm, json_schema, prompt, opts) do
        {:ok, %LLMChain{} = chain} ->
          extract_result(chain)

        other ->
          {:error, LangChainError.exception("Unexpected response. #{inspect(other)}")}
      end
    rescue
      exception ->
        Logger.warning(
          "Caught unexpected exception in DataExtractionChain. Error: #{inspect(exception)}"
        )

        {:error,
         LangChainError.exception(
           "Unexpected error in DataExtractionChain. Check logs for details."
         )}
    end
  end

  @doc """
  Build the function to expose to the LLM that can be called for data
  extraction.
  """
  @spec build_extract_function(json_schema :: map()) :: LangChain.Function.t() | no_return()
  def build_extract_function(json_schema) do
    LangChain.Function.new!(%{
      name: @function_name,
      description: "Extracts the relevant information from the passage.",
      function: fn args, _context ->
        # NOTE: The function is not executed here because we won't be returning
        # this to the LLM. The LLMChain does not run the function, but stops at
        # the request for it.
        {:ok, args}
      end,
      parameters_schema: %{
        type: "object",
        properties: %{
          info: %{
            type: "array",
            items: json_schema
          }
        },
        required: ["info"]
      }
    })
  end

  # Forces the extraction call on any model with an unset `tool_choice`. A
  # caller's own `tool_choice` is kept. Anthropic is skipped because it rejects
  # a forced tool call while thinking is on. The Responses API names the
  # function with a plain string, and the other models take the Chat
  # Completions map.
  defp force_extraction_call(%ChatAnthropic{} = llm), do: llm

  defp force_extraction_call(%ChatOpenAIResponses{tool_choice: nil} = llm) do
    %ChatOpenAIResponses{llm | tool_choice: @function_name}
  end

  defp force_extraction_call(%_{tool_choice: nil} = llm) do
    %{llm | tool_choice: %{"type" => "function", "function" => %{"name" => @function_name}}}
  end

  defp force_extraction_call(llm), do: llm
end
