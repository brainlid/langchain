defmodule LangChain.ChatModels.ChatGoogleAI do
  @moduledoc """
  Parses and validates inputs for making a request for the Google AI  Chat API.

  Converts response into more specialized `LangChain` data structures.

  **NOTE:** The GoogleAI service is unique in how it reports TokenUsage
  information. So far, it's the only API that returns TokenUsage for each
  returned delta, where the generated token count is incremented with one. Other
  services return the total TokenUsage data at the end. This Chat model fires
  the callback each time it is received.

  **Authentication**

  By default, the API key is sent in the `key` query parameter. To use OAuth,
  pass a raw access token without the `Bearer ` prefix. The caller supplies
  the token and refreshes it when it expires.

  ```elixir
  ChatGoogleAI.new!(%{auth_mode: :bearer, api_key: access_token})
  ```

  **Google Search Integration**

  Starting with Gemini 2.0, this module supports Google Search as a native tool,
  allowing the model to automatically search the web for recent information to ground
  its responses and improve factuality. Check out the [Google AI Documentation](https://ai.google.dev/gemini-api/docs/grounding?lang=rest)
  for more information.

  Example Usage:

  ```elixir
  alias LangChain.Chains.LLMChain
  alias LangChain.Message
  alias LangChain.NativeTool

  model = ChatGoogleAI.new!(%{temperature: 0, stream: false, model: "gemini-2.0-flash"})

  {:ok, updated_chain} =
     %{llm: model, verbose: false, stream: false}
     |> LLMChain.new!()
     |> LLMChain.add_message(
       Message.new_user!("What is the current Google stock price?")
     )
     |> LLMChain.add_tools(NativeTool.new!(%{name: "google_search", configuration: %{}}))
     |> LLMChain.run()
  ```

  The above call will return the current Google stock price.

  When `google_search` is used, the model will also return grounding information in the metadata attribute of the assistant message.

  **Tool Schemas**

  Google's function declarations accept a
  [select subset](https://ai.google.dev/api/caching#Schema) of an OpenAPI 3.0
  schema object rather than full JSON Schema. Keywords outside that subset are
  rejected by the API with `Unknown name "<keyword>" ... Cannot find field`,
  which fails the entire request rather than the single tool. Tool parameters
  and the JSON response schema are therefore passed through
  `LangChain.Utils.GoogleSchema.sanitize/1` before being sent.

  One removal changes what the API enforces: `additionalProperties` is not
  supported, so an object schema that sets `additionalProperties: false` is
  still sent, but without it. Gemini does not reject unexpected properties, and
  a tool call's arguments may contain fields the schema did not declare. Where
  that matters, validate the arguments inside the tool's own function. See
  `LangChain.Utils.GoogleSchema` for the full list of removed keywords.

  **Tool Choice**

  By default Gemini decides for itself whether to call a function or answer in
  text (its `AUTO` mode). Set `tool_choice` to change that. It takes the same
  map shape as `LangChain.ChatModels.ChatOpenAI` and is sent as Gemini's
  `toolConfig.functionCallingConfig`. It is documented in:

  - [Google Gen AI SDK: function calling](https://googleapis.github.io/python-genai/#function-calling)
  - [Google Gen AI SDK: function calling with `ANY` tools config mode](https://googleapis.github.io/python-genai/#function-calling-with-any-tools-config-mode)

  To make the response call one specific function:

  ```elixir
  ChatGoogleAI.new!(%{
    model: "...",
    tool_choice: %{"type" => "function", "function" => %{"name" => "get_weather"}}
  })
  ```

  This sends mode `ANY` with `allowedFunctionNames: ["get_weather"]`, so the
  model must call that function rather than reply in text.

  To set a mode directly, give its name as the `"type"`: `"auto"`, `"any"` (must
  call one of the declared functions), `"none"` (must not call any) or
  `"validated"`. The name is upper-cased and sent as the mode. `"required"`, the
  Chat Completions name for `"any"`, is sent as `ANY`. Any other `"type"` is
  rejected by `new/1`.

  `tool_choice` is only sent when the request declares functions.

  **Structured Output**

  Google's Gemini models can return
  [structured JSON output](https://ai.google.dev/gemini-api/docs/structured-output)
  that conforms to a schema you supply. Set `json_response: true` to request a
  JSON response, and optionally provide a `json_schema` describing the shape you
  want. These map to the API's `generationConfig.response_mime_type` and
  `generationConfig.response_schema`.

  ```elixir
  alias LangChain.Chains.LLMChain
  alias LangChain.Message
  alias LangChain.Message.ContentPart
  alias LangChain.ChatModels.ChatGoogleAI

  # A response_schema in the Google/OpenAPI schema format.
  json_schema = %{
    "type" => "array",
    "items" => %{
      "type" => "object",
      "properties" => %{
        "recipe_name" => %{"type" => "string"}
      }
    }
  }

  model =
    ChatGoogleAI.new!(%{
      model: "gemini-2.5-flash",
      json_response: true,
      json_schema: json_schema
    })

  {:ok, updated_chain} =
    %{llm: model, verbose: false, stream: false}
    |> LLMChain.new!()
    |> LLMChain.add_message(Message.new_user!("List 5 popular cookie recipes"))
    |> LLMChain.run()

  {:ok, recipes} =
    updated_chain.last_message.content
    |> ContentPart.content_to_string()
    |> Jason.decode()
  ```

  The assistant message's content is a list of `LangChain.Message.ContentPart`
  structs rather than a string, so flatten it with
  `LangChain.Message.ContentPart.content_to_string/1` before decoding the JSON.

  `json_response: true` may be used on its own (without a `json_schema`) to ask
  for a JSON response without constraining its shape.

  A `json_schema` is sanitized before it is sent, in the same way tool
  parameters are, so keywords Google's `Schema` type has no field for are
  dropped rather than rejected. Schemas generated by tooling commonly use
  `$defs` and `$ref`; inline them first. See **Tool Schemas** above and
  `LangChain.Utils.GoogleSchema` for the full list.
  """
  use Ecto.Schema
  require Logger
  import Ecto.Changeset
  alias __MODULE__
  alias LangChain.Config
  alias LangChain.ChatModels.ChatModel
  alias LangChain.ChatModels.ChatCompletionsFormat
  alias LangChain.Message
  alias LangChain.MessageDelta
  alias LangChain.Message.ContentPart
  alias LangChain.Message.ToolCall
  alias LangChain.Message.ToolResult
  alias LangChain.Function
  alias LangChain.TokenUsage
  alias LangChain.LangChainError
  alias LangChain.Utils
  alias LangChain.Utils.GoogleSchema
  alias LangChain.Callbacks
  alias LangChain.NativeTool
  alias LangChain.Message.Citation

  @behaviour ChatModel

  @current_config_version 1

  @default_base_url "https://generativelanguage.googleapis.com"
  @default_api_version "v1beta"
  @default_endpoint @default_base_url

  # allow up to 2 minutes for response.
  @receive_timeout 60_000

  @primary_key false
  embedded_schema do
    field :endpoint, :string, default: @default_endpoint

    # The version of the API to use.
    field :api_version, :string, default: @default_api_version
    field :model, :string, default: "gemini-pro-latest"
    field :auth_mode, Ecto.Enum, values: [:query, :bearer], default: :query
    field :api_key, :string, redact: true

    # What sampling temperature to use, between 0 and 2. Higher values like 0.8
    # will make the output more random, while lower values like 0.2 will make it
    # more focused and deterministic.
    field :temperature, :float, default: 0.9

    # The topP parameter changes how the model selects tokens for output. Tokens
    # are selected from the most to least probable until the sum of their
    # probabilities equals the topP value. For example, if tokens A, B, and C have
    # a probability of 0.3, 0.2, and 0.1 and the topP value is 0.5, then the model
    # will select either A or B as the next token by using the temperature and exclude
    # C as a candidate. The default topP value is 0.95.
    field :top_p, :float, default: 1.0

    # The topK parameter changes how the model selects tokens for output. A topK of
    # 1 means the selected token is the most probable among all the tokens in the
    # model's vocabulary (also called greedy decoding), while a topK of 3 means that
    # the next token is selected from among the 3 most probable using the temperature.
    # For each token selection step, the topK tokens with the highest probabilities
    # are sampled. Tokens are then further filtered based on topP with the final token
    # selected using temperature sampling.
    field :top_k, :float, default: 1.0

    # Configure thinking budget and whether to include thought summaries (content type `:thinking`).
    # See https://ai.google.dev/gemini-api/docs/thinking.
    #
    # Config reference: https://ai.google.dev/api/generate-content#ThinkingConfig.
    field :thinking_config, :map, default: nil

    # Duration in seconds for the response to be received. When streaming a very
    # lengthy response, a longer time limit may be required. However, when it
    # goes on too long by itself, it tends to hallucinate more.
    field :receive_timeout, :integer, default: @receive_timeout
    field :json_response, :boolean, default: false
    field :json_schema, :map, default: nil
    field :stream, :boolean, default: false

    # The safety settings for the model, specified as a list of maps. Each map
    # should contain a `category` and a `threshold` for that category.
    # e.g. [%{"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_ONLY_HIGH"}]
    # see https://ai.google.dev/api/generate-content#v1beta.SafetySetting
    # for the list of categories and thresholds
    field :safety_settings, {:array, :map}, default: []

    # Controls whether and which function the model must call. Sent as the
    # API's `toolConfig.functionCallingConfig`. See **Tool Choice** in the
    # moduledoc. e.g. %{"type" => "function", "function" => %{"name" => "get_weather"}}
    field :tool_choice, :map

    # A list of maps for callback handlers (treat as private)
    field :callbacks, {:array, :map}, default: []

    # Additional level of raw api request and response data
    field :verbose_api, :boolean, default: false

    # Req options to merge into the request.
    # Refer to `https://hexdocs.pm/req/Req.html#new/1-options` for
    # `Req.new` supported set of options.
    field :req_config, :map, default: %{}
  end

  @type t :: %ChatGoogleAI{}

  # The `tool_choice` types accepted, and the Gemini function calling mode each
  # is sent as. `"required"` is the Chat Completions name for Gemini's `ANY`.
  @tool_choice_modes %{
    "auto" => "AUTO",
    "any" => "ANY",
    "required" => "ANY",
    "none" => "NONE",
    "validated" => "VALIDATED"
  }

  @create_fields [
    :endpoint,
    :api_version,
    :model,
    :auth_mode,
    :api_key,
    :temperature,
    :top_p,
    :top_k,
    :thinking_config,
    :receive_timeout,
    :json_response,
    :json_schema,
    :stream,
    :safety_settings,
    :tool_choice,
    :req_config,
    :callbacks
  ]
  @required_fields [
    :endpoint,
    :api_version,
    :model,
    :auth_mode
  ]

  @spec get_api_key(t) :: String.t()
  defp get_api_key(%ChatGoogleAI{api_key: api_key}) do
    # if no API key is set default to `""` which will raise an API error
    api_key || Config.resolve(:google_ai_key, "")
  end

  @doc """
  Setup a ChatGoogleAI client configuration.
  """
  @spec new(attrs :: map()) :: {:ok, t} | {:error, Ecto.Changeset.t()}
  def new(%{} = attrs \\ %{}) do
    %ChatGoogleAI{}
    |> cast(attrs, @create_fields)
    |> common_validation()
    |> apply_action(:insert)
  end

  @doc """
  Setup a ChatGoogleAI client configuration and return it or raise an error if invalid.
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

  defp common_validation(changeset) do
    changeset
    |> validate_required(@required_fields)
    |> validate_change(:tool_choice, &validate_tool_choice/2)
  end

  defp validate_tool_choice(_field, %{"type" => "function", "function" => %{"name" => name}})
       when is_binary(name) and byte_size(name) > 0,
       do: []

  defp validate_tool_choice(_field, %{"type" => type}) when is_map_key(@tool_choice_modes, type),
    do: []

  defp validate_tool_choice(field, _tool_choice) do
    modes = @tool_choice_modes |> Map.keys() |> Enum.sort() |> Enum.join(", ")

    [
      {field,
       "must name a function or have a \"type\" of one of: #{modes}, as in %{\"type\" => \"auto\"}"}
    ]
  end

  def for_api(%ChatGoogleAI{} = google_ai, messages, functions) do
    functions = LangChain.NativeTool.drop_tool_search(functions)

    {system, messages} =
      Utils.split_system_message(messages, "Google AI only supports a single System message")

    system_instruction =
      case system do
        nil ->
          nil

        %Message{role: :system, content: content} when is_binary(content) ->
          %{"parts" => [%{"text" => content}]}

        %Message{role: :system, content: content} when is_list(content) ->
          # Extract text from ContentPart structures
          text_content =
            content
            |> Enum.filter(&match?(%ContentPart{type: :text}, &1))
            |> Enum.map(& &1.content)
            |> Enum.join(" ")

          %{"parts" => [%{"text" => text_content}]}
      end

    messages_for_api =
      messages
      |> Enum.map(&for_api/1)
      |> List.flatten()
      |> List.wrap()

    {response_mime_type, response_schema} =
      case google_ai.json_response do
        true ->
          {"application/json", GoogleSchema.sanitize(google_ai.json_schema)}

        false ->
          {nil, nil}
      end

    generation_config_params =
      %{
        "temperature" => google_ai.temperature,
        "topP" => google_ai.top_p,
        "topK" => google_ai.top_k
      }
      |> Utils.conditionally_add_to_map("thinkingConfig", google_ai.thinking_config)
      |> Utils.conditionally_add_to_map("response_mime_type", response_mime_type)
      |> Utils.conditionally_add_to_map("response_schema", response_schema)

    req =
      %{
        "contents" => messages_for_api,
        "generationConfig" => generation_config_params
      }
      |> Utils.conditionally_add_to_map("system_instruction", system_instruction)
      |> Utils.conditionally_add_to_map("safetySettings", google_ai.safety_settings)

    if functions && not Enum.empty?(functions) do
      native_tools = Enum.filter(functions, &match?(%NativeTool{}, &1))
      function_tools = Enum.filter(functions, &match?(%Function{}, &1))

      tools_array = []

      tools_array =
        if function_tools != [] do
          tools_array ++ [%{"functionDeclarations" => Enum.map(function_tools, &for_api/1)}]
        else
          tools_array
        end

      tools_array =
        if native_tools != [] do
          tools_array ++ Enum.map(native_tools, &for_api/1)
        else
          tools_array
        end

      # The function calling config only applies to declared functions, so it
      # is left out when the request carries native tools alone.
      tool_config = if function_tools != [], do: get_tool_config(google_ai)

      req
      |> Map.put("tools", tools_array)
      |> Utils.conditionally_add_to_map("toolConfig", tool_config)
    else
      req
    end
  end

  # Maps the shared `tool_choice` shape onto Gemini's function calling modes.
  # A named function becomes mode `ANY` restricted to that function, which is
  # how Gemini forces a specific call.
  defp get_tool_config(%ChatGoogleAI{
         tool_choice: %{"type" => "function", "function" => %{"name" => name}}
       })
       when is_binary(name) and byte_size(name) > 0 do
    %{"functionCallingConfig" => %{"mode" => "ANY", "allowedFunctionNames" => [name]}}
  end

  defp get_tool_config(%ChatGoogleAI{tool_choice: %{"type" => type}})
       when is_map_key(@tool_choice_modes, type) do
    %{"functionCallingConfig" => %{"mode" => Map.fetch!(@tool_choice_modes, type)}}
  end

  defp get_tool_config(%ChatGoogleAI{}), do: nil

  @doc false
  def for_api(%Message{role: :assistant} = message) do
    content_parts = get_message_contents(message) || []
    tool_calls = Enum.map(message.tool_calls || [], &for_api/1)

    %{
      "role" => map_role(:assistant),
      "parts" => content_parts ++ tool_calls
    }
  end

  def for_api(%Message{role: :tool} = message) do
    %{
      "role" => map_role(:tool),
      "parts" => Enum.map(message.tool_results, &for_api/1)
    }
  end

  def for_api(%Message{content: content} = message) when is_binary(content) do
    %{
      "role" => map_role(message.role),
      "parts" => [%{"text" => message.content}]
    }
  end

  def for_api(%Message{content: content} = message) when is_list(content) do
    %{
      "role" => map_role(message.role),
      "parts" =>
        Enum.map(content, &for_api/1)
        |> List.flatten()
    }
  end

  def for_api(%ContentPart{type: :text} = part) do
    %{"text" => part.content}
  end

  def for_api(%ContentPart{type: :thinking}) do
    # The thinking parts are only thought summaries and are not meant to be
    # included in future generation requests.
    # See https://ai.google.dev/gemini-api/docs/thinking#summaries.
    []
  end

  # A provider item belongs to the provider that produced it and has no
  # representation here.
  def for_api(%ContentPart{type: :provider_item}), do: []

  # Gemini does not load tools by reference, so every deferred function is
  # already declared. The reference reads as text.
  def for_api(%ContentPart{type: :tool_reference} = part) do
    %{"text" => ContentPart.tool_reference_text(part)}
  end

  def for_api(%ContentPart{type: :file_url} = part) do
    %{
      "file_data" => %{
        "mime_type" => part.options[:media],
        "file_uri" => part.content
      }
    }
  end

  # Supported image types: png, jpeg, webp, heic, heif: https://ai.google.dev/gemini-api/docs/vision?lang=rest#technical-details-image
  def for_api(%ContentPart{type: :image} = part) do
    mime_type =
      case Keyword.get(part.options || [], :media, nil) do
        :png ->
          "image/png"

        type when type in [:jpeg, :jpg] ->
          "image/jpeg"

        :webp ->
          "image/webp"

        :heic ->
          "image/heic"

        :heif ->
          "image/heif"

        type when is_binary(type) ->
          "image/type"

        other ->
          message = "Received unsupported media type for ContentPart: #{inspect(other)}"
          raise LangChainError, message
      end

    %{
      "inline_data" => %{
        "mime_type" => mime_type,
        "data" => part.content
      }
    }
  end

  # Supported document types: pdf: https://ai.google.dev/gemini-api/docs/document-processing#inline_data
  # Supported document types: csv: https://ai.google.dev/gemini-api/docs/file-input-methods#text
  def for_api(%ContentPart{type: :file} = part) do
    mime_type =
      case Keyword.get(part.options || [], :media, nil) do
        :pdf ->
          "application/pdf"

        :csv ->
          "text/csv"

        other ->
          message = "Received unsupported media type for ContentPart: #{inspect(other)}"
          raise LangChainError, message
      end

    %{
      "inline_data" => %{
        "mime_type" => mime_type,
        "data" => part.content
      }
    }
  end

  def for_api(%ToolCall{metadata: %{thought_signature: signature}} = call)
      when is_binary(signature) do
    %{
      "functionCall" => function_call_for_api(call),
      "thoughtSignature" => signature
    }
  end

  def for_api(%ToolCall{} = call) do
    %{"functionCall" => function_call_for_api(call)}
  end

  def for_api(%ToolResult{} = result) do
    # `content` may be nil, a string, or a list of ContentParts.
    # `content_to_string/1` accepts all three, where `parts_to_string/1`
    # requires a list.
    content =
      result.content
      |> ContentPart.content_to_string()
      |> tool_result_response_for_api()

    # There is no explanation for why they want it nested like this. Odd.
    #
    # https://ai.google.dev/gemini-api/docs/function-calling#expandable-7
    %{
      "functionResponse" =>
        %{
          "name" => result.name,
          "response" => %{
            "name" => result.name,
            "content" => content
          }
        }
        |> Utils.conditionally_add_to_map("id", result.tool_call_id)
    }
  end

  def for_api(%Function{} = function) do
    encoded =
      %{
        "name" => function.name,
        "parameters" =>
          function |> ChatCompletionsFormat.get_parameters() |> GoogleSchema.sanitize()
      }
      |> Utils.conditionally_add_to_map("description", function.description)

    # For functions with no parameters, Google AI needs the parameters field removing, otherwise it will error
    # with "* GenerateContentRequest.tools[0].function_declarations[0].parameters.properties: should be non-empty for OBJECT type\n"
    if GoogleSchema.empty_object?(encoded["parameters"]) do
      Map.delete(encoded, "parameters")
    else
      encoded
    end
  end

  def for_api(%NativeTool{name: name, configuration: %{} = config}) do
    %{name => config}
  end

  def for_api(%NativeTool{name: name, configuration: nil}) do
    name
  end

  # Gemini pairs a functionResponse with the functionCall it answers by `id`
  # when the two carry one, and by their position among the parts when they do
  # not. Newer models issue an `id` with every call and expect it back, so the
  # call's id is sent here and the answering result sends the same one.
  defp function_call_for_api(%ToolCall{} = call) do
    %{
      "args" => ToolCall.arguments_as_map(call),
      "name" => call.name
    }
    |> Utils.conditionally_add_to_map("id", call.call_id)
  end

  # A tool result may carry no text at all: `content` can be nil, or a
  # multi-modal ContentPart list holding only non-text parts. Send an empty
  # object for those, matching ChatVertexAI, rather than handing nil to
  # `Jason.decode/1`.
  defp tool_result_response_for_api(nil), do: %{}

  defp tool_result_response_for_api(content_string) when is_binary(content_string) do
    case Jason.decode(content_string) do
      {:ok, data} ->
        # content was converted through JSON
        data

      {:error, %Jason.DecodeError{}} ->
        # assume the result is intended to be a string and return it as-is
        %{"result" => content_string}
    end
  end

  @doc """
  Calls the Google AI API passing the ChatGoogleAI struct with configuration, plus
  either a simple message or the list of messages to act as the prompt.

  Optionally pass in a list of tools available to the LLM for requesting
  execution in response.

  Optionally pass in a callback function that can be executed as data is
  received from the API.

  **NOTE:** This function *can* be used directly, but the primary interface
  should be through `LangChain.Chains.LLMChain`. The `ChatGoogleAI` module is more focused on
  translating the `LangChain` data structures to and from the Google AI API.

  Another benefit of using `LangChain.Chains.LLMChain` is that it combines the
  storage of messages, adding tools, adding custom context that should be
  passed to tools, and automatically applying `LangChain.MessageDelta`
  structs as they are are received, then converting those to the full
  `LangChain.Message` once fully complete.
  """
  @impl ChatModel
  def call(google_ai, prompt, tools \\ [])

  def call(%ChatGoogleAI{} = google_ai, prompt, tools) when is_binary(prompt) do
    messages = [
      Message.new_system!(),
      Message.new_user!(prompt)
    ]

    call(google_ai, messages, tools)
  end

  def call(%ChatGoogleAI{} = google_ai, messages, tools)
      when is_list(messages) do
    metadata = %{
      model: google_ai.model,
      provider: provider(),
      message_count: length(messages),
      tools_count: length(tools)
    }

    ChatModel.llm_telemetry_span(google_ai, metadata, fn ->
      try do
        # Track the prompt being sent
        LangChain.Telemetry.llm_prompt(
          %{system_time: System.system_time()},
          %{model: google_ai.model, messages: messages}
        )

        case do_api_request(google_ai, messages, tools) do
          {:error, reason} ->
            {:error, reason}

          parsed_data ->
            # Track the response being received
            LangChain.Telemetry.llm_response(
              %{system_time: System.system_time()},
              %{model: google_ai.model, response: parsed_data}
            )

            {:ok, parsed_data}
        end
      rescue
        err in LangChainError ->
          {:error, err.message}
      end
    end)
  end

  @doc false
  @spec do_api_request(t(), [Message.t()], [Function.t()]) ::
          list() | struct() | {:error, LangChainError.t()}
  def do_api_request(%ChatGoogleAI{stream: false} = google_ai, messages, tools) do
    req =
      Req.new(
        url: build_url(google_ai),
        json: for_api(google_ai, messages, tools),
        receive_timeout: google_ai.receive_timeout,
        # Disable Req-level retry to prevent compounding with LangChain's own
        # :closed retry. See https://github.com/brainlid/langchain/issues/503
        retry: false
      )
      |> apply_auth(google_ai)
      |> Req.merge(google_ai.req_config |> Keyword.new())

    req
    |> Req.post()
    |> case do
      {:ok, %Req.Response{status: 200, body: data} = response} ->
        Callbacks.fire(google_ai.callbacks, :on_llm_response_headers, [response.headers])

        case do_process_response(google_ai, data) do
          {:error, reason} ->
            {:error, reason}

          result ->
            # Track non-streaming response completion
            LangChain.Telemetry.emit_event(
              [:langchain, :llm, :response, :non_streaming],
              %{system_time: System.system_time()},
              %{
                model: google_ai.model,
                response_size: byte_size(inspect(result))
              }
            )

            Callbacks.fire(google_ai.callbacks, :on_llm_new_message, [result])
            result
        end

      {:ok, %Req.Response{body: %{"error" => %{"message" => message} = error}} = response} ->
        error_type = google_error_type(error)

        {:error,
         LangChainError.exception(
           type: error_type,
           message: message,
           original: response
         )}

      {:ok, %Req.Response{status: status} = err} ->
        {:error,
         LangChainError.exception(
           message: "Failed with status: #{inspect(status)}",
           original: err
         )}

      {:error, %Req.TransportError{reason: :timeout} = err} ->
        {:error,
         LangChainError.exception(type: "timeout", message: "Request timed out", original: err)}

      other ->
        Logger.warning(fn -> "Unexpected and unhandled API response! #{inspect(other)}" end)
        other
    end
  end

  def do_api_request(%ChatGoogleAI{stream: true, model: model} = google_ai, messages, tools) do
    Req.new(
      url: build_url(google_ai),
      json: for_api(google_ai, messages, tools),
      receive_timeout: google_ai.receive_timeout
    )
    |> Req.Request.put_header("accept-encoding", "utf-8")
    |> apply_auth(google_ai)
    |> Req.merge(google_ai.req_config |> Keyword.new())
    |> Req.post(
      into:
        Utils.handle_stream_fn(
          google_ai,
          &ChatCompletionsFormat.decode_stream/1,
          &do_process_response(google_ai, &1, MessageDelta)
        )
    )
    |> case do
      {:ok, %Req.Response{body: {:error, %LangChainError{} = error}}} ->
        {:error, error}

      {:ok, %Req.Response{status: 200, body: data} = response} when is_list(data) ->
        Callbacks.fire(google_ai.callbacks, :on_llm_response_headers, [response.headers])

        flattened = List.flatten(data)

        # Some candidates can come back as `{:error, %LangChainError{}}` from
        # `do_process_response/3` (e.g. `MALFORMED_FUNCTION_CALL`, candidates
        # without a "content" key, or unknown shapes). The reindexing logic below
        # assumes every item is a `%MessageDelta{}` with an `:index`, so any error
        # tuple in the list must be surfaced before the reduce — otherwise it
        # crashes with `KeyError` on `message_delta.index`.
        case Enum.find(flattened, &match?({:error, _}, &1)) do
          {:error, %LangChainError{} = error} ->
            {:error, error}

          nil ->
            flattened
            |> reindex_deltas()
            |> Enum.reverse()
        end

      {:ok, %Req.Response{status: 200} = response} ->
        # Stream ended with zero delta chunks — `Utils.handle_stream_fn/3`
        # converts the default binary body `""` to `[]` only on the first
        # `{:data, ...}` callback. If LLM returns 200 with no streamed
        # chunks (e.g. immediate finish without content, or all chunks
        # filtered by the SSE decoder), the body stays `""` and crashes
        # `List.flatten/1`. Surface as a structured error so the chain can
        # propagate it cleanly instead of taking down the Task.
        {:error,
         LangChainError.exception(
           type: "empty_stream",
           message: "Empty streaming response from #{model} (no delta chunks received)",
           original: response
         )}

      {:ok, %Req.Response{status: status} = response} when status != 200 ->
        # Try to extract error from the buffered error data
        case Utils.extract_stream_error(response) do
          {:ok, %{"error" => %{"message" => message} = error}} ->
            error_type = google_error_type(error)

            {:error,
             LangChainError.exception(
               type: error_type,
               message: message,
               original: response
             )}

          _ ->
            {:error,
             LangChainError.exception(
               message: "Failed with status: #{inspect(status)}",
               original: response
             )}
        end

      {:error, %LangChainError{} = error} ->
        {:error, error}

      {:error, %Req.TransportError{reason: :timeout} = err} ->
        {:error,
         LangChainError.exception(type: "timeout", message: "Request timed out", original: err)}

      other ->
        Logger.warning(fn ->
          "Unhandled and unexpected response from streamed post call. #{inspect(other)}"
        end)

        {:error,
         LangChainError.exception(
           type: "unexpected_response",
           message: "Unexpected response",
           original: other
         )}
    end
  end

  # Separate message deltas by their content type by reindexing them.
  defp reindex_deltas(deltas) do
    {data, _last_index} =
      Enum.reduce(deltas, {[], nil}, fn
        message_delta, {[], nil} ->
          {[message_delta], message_delta.index}

        message_delta, {acc, last_index} ->
          [last_message_delta | _] = acc
          last_content_type = get_in(last_message_delta.content.type)
          content_type = get_in(message_delta.content.type)

          new_index =
            case not is_nil(content_type) && content_type != last_content_type do
              true -> last_index + 1
              false -> last_index
            end

          {[%{message_delta | index: new_index} | acc], new_index}
      end)

    data
  end

  # Convert Google AI error status to a LangChainError type string.
  defp google_error_type(%{"status" => status}) when is_binary(status) do
    status |> String.downcase()
  end

  defp google_error_type(%{"code" => code}) when is_integer(code) do
    case code do
      404 -> "not_found"
      429 -> "resource_exhausted"
      _ -> "api_error"
    end
  end

  defp google_error_type(_), do: "api_error"

  @doc false
  @spec build_url(t()) :: String.t()
  def build_url(
        %ChatGoogleAI{endpoint: endpoint, api_version: api_version, model: model} = google_ai
      ) do
    url = "#{endpoint}/#{api_version}/models/#{model}:#{get_action(google_ai)}"
    params = if google_ai.stream, do: [alt: "sse"], else: []

    params =
      case google_ai.auth_mode do
        :query -> [{:key, get_api_key(google_ai)} | params]
        :bearer -> params
      end

    case params do
      [] -> url
      params -> url <> "?" <> URI.encode_query(params)
    end
  end

  defp apply_auth(req, %ChatGoogleAI{auth_mode: :bearer} = google_ai) do
    Req.merge(req, auth: {:bearer, get_api_key(google_ai)})
  end

  defp apply_auth(req, %ChatGoogleAI{auth_mode: :query}), do: req

  @spec get_action(t()) :: String.t()
  defp get_action(%ChatGoogleAI{stream: false}), do: "generateContent"
  defp get_action(%ChatGoogleAI{stream: true}), do: "streamGenerateContent"

  def do_process_response(model, response, message_type \\ Message)

  def do_process_response(model, %{"candidates" => candidates} = data, message_type)
      when is_list(candidates) do
    # Google is odd in that it returns token usage for each MessageDelta as it
    # goes, repeating the totals for the message so far. I haven't seen anyone
    # else do this. For now, we fire each and every TokenUsage we receive.
    token_usage = get_token_usage(data)

    case token_usage do
      %TokenUsage{} = usage ->
        Callbacks.fire(model.callbacks, :on_llm_token_usage, [usage])
        :ok

      nil ->
        :ok
    end

    candidates
    |> Enum.map(&do_process_response(model, &1, message_type))
    |> Enum.map(&TokenUsage.set(&1, token_usage))
  end

  def do_process_response(
        model,
        %{"content" => content} = data,
        Message
      ) do
    role = content["role"]
    parts = content["parts"] || []

    text_part =
      parts
      |> filter_parts_for_types(["text"])
      |> filter_text_parts()
      |> Enum.map(fn part ->
        type =
          case part["thought"] do
            true -> :thinking
            _ -> :text
          end

        ContentPart.new!(%{type: type, content: part["text"]})
      end)

    tool_calls_from_parts = parse_tool_calls(model, parts)

    tool_result_from_parts =
      parts
      |> filter_parts_for_types(["functionResponse"])
      |> Enum.map(fn part ->
        do_process_response(model, part, nil)
      end)

    grounding_metadata = data["groundingMetadata"]

    %{
      role: unmap_role(role),
      content: text_part,
      index: data["index"],
      metadata: build_grounding_message_metadata(grounding_metadata)
    }
    |> Utils.conditionally_add_to_map(:tool_calls, tool_calls_from_parts)
    |> Utils.conditionally_add_to_map(:tool_results, tool_result_from_parts)
    |> Message.new()
    |> case do
      {:ok, message} ->
        attach_grounding_citations(message, grounding_metadata)

      {:error, %Ecto.Changeset{} = changeset} ->
        {:error, LangChainError.exception(changeset)}
    end
  end

  def do_process_response(
        model,
        %{"content" => content} = data,
        MessageDelta
      ) do
    role = content["role"]
    parts = content["parts"] || []

    grounding_metadata = data["groundingMetadata"]

    content =
      case parts do
        [%{"text" => text, "thought" => true}] ->
          ContentPart.new!(%{type: :thinking, content: text})

        [%{"text" => text}] ->
          part = ContentPart.new!(%{type: :text, content: text})
          attach_grounding_citations_to_part(part, grounding_metadata, 0)

        _other ->
          nil
      end

    tool_calls_from_parts = parse_tool_calls(model, parts)

    %{
      role: unmap_role(role),
      content: content,
      status: finish_reason_to_status(data["finishReason"]),
      index: data["index"]
    }
    |> Utils.conditionally_add_to_map(:tool_calls, tool_calls_from_parts)
    |> MessageDelta.new()
    |> case do
      {:ok, message} ->
        message

      {:error, %Ecto.Changeset{} = changeset} ->
        {:error, LangChainError.exception(changeset)}
    end
  end

  def do_process_response(
        _model,
        %{"functionCall" => %{"args" => raw_args, "name" => name} = call} = data,
        _
      ) do
    %{
      call_id: call["id"] || Utils.generate_tool_call_id(),
      name: name,
      arguments: raw_args,
      status: :complete,
      metadata:
        if(data["thoughtSignature"],
          do: %{thought_signature: data["thoughtSignature"]},
          else: nil
        )
    }
    |> ToolCall.new()
    |> case do
      {:ok, message} ->
        message

      {:error, %Ecto.Changeset{} = changeset} ->
        {:error, LangChainError.exception(changeset)}
    end
  end

  def do_process_response(_model, %{"error" => %{"message" => reason} = error} = response, _) do
    error_type = google_error_type(error)
    {:error, LangChainError.exception(type: error_type, message: reason, original: response)}
  end

  def do_process_response(_model, {:error, %Jason.DecodeError{} = response}, _) do
    error_message = "Received invalid JSON: #{inspect(response)}"

    {:error,
     LangChainError.exception(type: "invalid_json", message: error_message, original: response)}
  end

  def do_process_response(_model, other, _) do
    {:error,
     LangChainError.exception(
       type: "unexpected_response",
       message: "Unexpected response",
       original: other
     )}
  end

  defp parse_tool_calls(model, parts) do
    parts
    |> filter_parts_for_types(["functionCall"])
    |> Enum.map(fn part ->
      do_process_response(model, part, nil)
    end)
  end

  @doc false
  def filter_parts_for_types(parts, types) when is_list(parts) and is_list(types) do
    Enum.filter(parts, fn p ->
      Enum.any?(types, &Map.has_key?(p, &1))
    end)
  end

  @doc false
  def filter_text_parts(parts) when is_list(parts) do
    Enum.filter(parts, fn p ->
      case p do
        %{"text" => text} -> text && text != ""
        _ -> false
      end
    end)
  end

  @doc """
  Return the content parts for the message.
  """
  @spec get_message_contents(MessageDelta.t() | Message.t()) ::
          [%{String.t() => any()}] | nil
  def get_message_contents(%{content: content} = _message) when is_binary(content) do
    [%{"text" => content}]
  end

  def get_message_contents(%{content: contents} = _message) when is_list(contents) do
    Enum.map(contents, &for_api/1)
    |> List.flatten()
  end

  def get_message_contents(%{content: nil} = _message) do
    nil
  end

  # https://ai.google.dev/api/caching#Content
  # role must be either 'user' or 'model'.
  # system messages are treated by Utils.split_system_message/2 in for_api/3
  defp map_role(:assistant), do: "model"
  defp map_role(:tool), do: "model"
  defp map_role(:user), do: "user"

  defp unmap_role("model"), do: "assistant"
  defp unmap_role("user"), do: "user"
  defp unmap_role(invalid_role), do: invalid_role

  @impl ChatModel
  def provider, do: "google"

  @doc """
  Determine if an error should be retried. If `true`, a fallback LLM may be
  used. If `false`, the error is understood to be more fundamental with the
  request rather than a service issue and it should not be retried or fallback
  to another service.
  """
  @impl ChatModel
  @spec retry_on_fallback?(LangChainError.t()) :: boolean()
  def retry_on_fallback?(%LangChainError{type: "rate_limited"}), do: true
  def retry_on_fallback?(%LangChainError{type: "rate_limit_exceeded"}), do: true
  def retry_on_fallback?(%LangChainError{type: "timeout"}), do: true
  def retry_on_fallback?(%LangChainError{type: "too_many_requests"}), do: true
  def retry_on_fallback?(_), do: false

  @doc """
  Generate a config map that can later restore the model's configuration.
  """
  @impl ChatModel
  @spec serialize_config(t()) :: %{String.t() => any()}
  def serialize_config(%ChatGoogleAI{} = model) do
    Utils.to_serializable_map(
      model,
      [
        :endpoint,
        :model,
        :api_version,
        :auth_mode,
        :temperature,
        :top_p,
        :top_k,
        :thinking_config,
        :receive_timeout,
        :json_response,
        :json_schema,
        :stream,
        :safety_settings,
        :tool_choice
      ],
      @current_config_version
    )
  end

  @doc """
  Restores the model from the config.
  """
  @impl ChatModel
  def restore_from_map(%{"version" => 1} = data) do
    ChatGoogleAI.new(data)
  end

  # Empirically, each delta's token usage includes the total token usage so far,
  # so `TokenUsage.add/2` keeps the largest reading across a stream rather than
  # summing the readings.
  defp get_token_usage(%{"usageMetadata" => usage} = _response_body) do
    # extract out the reported response token usage
    TokenUsage.new!(%{
      input: Map.get(usage, "promptTokenCount", 0),
      output: Map.get(usage, "candidatesTokenCount", 0),
      raw: usage
    })
  end

  defp get_token_usage(_response_body), do: nil

  # A full list of finish reasons and their meanings can be found here:
  # https://ai.google.dev/api/generate-content#FinishReason
  defp finish_reason_to_status(nil), do: :incomplete
  defp finish_reason_to_status("STOP"), do: :complete
  defp finish_reason_to_status("SAFETY"), do: :complete
  defp finish_reason_to_status("MAX_TOKENS"), do: :length
  defp finish_reason_to_status("RECITATION"), do: :complete
  defp finish_reason_to_status("LANGUAGE"), do: :complete
  defp finish_reason_to_status("OTHER"), do: :complete
  defp finish_reason_to_status("BLOCKLIST"), do: :complete
  defp finish_reason_to_status("PROHIBITED_CONTENT"), do: :complete
  defp finish_reason_to_status("SPII"), do: :complete
  defp finish_reason_to_status("MALFORMED_FUNCTION_CALL"), do: :complete

  defp finish_reason_to_status(other) do
    Logger.warning("Unsupported finishReason in response. Reason: #{inspect(other)}")
    nil
  end

  # --- Grounding Citation Helpers ---

  @doc false
  @spec attach_grounding_citations(Message.t(), map() | nil) :: Message.t()
  def attach_grounding_citations(%Message{} = message, nil), do: message

  def attach_grounding_citations(%Message{} = message, grounding_metadata) do
    chunks = Map.get(grounding_metadata, "groundingChunks", [])
    supports = Map.get(grounding_metadata, "groundingSupports", [])

    if supports == [] do
      message
    else
      citations_by_part =
        supports
        |> Enum.flat_map(fn support ->
          segment = Map.get(support, "segment", %{})
          part_index = Map.get(segment, "partIndex", 0)
          chunk_indices = Map.get(support, "groundingChunkIndices", [])
          confidence_scores = Map.get(support, "confidenceScores", [])

          chunk_indices
          |> Enum.with_index()
          |> Enum.map(fn {chunk_index, i} ->
            chunk = Enum.at(chunks, chunk_index, %{})
            confidence = Enum.at(confidence_scores, i)

            citation = build_gemini_citation(segment, chunk, chunk_index, confidence)
            {part_index, citation}
          end)
        end)
        |> Enum.group_by(&elem(&1, 0), &elem(&1, 1))

      updated_content =
        message.content
        |> Enum.with_index()
        |> Enum.map(fn {part, idx} ->
          case Map.get(citations_by_part, idx) do
            nil -> part
            citations -> %{part | citations: citations}
          end
        end)

      %{message | content: updated_content}
    end
  end

  @doc false
  @spec attach_grounding_citations_to_part(ContentPart.t(), map() | nil, integer()) ::
          ContentPart.t()
  def attach_grounding_citations_to_part(%ContentPart{} = part, nil, _part_index), do: part

  def attach_grounding_citations_to_part(%ContentPart{} = part, grounding_metadata, part_index) do
    chunks = Map.get(grounding_metadata, "groundingChunks", [])
    supports = Map.get(grounding_metadata, "groundingSupports", [])

    citations =
      supports
      |> Enum.filter(fn support ->
        segment = Map.get(support, "segment", %{})
        Map.get(segment, "partIndex", 0) == part_index
      end)
      |> Enum.flat_map(fn support ->
        segment = Map.get(support, "segment", %{})
        chunk_indices = Map.get(support, "groundingChunkIndices", [])
        confidence_scores = Map.get(support, "confidenceScores", [])

        chunk_indices
        |> Enum.with_index()
        |> Enum.map(fn {chunk_index, i} ->
          chunk = Enum.at(chunks, chunk_index, %{})
          confidence = Enum.at(confidence_scores, i)
          build_gemini_citation(segment, chunk, chunk_index, confidence)
        end)
      end)

    case citations do
      [] -> part
      _ -> %{part | citations: citations}
    end
  end

  defp build_gemini_citation(segment, chunk, chunk_index, confidence) do
    {source_type, source_attrs} = parse_grounding_chunk(chunk)

    source_attrs = Map.put(source_attrs, :type, source_type)

    citation_attrs = %{
      cited_text: Map.get(segment, "text"),
      start_index: Map.get(segment, "startIndex"),
      end_index: Map.get(segment, "endIndex"),
      source: source_attrs,
      metadata: %{
        "provider_type" => "grounding_support",
        "chunk_index" => chunk_index
      }
    }

    citation_attrs =
      if confidence, do: Map.put(citation_attrs, :confidence, confidence), else: citation_attrs

    Citation.new!(citation_attrs)
  end

  defp parse_grounding_chunk(%{"web" => web}) do
    {:web,
     %{
       title: Map.get(web, "title"),
       url: Map.get(web, "uri")
     }}
  end

  defp parse_grounding_chunk(%{"retrievedContext" => ctx}) do
    {:document,
     %{
       title: Map.get(ctx, "title"),
       url: Map.get(ctx, "uri"),
       metadata: %{"retrieved_context" => true}
     }}
  end

  defp parse_grounding_chunk(%{"maps" => maps}) do
    {:place,
     %{
       title: Map.get(maps, "title"),
       url: Map.get(maps, "uri"),
       metadata: %{"maps" => true}
     }}
  end

  defp parse_grounding_chunk(_), do: {:web, %{}}

  defp build_grounding_message_metadata(nil), do: nil

  defp build_grounding_message_metadata(grounding_metadata) do
    %{"grounding_metadata" => grounding_metadata}
    |> maybe_add_search_entry_point(grounding_metadata)
  end

  defp maybe_add_search_entry_point(metadata, %{"searchEntryPoint" => sep})
       when not is_nil(sep) do
    Map.put(metadata, "search_entry_point", sep)
  end

  defp maybe_add_search_entry_point(metadata, _), do: metadata
end
