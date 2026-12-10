defmodule LangChain.Chains.DataExtractionChainTest do
  use LangChain.BaseCase
  use Mimic

  doctest LangChain.Chains.DataExtractionChain

  alias LangChain.Chains.LLMChain
  alias LangChain.Function
  alias LangChain.FunctionParam
  alias LangChain.Chains.DataExtractionChain
  alias LangChain.ChatModels.ChatAnthropic
  alias LangChain.ChatModels.ChatGoogleAI
  alias LangChain.ChatModels.ChatOpenAI
  alias LangChain.ChatModels.ChatOpenAIResponses
  alias LangChain.ChatModels.ChatVertexAI
  alias LangChain.LangChainError
  alias LangChain.Message
  alias LangChain.Message.ToolCall
  alias LangChain.TokenUsage

  describe "build_extract_function/1" do
    test "parameters_schema is set correctly" do
      property_config =
        [
          FunctionParam.new!(%{name: "person_name", type: :string}),
          FunctionParam.new!(%{name: "person_age", type: :number}),
          FunctionParam.new!(%{name: "person_hair_color", type: :string}),
          FunctionParam.new!(%{name: "pet_dog_name", type: :string}),
          FunctionParam.new!(%{name: "pet_dog_breed", type: :string})
        ]
        |> FunctionParam.to_parameters_schema()

      %Function{} = function = DataExtractionChain.build_extract_function(property_config)

      # the full combined JSONSchema structure for function arguments
      assert function.parameters_schema == %{
               type: "object",
               properties: %{
                 info: %{
                   type: "array",
                   items: %{
                     "type" => "object",
                     "properties" => %{
                       "pet_dog_breed" => %{"type" => "string"},
                       "pet_dog_name" => %{"type" => "string"},
                       "person_age" => %{"type" => "number"},
                       "person_hair_color" => %{"type" => "string"},
                       "person_name" => %{"type" => "string"}
                     },
                     "required" => [],
                     "additionalProperties" => false
                   }
                 }
               },
               required: ["info"]
             }
    end
  end

  describe "normalize_extraction_info/1" do
    test "wraps a single map as one row (models sometimes omit the JSON array)" do
      single_map = %{
        "person_name" => "Alex",
        "person_age" => nil,
        "person_hair_color" => "blonde",
        "pet_dog_name" => "Frosty",
        "pet_dog_breed" => "labrador"
      }

      assert {:ok, [^single_map]} = DataExtractionChain.normalize_extraction_info(single_map)
    end

    test "leaves a list of maps unchanged" do
      rows = [
        %{"person_name" => "Alex"},
        %{"person_name" => "Claudia"}
      ]

      assert {:ok, ^rows} = DataExtractionChain.normalize_extraction_info(rows)
    end

    test "returns error for non-list non-map info" do
      assert {:error, %LangChain.LangChainError{}} =
               DataExtractionChain.normalize_extraction_info("not a row")
    end
  end

  describe "extract_result/1" do
    test "returns the extracted data from the chain's tool call" do
      chain = chain_with_last_message(extraction_message())

      assert {:ok, [%{"person_name" => "Alex"}]} = DataExtractionChain.extract_result(chain)
    end

    test "returns an error when the LLM did not make the extraction tool call" do
      chain = chain_with_last_message(Message.new_assistant!(%{content: "I'm not sure."}))

      assert {:error, %LangChainError{message: message}} =
               DataExtractionChain.extract_result(chain)

      assert message =~ "Unexpected response."
    end
  end

  describe "run_chain/4" do
    setup do
      schema_parameters =
        [FunctionParam.new!(%{name: "person_name", type: :string})]
        |> FunctionParam.to_parameters_schema()

      {:ok, chat} = ChatOpenAI.new(%{model: "gpt-4o-mini-2024-07-18", stream: false})

      %{schema_parameters: schema_parameters, chat: chat}
    end

    test "returns the executed chain, exposing token usage", %{
      schema_parameters: schema_parameters,
      chat: chat
    } do
      message = extraction_message(%{usage: %TokenUsage{input: 42, output: 7}})

      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [message]} end)

      assert {:ok, %LLMChain{last_message: %Message{role: :assistant} = last_message} = chain} =
               DataExtractionChain.run_chain(chat, schema_parameters, "Alex is here.")

      assert TokenUsage.get(last_message) == %TokenUsage{input: 42, output: 7}
      assert {:ok, [%{"person_name" => "Alex"}]} = DataExtractionChain.extract_result(chain)
    end

    test "returns the chain even when the LLM did not make the extraction tool call", %{
      schema_parameters: schema_parameters,
      chat: chat
    } do
      message =
        Message.new_assistant!(%{
          content: "I'm not sure.",
          metadata: %{usage: %TokenUsage{input: 12, output: 3}}
        })

      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [message]} end)

      assert {:ok, %LLMChain{last_message: last_message} = chain} =
               DataExtractionChain.run_chain(chat, schema_parameters, "Alex is here.")

      # the usage is still reportable even though the extraction failed
      assert TokenUsage.get(last_message) == %TokenUsage{input: 12, output: 3}
      assert {:error, %LangChainError{}} = DataExtractionChain.extract_result(chain)
    end
  end

  describe "run/4" do
    setup do
      schema_parameters =
        [FunctionParam.new!(%{name: "person_name", type: :string})]
        |> FunctionParam.to_parameters_schema()

      {:ok, chat} = ChatOpenAI.new(%{model: "gpt-4o-mini-2024-07-18", stream: false})

      %{schema_parameters: schema_parameters, chat: chat}
    end

    test "returns the extracted result", %{schema_parameters: schema_parameters, chat: chat} do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, [extraction_message()]}
      end)

      assert {:ok, [%{"person_name" => "Alex"}]} =
               DataExtractionChain.run(chat, schema_parameters, "Alex is here.")
    end

    test "returns an error when the LLM did not make the extraction tool call", %{
      schema_parameters: schema_parameters,
      chat: chat
    } do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, [Message.new_assistant!(%{content: "I'm not sure."})]}
      end)

      assert {:error, %LangChainError{message: message}} =
               DataExtractionChain.run(chat, schema_parameters, "Alex is here.")

      assert message =~ "Unexpected response."
    end
  end

  describe "run_chain/4 :callbacks option" do
    setup do
      schema_parameters =
        [FunctionParam.new!(%{name: "person_name", type: :string})]
        |> FunctionParam.to_parameters_schema()

      {:ok, chat} = ChatOpenAI.new(%{model: "gpt-4o-mini-2024-07-18", stream: false})

      %{schema_parameters: schema_parameters, chat: chat}
    end

    test "registers callbacks on the internally run LLMChain", %{
      schema_parameters: schema_parameters,
      chat: chat
    } do
      test_pid = self()

      handler = %{
        on_message_processed: fn _chain, message -> send(test_pid, {:processed, message}) end,
        on_llm_token_usage: fn _chain, usage -> send(test_pid, {:usage, usage}) end
      }

      message = extraction_message(%{usage: TokenUsage.new!(%{input: 42, output: 7})})

      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [message]} end)

      assert {:ok, %LLMChain{}} =
               DataExtractionChain.run_chain(chat, schema_parameters, "Alex is here.",
                 callbacks: [handler]
               )

      assert_received {:processed, %Message{}}
      assert_received {:usage, %TokenUsage{input: 42, output: 7}}
    end

    test "are also accepted by run/4", %{schema_parameters: schema_parameters, chat: chat} do
      test_pid = self()

      handler = %{
        on_llm_token_usage: fn _chain, usage -> send(test_pid, {:usage, usage}) end
      }

      message = extraction_message(%{usage: TokenUsage.new!(%{input: 42, output: 7})})

      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [message]} end)

      assert {:ok, [%{"person_name" => "Alex"}]} =
               DataExtractionChain.run(chat, schema_parameters, "Alex is here.",
                 callbacks: [handler]
               )

      assert_received {:usage, %TokenUsage{input: 42, output: 7}}
    end

    test "fire even when the extraction tool call is missing", %{
      schema_parameters: schema_parameters,
      chat: chat
    } do
      test_pid = self()

      handler = %{
        on_llm_token_usage: fn _chain, usage -> send(test_pid, {:usage, usage}) end
      }

      message =
        Message.new_assistant!(%{
          content: "I'm not sure.",
          metadata: %{usage: TokenUsage.new!(%{input: 12, output: 3})}
        })

      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [message]} end)

      assert {:error, %LangChainError{}} =
               DataExtractionChain.run(chat, schema_parameters, "Alex is here.",
                 callbacks: [handler]
               )

      assert_received {:usage, %TokenUsage{input: 12, output: 3}}
    end
  end

  describe "run_chain/4 :custom_context option" do
    setup do
      schema_parameters =
        [FunctionParam.new!(%{name: "person_name", type: :string})]
        |> FunctionParam.to_parameters_schema()

      {:ok, chat} = ChatOpenAI.new(%{model: "gpt-4o-mini-2024-07-18", stream: false})

      %{schema_parameters: schema_parameters, chat: chat}
    end

    test "is set on the internally run LLMChain", %{
      schema_parameters: schema_parameters,
      chat: chat
    } do
      test_pid = self()

      handler = %{
        on_message_processed: fn chain, _message ->
          send(test_pid, {:custom_context, chain.custom_context})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [extraction_message()]} end)

      assert {:ok, %LLMChain{custom_context: %{conversation_id: "conv-1", request_seq: 3}}} =
               DataExtractionChain.run_chain(chat, schema_parameters, "Alex is here.",
                 callbacks: [handler],
                 custom_context: %{conversation_id: "conv-1", request_seq: 3}
               )

      assert_received {:custom_context, %{conversation_id: "conv-1", request_seq: 3}}
    end

    test "is also accepted by run/4", %{schema_parameters: schema_parameters, chat: chat} do
      test_pid = self()

      handler = %{
        on_message_processed: fn chain, _message ->
          send(test_pid, {:custom_context, chain.custom_context})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [extraction_message()]} end)

      assert {:ok, [%{"person_name" => "Alex"}]} =
               DataExtractionChain.run(chat, schema_parameters, "Alex is here.",
                 callbacks: [handler],
                 custom_context: %{conversation_id: "conv-1", request_seq: 3}
               )

      assert_received {:custom_context, %{conversation_id: "conv-1", request_seq: 3}}
    end

    test "defaults to nil", %{schema_parameters: schema_parameters, chat: chat} do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [extraction_message()]} end)

      assert {:ok, %LLMChain{custom_context: nil}} =
               DataExtractionChain.run_chain(chat, schema_parameters, "Alex is here.")
    end
  end

  describe "forcing the extraction call" do
    setup do
      schema_parameters =
        [FunctionParam.new!(%{name: "person_name", type: :string})]
        |> FunctionParam.to_parameters_schema()

      %{schema_parameters: schema_parameters}
    end

    @forced_function %{"type" => "function", "function" => %{"name" => "information_extraction"}}

    test "sets tool_choice on an OpenAI-shaped model", %{schema_parameters: schema_parameters} do
      chat = ChatOpenAI.new!(%{model: "gpt-4o-mini-2024-07-18", stream: false})

      expect(ChatOpenAI, :call, fn model, _messages, _tools ->
        send(self(), {:tool_choice, model.tool_choice})
        {:ok, [extraction_message()]}
      end)

      assert {:ok, [%{"person_name" => "Alex"}]} =
               DataExtractionChain.run(chat, schema_parameters, "Alex is here.")

      assert_received {:tool_choice, @forced_function}
    end

    test "names the function as a string for ChatOpenAIResponses", %{
      schema_parameters: schema_parameters
    } do
      chat = ChatOpenAIResponses.new!(%{model: "gpt-4o-mini", stream: false})

      expect(ChatOpenAIResponses, :call, fn model, _messages, _tools ->
        send(self(), {:tool_choice, model.tool_choice})
        {:ok, [extraction_message()]}
      end)

      assert {:ok, [%{"person_name" => "Alex"}]} =
               DataExtractionChain.run(chat, schema_parameters, "Alex is here.")

      assert_received {:tool_choice, "information_extraction"}
    end

    test "keeps a tool_choice the caller set", %{schema_parameters: schema_parameters} do
      chat =
        ChatOpenAI.new!(%{
          model: "gpt-4o-mini-2024-07-18",
          stream: false,
          tool_choice: %{"type" => "auto"}
        })

      expect(ChatOpenAI, :call, fn model, _messages, _tools ->
        send(self(), {:tool_choice, model.tool_choice})
        {:ok, [extraction_message()]}
      end)

      assert {:ok, [_]} = DataExtractionChain.run(chat, schema_parameters, "Alex is here.")

      assert_received {:tool_choice, %{"type" => "auto"}}
    end

    test "leaves ChatAnthropic unforced", %{schema_parameters: schema_parameters} do
      chat = ChatAnthropic.new!(%{model: "claude-sonnet-5-5", stream: false})

      expect(ChatAnthropic, :call, fn model, _messages, _tools ->
        send(self(), {:tool_choice, model.tool_choice})
        {:ok, [extraction_message()]}
      end)

      assert {:ok, [_]} = DataExtractionChain.run(chat, schema_parameters, "Alex is here.")

      assert_received {:tool_choice, nil}
    end

    test "sends a forced function calling config from the Gemini models", %{
      schema_parameters: schema_parameters
    } do
      forced_config = %{
        "functionCallingConfig" => %{
          "mode" => "ANY",
          "allowedFunctionNames" => ["information_extraction"]
        }
      }

      google_ai = ChatGoogleAI.new!(%{model: "gemini-2.5-flash", stream: false})

      expect(ChatGoogleAI, :call, fn model, messages, tools ->
        send(self(), {:tool_config, ChatGoogleAI.for_api(model, messages, tools)["toolConfig"]})
        {:ok, [extraction_message()]}
      end)

      assert {:ok, [_]} = DataExtractionChain.run(google_ai, schema_parameters, "Alex is here.")
      assert_received {:tool_config, ^forced_config}

      vertex_ai =
        ChatVertexAI.new!(%{model: "gemini-2.5-flash", endpoint: "http://localhost:1234/"})

      expect(ChatVertexAI, :call, fn model, messages, tools ->
        send(self(), {:tool_config, ChatVertexAI.for_api(model, messages, tools)["toolConfig"]})
        {:ok, [extraction_message()]}
      end)

      assert {:ok, [_]} = DataExtractionChain.run(vertex_ai, schema_parameters, "Alex is here.")
      assert_received {:tool_config, ^forced_config}
    end
  end

  defp extraction_message(metadata \\ nil) do
    Message.new_assistant!(%{
      tool_calls: [
        ToolCall.new!(%{
          call_id: "call_123",
          name: "information_extraction",
          arguments: %{"info" => [%{"person_name" => "Alex"}]}
        })
      ],
      metadata: metadata
    })
  end

  defp chain_with_last_message(%Message{} = message) do
    %{llm: ChatOpenAI.new!(%{model: "gpt-4o-mini-2024-07-18", stream: false})}
    |> LLMChain.new!()
    |> LLMChain.add_message(message)
  end

  # Extraction - https://js.langchain.com/docs/modules/chains/openai_functions/extraction
  @tag live_call: true, live_open_ai: true
  test "data extraction chain" do
    # JSONSchema definition
    schema_parameters =
      [
        FunctionParam.new!(%{name: "person_name", type: :string}),
        FunctionParam.new!(%{name: "person_age", type: :number}),
        FunctionParam.new!(%{name: "person_hair_color", type: :string}),
        FunctionParam.new!(%{name: "pet_dog_name", type: :string}),
        FunctionParam.new!(%{name: "pet_dog_breed", type: :string})
      ]
      |> FunctionParam.to_parameters_schema()

    # Model setup - specify the model and seed
    {:ok, chat} =
      ChatOpenAI.new(%{model: "gpt-4o-mini-2024-07-18", temperature: 0, seed: 0, stream: false})

    # run the chain, chain.run(prompt to extract data from)
    data_prompt = """
      Alex is 5 feet tall. Claudia is 4 feet taller than Alex and jumps higher than him.
      Claudia is a brunette and Alex is blonde.
      Alex's dog Frosty is a labrador and likes to play hide and seek. Identify each person and their relevant information.
    """

    {:ok, result} = DataExtractionChain.run(chat, schema_parameters, data_prompt, verbose: true)

    assert result == [
             %{
               "pet_dog_breed" => "labrador",
               "pet_dog_name" => "Frosty",
               "person_age" => nil,
               "person_hair_color" => "blonde",
               "person_name" => "Alex"
             },
             %{
               "pet_dog_breed" => nil,
               "pet_dog_name" => nil,
               "person_age" => nil,
               "person_hair_color" => "brunette",
               "person_name" => "Claudia"
             }
           ]
  end
end
