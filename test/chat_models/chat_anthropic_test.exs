defmodule LangChain.ChatModels.ChatAnthropicTest do
  use LangChain.BaseCase
  use Mimic

  doctest LangChain.ChatModels.ChatAnthropic

  alias LangChain.ChatModels.ChatAnthropic
  alias LangChain.Chains.LLMChain
  alias LangChain.Message
  alias LangChain.Message.Citation
  alias LangChain.Message.ContentPart
  alias LangChain.Message.ToolCall
  alias LangChain.Message.ToolResult
  alias LangChain.TokenUsage
  alias LangChain.Function
  alias LangChain.FunctionParam
  alias LangChain.BedrockHelpers
  alias LangChain.LangChainError
  alias LangChain.Utils.BedrockStreamDecoder
  alias LangChain.Utils.AnthropicVertexConfig

  @test_model "claude-haiku-4-5"
  @sonnet "claude-sonnet-4-6"
  @bedrock_test_model "us.anthropic.claude-haiku-4-5-20251001-v1:0"
  @vertex_test_model "claude-haiku-5-5"
  @apis [:anthropic, :anthropic_bedrock, :anthropic_vertex]

  defp hello_world(_args, _context) do
    "Hello world!"
  end

  defp api_config_for(:anthropic_bedrock) do
    %{bedrock: BedrockHelpers.bedrock_config(), model: @bedrock_test_model}
  end

  # The access token comes from `gcloud auth print-access-token`, as for the ChatVertexAI tests.
  defp api_config_for(:anthropic_vertex) do
    %{
      vertex: %{
        project_id: Application.fetch_env!(:langchain, :vertex_project_id),
        access_token: fn -> Application.fetch_env!(:langchain, :vertex_ai_key) end
      },
      model: @vertex_test_model
    }
  end

  defp api_config_for(:anthropic) do
    %{model: @test_model}
  end

  defp api_config_for(_), do: %{}

  setup context do
    api_config = api_config_for(context[:live_api])

    {:ok, hello_world} =
      Function.new(%{
        name: "hello_world",
        description: "Give a hello world greeting.",
        function: fn _args, _context -> "Hello world!" end
      })

    %{hello_world: hello_world, api_config: api_config}
  end

  describe "new/1" do
    test "works with minimal attr" do
      assert {:ok, %ChatAnthropic{} = anthropic} =
               ChatAnthropic.new(%{"model" => @test_model})

      assert anthropic.model == @test_model
    end

    test "returns error when invalid" do
      assert {:error, changeset} = ChatAnthropic.new(%{"model" => nil})
      refute changeset.valid?
      assert {"can't be blank", _} = changeset.errors[:model]
    end

    test "supports overriding the API endpoint" do
      override_url = "http://localhost:1234/v1/messages"

      model =
        ChatAnthropic.new!(%{
          endpoint: override_url
        })

      assert model.endpoint == override_url
    end

    test "supports setting json_response and json_schema" do
      json_schema = %{
        "type" => "object",
        "properties" => %{
          "name" => %{"type" => "string"},
          "age" => %{"type" => "integer"}
        },
        "required" => ["name", "age"],
        "additionalProperties" => false
      }

      {:ok, anthropic} =
        ChatAnthropic.new(%{
          "model" => @test_model,
          "json_response" => true,
          "json_schema" => json_schema
        })

      assert anthropic.json_response == true
      assert anthropic.json_schema == json_schema
    end

    test "returns error when json_response is true but json_schema is nil" do
      assert {:error, changeset} =
               ChatAnthropic.new(%{
                 "model" => @test_model,
                 "json_response" => true
               })

      refute changeset.valid?
      assert {"is required when json_response is true", _} = changeset.errors[:json_schema]
    end
  end

  describe "get_system_text/1" do
    test "returns default system message for nil" do
      result = ChatAnthropic.get_system_text(nil)
      assert result == [%{"type" => "text", "text" => "You are a helpful assistant."}]
    end

    test "returns system message for a system message" do
      result =
        ChatAnthropic.get_system_text(Message.new_system!("You are a custom helpful assistant."))

      assert result == [%{"type" => "text", "text" => "You are a custom helpful assistant."}]
    end

    test "returns system message for a system message with multiple content parts" do
      result =
        ChatAnthropic.get_system_text(
          Message.new_system!([
            ContentPart.text!("You are helpful 1."),
            ContentPart.text!("You are helpful 2.")
          ])
        )

      assert result == [
               %{"type" => "text", "text" => "You are helpful 1."},
               %{"type" => "text", "text" => "You are helpful 2."}
             ]
    end

    test "includes prompt caching" do
      msg =
        Message.new_system!([
          ContentPart.text!(
            "You are an AI assistant tasked with analyzing literary works. Your goal is to provide insightful commentary on themes, characters, and writing style.\n"
          ),
          ContentPart.text!("<the entire contents of Pride and Prejudice>",
            cache_control: true
          )
        ])

      result = ChatAnthropic.get_system_text(msg)

      assert result == [
               %{
                 "text" =>
                   "You are an AI assistant tasked with analyzing literary works. Your goal is to provide insightful commentary on themes, characters, and writing style.\n",
                 "type" => "text"
               },
               %{
                 "cache_control" => %{"type" => "ephemeral"},
                 "text" => "<the entire contents of Pride and Prejudice>",
                 "type" => "text"
               }
             ]
    end
  end

  describe "for_api/3 with messages inserted after a tool result" do
    # A user turn, an assistant tool call, and the tool result answering it.
    defp tool_call_turn do
      [
        Message.new_user!("Go!"),
        Message.new_assistant!(%{
          tool_calls: [
            ToolCall.new!(%{status: :complete, call_id: "call_1", name: "load_reference"})
          ]
        }),
        Message.new_tool_result!(%{
          tool_results: [
            ToolResult.new!(%{tool_call_id: "call_1", name: "load_reference", content: "Loaded."})
          ]
        })
      ]
    end

    test "an [assistant, user] pair stays three separate turns" do
      # The assistant message breaks the run of user-role messages, so the tool
      # result turn carries only the tool result and the user message stands as
      # a turn of its own. This is the shape `LangChain.MessageExpansion`
      # recommends for established material.
      {:ok, anthropic} = ChatAnthropic.new()

      messages =
        tool_call_turn() ++
          [
            Message.new_assistant!("The reference material."),
            Message.new_user!("Use the reference above.")
          ]

      %{messages: api_messages} = ChatAnthropic.for_api(anthropic, messages, [])

      assert [
               %{"role" => "user"},
               %{"role" => "assistant"},
               %{"role" => "user", "content" => tool_turn},
               %{"role" => "assistant", "content" => material},
               %{"role" => "user", "content" => anchor}
             ] = api_messages

      assert [%{"type" => "tool_result", "tool_use_id" => "call_1"}] = tool_turn
      assert [%{"type" => "text", "text" => "The reference material."}] = material
      assert [%{"type" => "text", "text" => "Use the reference above."}] = anchor
    end

    test "a user message directly after a tool result merges into the tool result turn" do
      # A `:tool` message serializes to `"role" => "user"`, and consecutive
      # user-role messages are combined in order. Anthropic requires tool_result
      # blocks first in a user message with any text after them, which is the
      # order produced here, so the request is valid. The text shares the tool
      # result's turn instead of standing as its own.
      {:ok, anthropic} = ChatAnthropic.new()

      messages = tool_call_turn() ++ [Message.new_user!("Use the reference above.")]

      %{messages: api_messages} = ChatAnthropic.for_api(anthropic, messages, [])

      assert [
               %{"role" => "user"},
               %{"role" => "assistant"},
               %{"role" => "user", "content" => combined}
             ] = api_messages

      assert [
               %{"type" => "tool_result", "tool_use_id" => "call_1"},
               %{"type" => "text", "text" => "Use the reference above."}
             ] = combined
    end
  end

  describe "for_api/3" do
    test "generates a map for an API call" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{
          "model" => @test_model,
          "temperature" => 1,
          "top_p" => 0.5,
          "api_key" => "api_key"
        })

      data = ChatAnthropic.for_api(anthropic, [], [])
      assert data.model == @test_model
      assert data.temperature == 1
      assert data.top_p == 0.5
    end

    test "correctly applies the system message" do
      {:ok, anthropic} = ChatAnthropic.new()

      data =
        ChatAnthropic.for_api(
          anthropic,
          [
            Message.new_system!("You are my helpful hero.")
          ],
          []
        )

      assert [%{"text" => "You are my helpful hero.", "type" => "text"}] == data[:system]
    end

    test "supports prompt caching in the system message" do
      {:ok, anthropic} = ChatAnthropic.new()

      # this example is from https://docs.anthropic.com/en/docs/build-with-claude/prompt-caching.
      data =
        ChatAnthropic.for_api(
          anthropic,
          [
            Message.new_system!([
              ContentPart.text!(
                "You are an AI assistant tasked with analyzing literary works. Your goal is to provide insightful commentary on themes, characters, and writing style.\n"
              ),
              ContentPart.text!("<the entire contents of Pride and Prejudice>",
                cache_control: true
              )
            ])
          ],
          []
        )

      assert data.system ==
               [
                 %{
                   "text" =>
                     "You are an AI assistant tasked with analyzing literary works. Your goal is to provide insightful commentary on themes, characters, and writing style.\n",
                   "type" => "text"
                 },
                 %{
                   "cache_control" => %{"type" => "ephemeral"},
                   "text" => "<the entire contents of Pride and Prejudice>",
                   "type" => "text"
                 }
               ]
    end

    test "does not include cache_control when not set" do
      {:ok, anthropic} = ChatAnthropic.new(%{model: @test_model})

      data = ChatAnthropic.for_api(anthropic, [], [])
      refute Map.has_key?(data, :cache_control)
    end

    test "includes top-level cache_control when set to ephemeral" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{
          model: @test_model,
          cache_control: %{"type" => "ephemeral"}
        })

      data = ChatAnthropic.for_api(anthropic, [], [])
      assert %{cache_control: %{"type" => "ephemeral"}} = data
    end

    test "includes top-level cache_control with TTL" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{
          model: @test_model,
          cache_control: %{"type" => "ephemeral", "ttl" => "1h"}
        })

      data = ChatAnthropic.for_api(anthropic, [], [])
      assert %{cache_control: %{"type" => "ephemeral", "ttl" => "1h"}} = data
    end

    test "top-level cache_control works alongside messages and system prompt" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{
          model: @test_model,
          cache_control: %{"type" => "ephemeral"}
        })

      data =
        ChatAnthropic.for_api(
          anthropic,
          [
            Message.new_system!("You are helpful."),
            Message.new_user!("Hello")
          ],
          []
        )

      assert %{cache_control: %{"type" => "ephemeral"}, messages: [_user_msg]} = data
      assert [%{"text" => "You are helpful.", "type" => "text"}] = data.system
    end

    test "generates a map for an API call with max_tokens set" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{
          "model" => @test_model,
          "temperature" => 1,
          "top_p" => 0.5,
          "max_tokens" => 1234
        })

      data = ChatAnthropic.for_api(anthropic, [], [])
      assert data.model == @test_model
      assert data.temperature == 1
      assert data.top_p == 0.5
      assert data.max_tokens == 1234
    end

    test "generated a map for an API call with tool_choice set correctly to auto" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{
          model: @test_model,
          tool_choice: %{"type" => "auto"}
        })

      data = ChatAnthropic.for_api(anthropic, [], [])
      assert data.model == @test_model
      assert data.tool_choice == %{"type" => "auto"}
    end

    test "generated a map for an API call with tool_choice set correctly to a specific function" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{
          model: @test_model,
          tool_choice: %{"type" => "tool", "name" => "get_weather"}
        })

      data = ChatAnthropic.for_api(anthropic, [], [])
      assert data.model == @test_model
      assert data.tool_choice == %{"type" => "tool", "name" => "get_weather"}
    end

    test "includes disable_parallel_tool_use when set in tool_choice" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{
          model: @test_model,
          tool_choice: %{"type" => "auto", "disable_parallel_tool_use" => true}
        })

      data = ChatAnthropic.for_api(anthropic, [], [])
      assert data.model == @test_model
      assert data.tool_choice == %{"type" => "auto", "disable_parallel_tool_use" => true}
    end

    test "includes disable_parallel_tool_use with specific tool" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{
          model: @test_model,
          tool_choice: %{
            "type" => "tool",
            "name" => "get_weather",
            "disable_parallel_tool_use" => true
          }
        })

      data = ChatAnthropic.for_api(anthropic, [], [])
      assert data.model == @test_model

      assert data.tool_choice == %{
               "type" => "tool",
               "name" => "get_weather",
               "disable_parallel_tool_use" => true
             }
    end

    test "adds tool definitions to map" do
      tool =
        Function.new!(%{
          name: "greet",
          description: "Give a greeting using a specific name",
          parameters: [
            FunctionParam.new!(%{
              type: :object,
              name: "person",
              required: true,
              object_properties: [
                FunctionParam.new!(%{name: "name", type: :string, required: true})
              ]
            })
          ],
          function: fn _args, _context -> :ok end
        })

      output = ChatAnthropic.for_api(ChatAnthropic.new!(), [], [tool])

      assert output[:tools] ==
               [
                 %{
                   "name" => "greet",
                   "description" => "Give a greeting using a specific name",
                   "input_schema" => %{
                     "properties" => %{
                       "person" => %{
                         "properties" => %{"name" => %{"type" => "string"}},
                         "required" => ["name"],
                         "type" => "object",
                         "additionalProperties" => false
                       }
                     },
                     "required" => ["person"],
                     "type" => "object",
                     "additionalProperties" => false
                   }
                 }
               ]
    end

    test "includes multiple tool responses into a single user message" do
      # ability to restore a conversation and continue it
      messages =
        [
          Message.new_user!("Hi."),
          Message.new_assistant!(%{
            tool_calls: [
              ToolCall.new!(%{call_id: "call_123", name: "greet1", arguments: nil}),
              ToolCall.new!(%{call_id: "call_234", name: "greet2", arguments: nil}),
              ToolCall.new!(%{call_id: "call_345", name: "greet3", arguments: nil})
            ]
          }),
          Message.new_user!("That was a lot of stuff."),
          Message.new_tool_result!(%{
            tool_results: [
              ToolResult.new!(%{tool_call_id: "call_123", content: "sudo hi 1"}),
              ToolResult.new!(%{tool_call_id: "call_234", content: "sudo hi 2"}),
              ToolResult.new!(%{tool_call_id: "call_345", content: "sudo hi 3"})
            ]
          }),
          Message.new_assistant!(%{content: "No, \"sudo hi\""})
        ]

      output = ChatAnthropic.for_api(ChatAnthropic.new!(), messages, [])

      assert output[:messages] ==
               [
                 %{"content" => [%{"text" => "Hi.", "type" => "text"}], "role" => "user"},
                 #  tool calls
                 %{
                   "role" => "assistant",
                   "content" => [
                     %{
                       "id" => "call_123",
                       "input" => %{},
                       "name" => "greet1",
                       "type" => "tool_use"
                     },
                     %{
                       "id" => "call_234",
                       "input" => %{},
                       "name" => "greet2",
                       "type" => "tool_use"
                     },
                     %{
                       "id" => "call_345",
                       "input" => %{},
                       "name" => "greet3",
                       "type" => "tool_use"
                     }
                   ]
                 },
                 #  tool result responses
                 %{
                   "role" => "user",
                   "content" => [
                     %{"text" => "That was a lot of stuff.", "type" => "text"},
                     %{
                       "content" => [%{"text" => "sudo hi 1", "type" => "text"}],
                       "is_error" => false,
                       "tool_use_id" => "call_123",
                       "type" => "tool_result"
                     },
                     %{
                       "content" => [%{"text" => "sudo hi 2", "type" => "text"}],
                       "is_error" => false,
                       "tool_use_id" => "call_234",
                       "type" => "tool_result"
                     },
                     %{
                       "content" => [%{"text" => "sudo hi 3", "type" => "text"}],
                       "is_error" => false,
                       "tool_use_id" => "call_345",
                       "type" => "tool_result"
                     }
                   ]
                 },
                 %{
                   "content" => [%{"text" => "No, \"sudo hi\"", "type" => "text"}],
                   "role" => "assistant"
                 }
               ]
    end

    test "does not include output_config when json_response is false" do
      {:ok, anthropic} = ChatAnthropic.new(%{"model" => @test_model})
      data = ChatAnthropic.for_api(anthropic, [], [])
      refute Map.has_key?(data, :output_config)
    end

    test "includes output_config when json_response is true with schema" do
      json_schema = %{
        "type" => "object",
        "properties" => %{
          "name" => %{"type" => "string"},
          "age" => %{"type" => "integer"}
        },
        "required" => ["name", "age"],
        "additionalProperties" => false
      }

      {:ok, anthropic} =
        ChatAnthropic.new(%{
          "model" => @test_model,
          "json_response" => true,
          "json_schema" => json_schema
        })

      data = ChatAnthropic.for_api(anthropic, [], [])

      assert data.output_config == %{
               "format" => %{
                 "type" => "json_schema",
                 "schema" => json_schema
               }
             }
    end

    test "sends output_config as given when json_response is false" do
      {:ok, anthropic} =
        ChatAnthropic.new(%{"model" => @test_model, "output_config" => %{"effort" => "medium"}})

      data = ChatAnthropic.for_api(anthropic, [], [])

      assert data.output_config == %{"effort" => "medium"}
    end

    test "merges the json_response format into a caller's output_config" do
      json_schema = %{"type" => "object", "properties" => %{"name" => %{"type" => "string"}}}

      {:ok, anthropic} =
        ChatAnthropic.new(%{
          "model" => @test_model,
          "json_response" => true,
          "json_schema" => json_schema,
          "output_config" => %{"effort" => "medium"}
        })

      data = ChatAnthropic.for_api(anthropic, [], [])

      assert data.output_config == %{
               "effort" => "medium",
               "format" => %{"type" => "json_schema", "schema" => json_schema}
             }
    end

    test "stringifies atom keys in output_config when merging the json_response format" do
      json_schema = %{"type" => "object"}

      {:ok, anthropic} =
        ChatAnthropic.new(%{
          model: @test_model,
          json_response: true,
          json_schema: json_schema,
          output_config: %{effort: "low", format: %{"type" => "other"}}
        })

      data = ChatAnthropic.for_api(anthropic, [], [])

      assert data.output_config == %{
               "effort" => "low",
               "format" => %{"type" => "json_schema", "schema" => json_schema}
             }
    end
  end

  describe "for_api/3 with a streamed thinking block that has empty text" do
    test "sends the merged block back with empty text and its signature" do
      model = ChatAnthropic.new!(%{model: "claude-sonnet-5-5", stream: true})

      # Under `display: "omitted"` a tool-using turn streams a thinking block
      # whose text stays empty and whose signature arrives in one delta.
      events = [
        %{
          "type" => "message_start",
          "message" => %{
            "id" => "msg_01",
            "type" => "message",
            "role" => "assistant",
            "model" => "claude-sonnet-5-5",
            "content" => [],
            "stop_reason" => nil,
            "stop_sequence" => nil,
            "usage" => %{"input_tokens" => 20, "output_tokens" => 1}
          }
        },
        %{
          "type" => "content_block_start",
          "index" => 0,
          "content_block" => %{"type" => "thinking", "thinking" => "", "signature" => ""}
        },
        %{
          "type" => "content_block_delta",
          "index" => 0,
          "delta" => %{"type" => "signature_delta", "signature" => "SIG"}
        },
        %{"type" => "content_block_stop", "index" => 0},
        %{
          "type" => "content_block_start",
          "index" => 1,
          "content_block" => %{
            "type" => "tool_use",
            "id" => "toolu_01",
            "name" => "get_weather",
            "input" => %{}
          }
        },
        %{
          "type" => "content_block_delta",
          "index" => 1,
          "delta" => %{"type" => "input_json_delta", "partial_json" => "{\"city\": \"Paris\"}"}
        },
        %{"type" => "content_block_stop", "index" => 1},
        %{
          "type" => "message_delta",
          "delta" => %{"stop_reason" => "tool_use", "stop_sequence" => nil},
          "usage" => %{"output_tokens" => 30}
        },
        %{"type" => "message_stop"}
      ]

      {:ok, assistant_msg} =
        events
        |> Enum.filter(&ChatAnthropic.relevant_event?/1)
        |> Enum.map(&ChatAnthropic.do_process_response(model, &1))
        |> List.flatten()
        |> MessageDelta.merge_deltas()
        |> MessageDelta.to_message()

      tool_msg =
        Message.new_tool_result!(%{
          tool_results: [ToolResult.new!(%{tool_call_id: "toolu_01", content: "Sunny"})]
        })

      data =
        ChatAnthropic.for_api(
          model,
          [Message.new_user!("Weather in Paris?"), assistant_msg, tool_msg],
          []
        )

      assert [_user, %{"role" => "assistant", "content" => content}, _tool] = data.messages

      assert [
               %{"type" => "thinking", "thinking" => "", "signature" => "SIG"},
               %{
                 "type" => "tool_use",
                 "id" => "toolu_01",
                 "name" => "get_weather",
                 "input" => %{"city" => "Paris"}
               }
             ] = content
    end
  end

  describe "do_process_response/2 with Bedrock" do
    setup do
      model =
        ChatAnthropic.new!(%{stream: false} |> Map.merge(api_config_for(:anthropic_bedrock)))

      %{model: model}
    end

    test "handles messages the same as Anthropics API", %{model: model} do
      response = %{
        "id" => "id-123",
        "type" => "message",
        "role" => "assistant",
        "content" => [%{"type" => "text", "text" => "Greetings!"}],
        "model" => "claude-3-haiku-20240307",
        "stop_reason" => "end_turn",
        "usage" => %{
          "cache_creation_input_tokens" => 0,
          "cache_read_input_tokens" => 0,
          "input_tokens" => 17,
          "output_tokens" => 11
        }
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.content == [ContentPart.text!("Greetings!")]
      assert is_nil(struct.index)
    end

    test "handles error messages", %{model: model} do
      error = "Invalid API key"
      message = "Received error from API: #{error}"

      assert {:error, exception} =
               ChatAnthropic.do_process_response(model, %{"message" => error})

      assert exception.type == nil
      assert exception.message == message
    end

    test "handles stream error messages", %{model: model} do
      error = "Internal error"
      message = "Stream exception received: #{inspect(error)}"

      assert {:error, exception} =
               ChatAnthropic.do_process_response(model, %{bedrock_exception: error})

      assert exception.type == nil
      assert exception.message == message
    end
  end

  describe "do_process_response/2" do
    setup do
      model = ChatAnthropic.new!(%{stream: false})
      %{model: model}
    end

    test "handles receiving a message", %{model: model} do
      response = %{
        "id" => "id-123",
        "type" => "message",
        "role" => "assistant",
        "content" => [%{"type" => "text", "text" => "Greetings!"}],
        "model" => "claude-3-haiku-20240307",
        "stop_reason" => "end_turn",
        "usage" => %{
          "cache_creation_input_tokens" => 0,
          "cache_read_input_tokens" => 0,
          "input_tokens" => 17,
          "output_tokens" => 11
        }
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.content == [ContentPart.text!("Greetings!")]
      assert is_nil(struct.index)
      refute Map.has_key?(struct.metadata, :stop_details)
    end

    test "a refusal is content filtered and reports the policy category", %{model: model} do
      response = %{
        "id" => "id-123",
        "type" => "message",
        "role" => "assistant",
        "content" => [],
        "model" => "claude-opus-4-5",
        "stop_reason" => "refusal",
        "stop_details" => %{
          "type" => "refusal",
          "category" => "cyber",
          "explanation" => "Request matched a restricted policy."
        },
        "usage" => %{"input_tokens" => 17, "output_tokens" => 0}
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.status == :content_filtered
      assert struct.content == []

      assert struct.metadata[:stop_details] == %{
               "type" => "refusal",
               "category" => "cyber",
               "explanation" => "Request matched a restricted policy."
             }
    end

    test "a refusal that stopped mid-output keeps the partial content", %{model: model} do
      response = %{
        "id" => "id-123",
        "type" => "message",
        "role" => "assistant",
        "content" => [%{"type" => "text", "text" => "Here is the first step"}],
        "model" => "claude-opus-4-5",
        "stop_reason" => "refusal",
        "stop_details" => %{"type" => "refusal", "category" => nil, "explanation" => nil},
        "usage" => %{"input_tokens" => 17, "output_tokens" => 6}
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.status == :content_filtered
      assert struct.content == [ContentPart.text!("Here is the first step")]
      assert struct.metadata[:stop_details]["type"] == "refusal"
    end

    test "a non-refusal stop reason carries a null stop_details", %{model: model} do
      response = %{
        "id" => "id-123",
        "type" => "message",
        "role" => "assistant",
        "content" => [%{"type" => "text", "text" => "Greetings!"}],
        "model" => "claude-opus-4-5",
        "stop_reason" => "end_turn",
        "stop_details" => nil,
        "usage" => %{"input_tokens" => 17, "output_tokens" => 11}
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.status == :complete
      refute Map.has_key?(struct.metadata, :stop_details)
    end

    test "handles receiving a complete message with thinking", %{model: model} do
      response = %{
        "content" => [
          %{
            "signature" =>
              "ErUBCkYIAhgCIkCjvrY94GV6fW82e0vtSzgOMjj50Xi8cgtzBCrd40+oqA/JPL0zXEzrAfm5wYXouROoJ7pdFGghKXip41uqFGT7EgykmZx29tPiUdB2z+0aDMccABirA75MuvB0miIwNHtxSOApjBf0ugl+Td/9cqDgC6sMQqXwgoQDx4OLgFBQeFi82nAidRi0+QDlcF3/Kh0nUGyGp1bFenHB7KazXjcNg2XOs9Lfz2UBG3nJVQ==",
            "thinking" =>
              "This is a basic addition problem. I need to add all the numbers together.\n\n400 + 50 = 450\n450 + 3 = 453\n\nSo the answer is 453.",
            "type" => "thinking"
          },
          %{"text" => "The sum of 400 + 50 + 3 is 453.", "type" => "text"}
        ],
        "id" => "msg_01D877HzPUSSWs881P3dSm8c",
        "model" => "claude-3-7-sonnet-20250219",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "stop_sequence" => nil,
        "type" => "message",
        "usage" => %{
          "cache_creation_input_tokens" => 0,
          "cache_read_input_tokens" => 0,
          "input_tokens" => 55,
          "output_tokens" => 74
        }
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)

      assert struct == %LangChain.Message{
               content: [
                 %LangChain.Message.ContentPart{
                   type: :thinking,
                   content:
                     "This is a basic addition problem. I need to add all the numbers together.\n\n400 + 50 = 450\n450 + 3 = 453\n\nSo the answer is 453.",
                   options: [
                     signature:
                       "ErUBCkYIAhgCIkCjvrY94GV6fW82e0vtSzgOMjj50Xi8cgtzBCrd40+oqA/JPL0zXEzrAfm5wYXouROoJ7pdFGghKXip41uqFGT7EgykmZx29tPiUdB2z+0aDMccABirA75MuvB0miIwNHtxSOApjBf0ugl+Td/9cqDgC6sMQqXwgoQDx4OLgFBQeFi82nAidRi0+QDlcF3/Kh0nUGyGp1bFenHB7KazXjcNg2XOs9Lfz2UBG3nJVQ=="
                   ]
                 },
                 %LangChain.Message.ContentPart{
                   type: :text,
                   content: "The sum of 400 + 50 + 3 is 453.",
                   options: []
                 }
               ],
               processed_content: nil,
               index: nil,
               status: :complete,
               role: :assistant,
               name: nil,
               tool_calls: [],
               tool_results: nil,
               metadata: %{
                 usage: %LangChain.TokenUsage{
                   input: 55,
                   output: 74,
                   raw: %{
                     "cache_creation_input_tokens" => 0,
                     "cache_read_input_tokens" => 0,
                     "input_tokens" => 55,
                     "output_tokens" => 74
                   }
                 }
               }
             }
    end

    test "handles receiving a complete message with redacted thinking", %{model: model} do
      # Message prompt:
      # "ANTHROPIC_MAGIC_STRING_TRIGGER_REDACTED_THINKING_46C9A13E193C177646C7398A98432ECCCE4C1253D5E2D82641AC0E52CC2876CB"

      response = %{
        "content" => [
          %{
            "data" =>
              "EtEFCkYIAhgCKkB5MF4IWF6ZUk73fPrddkcENccAG4Ctacz8IeXEagiWsu5YTopMPuNdb/xuvw2T3oX3VuWyVAg5coEqmP3HPMnkEgzSBdTdNApcEh9KxQQaDHB/cJWBjUb32VKHnSIwOck0q4wJ+lKr5dOBFnqKLORXvh1E6L4o5azEkdcn3m/VsF/z9ukn/zIVfCHl6VkoKrgEXZ9Nx0seFKT2yqdAxtihL5guHVathGDCW32fEDS/ANVtKdIm6AoDNzwpN8nIqbUWOHpJjL+vhQpJ/8NxaP4hOKM+Qp9gt50DZCOf+576mpn0BOjB52QQJ/BxzjyuJjbs8WvsvvEKpcj9/oTWoC/XPAlywlRWvXBOynlDrB8zNOBnvYqQArpGvTTNGka7SsrohBHxPymholns0nazFO8TjrzYJDrrsshi4GvfVIIfvRxQp76q244C1nCoWDeV4lOOWpb+VTwZBqkcyVfA27jyAIHhhyVfxpxi1OKNpO3+j0k3pZKsrVa54ddPoImLeVrOjPRFsgH/kK+o5n1qkDsZaEb/+vqRiyAxgg9Yz3JBG/eB2yhEtconwm70Uu+FsmRhMq0XxrifnJO3XA1NFUzM7SVZDB32xNwocYS8XQMGe8An5Wz6NfY5QpMpAtbpCD5dcyI1N84gU97dLjwbURq2HdERAc6KU0eKPImCRhqJzPps49hVdJinTSsYb/RJW10LpqKbysPb5Via7H/XD/zbeTIv3Sbtnmyw/5vSP6Mm60+XJem3iDN78kuJKNsWVqON6HCdbN/MB5wG8AqIbzhSlwR9ZzFjyIfbrnUa934xwzK0vY7da09IInfqZsKPqiTtEfps0Uv810p4kZCldJfwER9jgJRUNsohhXp6p2rWZ9xlAR3QqHlAyEO1qB+ctm1CszS2IDNltCi5xnXTXFa7D11i99UrCO1pgouaalRKedxnC1Qc9cZnUw==",
            "type" => "redacted_thinking"
          },
          %{
            "text" =>
              "I notice you've sent what appears to be some kind of test string or prompt. I don't have any special \"magic strings\" or hidden commands that would change my behavior. I'm Claude, an AI assistant made by Anthropic to be helpful, harmless, and honest.\n\nIs there something specific I can help you with today? I'm happy to answer questions, provide information, or assist with various tasks within my capabilities.",
            "type" => "text"
          }
        ],
        "id" => "msg_01NAJgmpwCPiHMLjyUkEq5Vp",
        "model" => "claude-3-7-sonnet-20250219",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "stop_sequence" => nil,
        "type" => "message",
        "usage" => %{
          "cache_creation_input_tokens" => 0,
          "cache_read_input_tokens" => 0,
          "input_tokens" => 99,
          "output_tokens" => 248
        }
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)

      assert struct == %LangChain.Message{
               content: [
                 %LangChain.Message.ContentPart{
                   type: :unsupported,
                   content:
                     "EtEFCkYIAhgCKkB5MF4IWF6ZUk73fPrddkcENccAG4Ctacz8IeXEagiWsu5YTopMPuNdb/xuvw2T3oX3VuWyVAg5coEqmP3HPMnkEgzSBdTdNApcEh9KxQQaDHB/cJWBjUb32VKHnSIwOck0q4wJ+lKr5dOBFnqKLORXvh1E6L4o5azEkdcn3m/VsF/z9ukn/zIVfCHl6VkoKrgEXZ9Nx0seFKT2yqdAxtihL5guHVathGDCW32fEDS/ANVtKdIm6AoDNzwpN8nIqbUWOHpJjL+vhQpJ/8NxaP4hOKM+Qp9gt50DZCOf+576mpn0BOjB52QQJ/BxzjyuJjbs8WvsvvEKpcj9/oTWoC/XPAlywlRWvXBOynlDrB8zNOBnvYqQArpGvTTNGka7SsrohBHxPymholns0nazFO8TjrzYJDrrsshi4GvfVIIfvRxQp76q244C1nCoWDeV4lOOWpb+VTwZBqkcyVfA27jyAIHhhyVfxpxi1OKNpO3+j0k3pZKsrVa54ddPoImLeVrOjPRFsgH/kK+o5n1qkDsZaEb/+vqRiyAxgg9Yz3JBG/eB2yhEtconwm70Uu+FsmRhMq0XxrifnJO3XA1NFUzM7SVZDB32xNwocYS8XQMGe8An5Wz6NfY5QpMpAtbpCD5dcyI1N84gU97dLjwbURq2HdERAc6KU0eKPImCRhqJzPps49hVdJinTSsYb/RJW10LpqKbysPb5Via7H/XD/zbeTIv3Sbtnmyw/5vSP6Mm60+XJem3iDN78kuJKNsWVqON6HCdbN/MB5wG8AqIbzhSlwR9ZzFjyIfbrnUa934xwzK0vY7da09IInfqZsKPqiTtEfps0Uv810p4kZCldJfwER9jgJRUNsohhXp6p2rWZ9xlAR3QqHlAyEO1qB+ctm1CszS2IDNltCi5xnXTXFa7D11i99UrCO1pgouaalRKedxnC1Qc9cZnUw==",
                   options: [type: "redacted_thinking"]
                 },
                 %LangChain.Message.ContentPart{
                   type: :text,
                   content:
                     "I notice you've sent what appears to be some kind of test string or prompt. I don't have any special \"magic strings\" or hidden commands that would change my behavior. I'm Claude, an AI assistant made by Anthropic to be helpful, harmless, and honest.\n\nIs there something specific I can help you with today? I'm happy to answer questions, provide information, or assist with various tasks within my capabilities.",
                   options: []
                 }
               ],
               processed_content: nil,
               index: nil,
               status: :complete,
               role: :assistant,
               name: nil,
               tool_calls: [],
               tool_results: nil,
               metadata: %{
                 usage: %LangChain.TokenUsage{
                   input: 99,
                   output: 248,
                   raw: %{
                     "cache_creation_input_tokens" => 0,
                     "cache_read_input_tokens" => 0,
                     "input_tokens" => 99,
                     "output_tokens" => 248
                   }
                 }
               }
             }
    end

    test "handles receiving a message_start event and parses usage to metadata", %{model: model} do
      response = %{
        "message" => %{
          "content" => [],
          "id" => "msg_017vYxGobHipWyoZT5uDbGnJ",
          "model" => @sonnet,
          "role" => "assistant",
          "stop_reason" => nil,
          "stop_sequence" => nil,
          "type" => "message",
          "usage" => %{
            "cache_creation_input_tokens" => 0,
            "cache_read_input_tokens" => 0,
            "input_tokens" => 55,
            "output_tokens" => 4
          }
        },
        "type" => "message_start"
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.content == []

      assert struct.metadata[:usage] ==
               TokenUsage.new!(%{
                 input: 55,
                 output: 4,
                 raw: %{
                   "cache_creation_input_tokens" => 0,
                   "cache_read_input_tokens" => 0,
                   "input_tokens" => 55,
                   "output_tokens" => 4
                 }
               })

      assert is_nil(struct.index)
    end

    test "handles receiving a delta message done with usage", %{model: model} do
      response = %{
        "type" => "message_delta",
        "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
        "usage" => %{"output_tokens" => 80}
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.content == nil
      assert struct.status == :complete
      assert struct.index == nil

      assert struct.metadata[:usage] ==
               TokenUsage.new!(%{
                 input: nil,
                 output: 80,
                 raw: %{"output_tokens" => 80}
               })
    end

    test "a streamed refusal is content filtered and reports the policy category", %{model: model} do
      response = %{
        "type" => "message_delta",
        "delta" => %{
          "stop_reason" => "refusal",
          "stop_sequence" => nil,
          "stop_details" => %{
            "type" => "refusal",
            "category" => "bio",
            "explanation" => "Request matched a restricted policy."
          }
        },
        "usage" => %{"output_tokens" => 12}
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.status == :content_filtered

      assert struct.metadata[:stop_details] == %{
               "type" => "refusal",
               "category" => "bio",
               "explanation" => "Request matched a restricted policy."
             }
    end

    test "a streamed refusal reports stop_details sent at the event level", %{model: model} do
      response = %{
        "type" => "message_delta",
        "delta" => %{"stop_reason" => "refusal", "stop_sequence" => nil},
        "stop_details" => %{"type" => "refusal", "category" => "cyber"},
        "usage" => %{"output_tokens" => 12}
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.status == :content_filtered
      assert struct.metadata[:stop_details] == %{"type" => "refusal", "category" => "cyber"}
    end

    test "a streamed refusal survives merging into the assembled message", %{model: model} do
      start_event = %{
        "type" => "message_start",
        "message" => %{
          "type" => "message",
          "role" => "assistant",
          "content" => [],
          "usage" => %{"input_tokens" => 14, "output_tokens" => 1}
        }
      }

      text_event = %{
        "type" => "content_block_delta",
        "index" => 0,
        "delta" => %{"type" => "text_delta", "text" => "Here is the first step"}
      }

      stop_event = %{
        "type" => "message_delta",
        "delta" => %{
          "stop_reason" => "refusal",
          "stop_sequence" => nil,
          "stop_details" => %{"type" => "refusal", "category" => "cyber"}
        },
        "usage" => %{"output_tokens" => 12}
      }

      deltas =
        Enum.map(
          [start_event, text_event, stop_event],
          &ChatAnthropic.do_process_response(model, &1)
        )

      merged = MessageDelta.merge_deltas(deltas)
      assert merged.status == :content_filtered
      assert merged.metadata[:stop_details] == %{"type" => "refusal", "category" => "cyber"}

      assert {:ok, %Message{} = message} = MessageDelta.to_message(merged)
      assert message.status == :content_filtered
      assert message.content == [ContentPart.text!("Here is the first step")]
      assert message.metadata[:stop_details] == %{"type" => "refusal", "category" => "cyber"}
      # `message_delta` closes with the totals for the message, so its 12 output
      # tokens replace the 1 opened with rather than adding to it. The input
      # count it does not repeat carries forward from `message_start`.
      assert message.metadata[:usage].input == 14
      assert message.metadata[:usage].output == 12
    end

    test "handles receiving a content_block_start event for text", %{model: model} do
      response = %{
        "type" => "content_block_start",
        "index" => 0,
        "content_block" => %{"type" => "text", "text" => ""}
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.content == %ContentPart{type: :text, options: [], content: ""}
      assert struct.index == 0
    end

    test "handles receiving a content_block_delta event for text", %{model: model} do
      response = %{
        "type" => "content_block_delta",
        "index" => 0,
        "delta" => %{"type" => "text_delta", "text" => "Hello"}
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.content == ContentPart.text!("Hello")
      assert struct.index == 0
    end

    test "handles receiving a content_block_start event for tool call", %{model: model} do
      response = %{
        "type" => "content_block_start",
        "index" => 0,
        "content_block" => %{
          "type" => "tool_use",
          "id" => "toolu_01T1x1fJ34qAmk2tNTrN7Up6",
          "name" => "do_something"
        }
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.content == nil
      assert is_nil(struct.index)

      assert [
               %LangChain.Message.ToolCall{
                 status: :incomplete,
                 type: :function,
                 call_id: "toolu_01T1x1fJ34qAmk2tNTrN7Up6",
                 name: "do_something",
                 arguments: nil,
                 index: 0
               }
             ] == struct.tool_calls
    end

    test "handles receiving a content_block_delta event for tool call", %{model: model} do
      response = %{
        "type" => "content_block_delta",
        "index" => 0,
        "delta" => %{"type" => "input_json_delta", "partial_json" => "{\"pr"}
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      [tool_call] = struct.tool_calls
      assert tool_call.type == :function
      assert tool_call.arguments == "{\"pr"
      assert tool_call.index == 0
    end

    test "handles receiving a message_delta event", %{model: model} do
      response = %{
        "type" => "message_delta",
        "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
        "usage" => %{"output_tokens" => 47}
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.content == nil
      assert struct.status == :complete
      assert struct.index == nil
    end

    test "handles receiving a tool call with no parameters", %{model: model} do
      response = %{
        "content" => [
          %{"id" => "toolu_0123", "input" => %{}, "name" => "hello_world", "type" => "tool_use"}
        ],
        "id" => "msg_0123",
        "model" => "claude-3-haiku-20240307",
        "role" => "assistant",
        "stop_reason" => "tool_use",
        "stop_sequence" => nil,
        "type" => "message",
        "usage" => %{"input_tokens" => 324, "output_tokens" => 36}
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)

      assert struct.role == :assistant
      [%ToolCall{} = call] = struct.tool_calls
      assert call.type == :function
      assert call.status == :complete
      assert call.call_id == "toolu_0123"
      assert call.name == "hello_world"
      # detects empty and returns nil
      assert call.arguments == nil
    end

    test "handles receiving a tool call with nested empty properties supplied", %{model: model} do
      response = %{
        "content" => [
          %{
            "id" => "toolu_0123",
            "input" => %{"properties" => %{}},
            "name" => "hello_world",
            "type" => "tool_use"
          }
        ],
        "role" => "assistant",
        "stop_reason" => "tool_use",
        "stop_sequence" => nil,
        "type" => "message",
        "usage" => %{"input_tokens" => 324, "output_tokens" => 36}
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)

      assert struct.role == :assistant
      [%ToolCall{} = call] = struct.tool_calls
      assert call.type == :function
      assert call.status == :complete
      assert call.call_id == "toolu_0123"
      assert call.name == "hello_world"
      # detects empty and returns as nil
      assert call.arguments == nil
    end

    test "handles receiving text and a tool_use in same message", %{model: model} do
      response = %{
        "id" => "msg_01Aq9w938a90dw8q",
        "model" => @test_model,
        "stop_reason" => "tool_use",
        "role" => "assistant",
        "content" => [
          %{
            "type" => "text",
            "text" =>
              "<thinking>I need to use the get_weather, and the user wants SF, which is likely San Francisco, CA.</thinking>"
          },
          %{
            "type" => "tool_use",
            "id" => "toolu_0123",
            "name" => "get_weather",
            "input" => %{"location" => "San Francisco, CA", "unit" => "celsius"}
          }
        ],
        "type" => "message",
        "usage" => %{"input_tokens" => 324, "output_tokens" => 36}
      }

      assert %Message{} = struct = ChatAnthropic.do_process_response(model, response)

      assert struct.role == :assistant
      assert struct.status == :complete

      assert struct.content == [
               ContentPart.text!(
                 "<thinking>I need to use the get_weather, and the user wants SF, which is likely San Francisco, CA.</thinking>"
               )
             ]

      [%ToolCall{} = call] = struct.tool_calls
      assert call.type == :function
      assert call.status == :complete
      assert call.call_id == "toolu_0123"
      assert call.name == "get_weather"
      assert call.arguments == %{"location" => "San Francisco, CA", "unit" => "celsius"}
    end

    test "handles receiving overloaded error", %{model: model} do
      response = %{
        "type" => "error",
        "error" => %{
          "details" => nil,
          "type" => "overloaded_error",
          "message" => "Overloaded"
        }
      }

      assert {:error, exception} = ChatAnthropic.do_process_response(model, response)

      assert exception.type == "overloaded_error"
      assert exception.message == "Overloaded"
    end

    test "handles received thinking content blocks", %{model: model} do
      response = %{
        "delta" => %{"thinking" => "Let's ad", "type" => "thinking_delta"},
        "index" => 0,
        "type" => "content_block_delta"
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)

      assert struct.role == :assistant
      assert struct.content == ContentPart.new!(%{type: :thinking, content: "Let's ad"})
      assert struct.index == 0
    end

    test "handles received thinking signature", %{model: model} do
      response = %{
        "delta" => %{
          "signature" =>
            "ErUBCkYIARgCIkCspHHl1+BPuvAExtRMzy6e6DGYV4vI7D8dgqnzLm7RbQ5e4j+aAopCyq29fZqUNNdZbOLleuq/DYIyXjX4HIyIEgwE4N3Vb+9hzkFk/NwaDOy3fw0f0zqRZhAk4CIwp18hR9UsOWYC+pkvt1SnIOGCXBcLdwUxIoUeG3z6WfNwWJV7fulSvz7EVCN5ypzwKh2m/EY9LS1DK1EdUc770O8XdI/j4i0ibc8zRNIjvA==",
          "type" => "signature_delta"
        },
        "index" => 0,
        "type" => "content_block_delta"
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)

      assert struct.role == :assistant

      assert struct.content ==
               ContentPart.new!(%{
                 type: :thinking,
                 options: [
                   signature:
                     "ErUBCkYIARgCIkCspHHl1+BPuvAExtRMzy6e6DGYV4vI7D8dgqnzLm7RbQ5e4j+aAopCyq29fZqUNNdZbOLleuq/DYIyXjX4HIyIEgwE4N3Vb+9hzkFk/NwaDOy3fw0f0zqRZhAk4CIwp18hR9UsOWYC+pkvt1SnIOGCXBcLdwUxIoUeG3z6WfNwWJV7fulSvz7EVCN5ypzwKh2m/EY9LS1DK1EdUc770O8XdI/j4i0ibc8zRNIjvA=="
                 ]
               })

      assert struct.index == 0
    end

    test "handles a streamed thinking response", %{model: model} do
      processed =
        [
          %{
            "message" => %{
              "content" => [],
              "id" => "msg_017vYxGobHipWyoZT5uDbGnJ",
              "model" => "claude-3-7-sonnet-20250219",
              "role" => "assistant",
              "stop_reason" => nil,
              "stop_sequence" => nil,
              "type" => "message",
              "usage" => %{
                "cache_creation_input_tokens" => 0,
                "cache_read_input_tokens" => 0,
                "input_tokens" => 55,
                "output_tokens" => 4
              }
            },
            "type" => "message_start"
          },
          %{
            "content_block" => %{"signature" => "", "thinking" => "", "type" => "thinking"},
            "index" => 0,
            "type" => "content_block_start"
          },
          %{"type" => "ping"},
          %{
            "delta" => %{"thinking" => "Let's ad", "type" => "thinking_delta"},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "thinking" => "d these numbers.\n400 + 50 = 450\n450 ",
              "type" => "thinking_delta"
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"thinking" => "+ 3 = 453\n\nSo 400 + 50", "type" => "thinking_delta"},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"thinking" => " + 3 = 453", "type" => "thinking_delta"},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "signature" =>
                "ErUBCkYIARgCIkCspHHl1+BPuvAExtRMzy6e6DGYV4vI7D8dgqnzLm7RbQ5e4j+aAopCyq29fZqUNNdZbOLleuq/DYIyXjX4HIyIEgwE4N3Vb+9hzkFk/NwaDOy3fw0f0zqRZhAk4CIwp18hR9UsOWYC+pkvt1SnIOGCXBcLdwUxIoUeG3z6WfNwWJV7fulSvz7EVCN5ypzwKh2m/EY9LS1DK1EdUc770O8XdI/j4i0ibc8zRNIjvA==",
              "type" => "signature_delta"
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{"index" => 0, "type" => "content_block_stop"},
          %{
            "content_block" => %{"text" => "", "type" => "text"},
            "index" => 1,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{
              "text" => "The answer is 453.\n\n400 + 50 = 450\n450 + 3 =",
              "type" => "text_delta"
            },
            "index" => 1,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"text" => " 453", "type" => "text_delta"},
            "index" => 1,
            "type" => "content_block_delta"
          },
          %{"index" => 1, "type" => "content_block_stop"},
          %{
            "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
            "type" => "message_delta",
            "usage" => %{"output_tokens" => 80}
          },
          %{"type" => "message_stop"}
        ]
        |> Enum.filter(&ChatAnthropic.relevant_event?/1)
        |> Enum.map(&ChatAnthropic.do_process_response(model, &1))

      expected = [
        %LangChain.MessageDelta{
          content: [],
          status: :incomplete,
          index: nil,
          role: :assistant,
          tool_calls: nil,
          metadata: %{
            usage: %LangChain.TokenUsage{
              input: 55,
              output: 4,
              raw: %{
                "cache_creation_input_tokens" => 0,
                "cache_read_input_tokens" => 0,
                "input_tokens" => 55,
                "output_tokens" => 4
              }
            }
          }
        },
        %LangChain.MessageDelta{
          content:
            ContentPart.new!(%{
              type: :thinking,
              content: "",
              options: [signature: ""]
            }),
          status: :incomplete,
          index: 0,
          role: :assistant,
          tool_calls: nil,
          metadata: nil
        },
        %LangChain.MessageDelta{
          content:
            ContentPart.new!(%{
              type: :thinking,
              content: "Let's ad"
            }),
          status: :incomplete,
          index: 0,
          role: :assistant,
          tool_calls: nil,
          metadata: nil
        },
        %LangChain.MessageDelta{
          content:
            ContentPart.new!(%{
              type: :thinking,
              content: "d these numbers.\n400 + 50 = 450\n450 "
            }),
          status: :incomplete,
          index: 0,
          role: :assistant,
          tool_calls: nil,
          metadata: nil
        },
        %LangChain.MessageDelta{
          content:
            ContentPart.new!(%{
              type: :thinking,
              content: "+ 3 = 453\n\nSo 400 + 50"
            }),
          status: :incomplete,
          index: 0,
          role: :assistant,
          tool_calls: nil,
          metadata: nil
        },
        %LangChain.MessageDelta{
          content:
            ContentPart.new!(%{
              type: :thinking,
              content: " + 3 = 453"
            }),
          status: :incomplete,
          index: 0,
          role: :assistant,
          tool_calls: nil,
          metadata: nil
        },
        %LangChain.MessageDelta{
          content:
            ContentPart.new!(%{
              type: :thinking,
              content: nil,
              options: [
                signature:
                  "ErUBCkYIARgCIkCspHHl1+BPuvAExtRMzy6e6DGYV4vI7D8dgqnzLm7RbQ5e4j+aAopCyq29fZqUNNdZbOLleuq/DYIyXjX4HIyIEgwE4N3Vb+9hzkFk/NwaDOy3fw0f0zqRZhAk4CIwp18hR9UsOWYC+pkvt1SnIOGCXBcLdwUxIoUeG3z6WfNwWJV7fulSvz7EVCN5ypzwKh2m/EY9LS1DK1EdUc770O8XdI/j4i0ibc8zRNIjvA=="
              ]
            }),
          status: :incomplete,
          index: 0,
          role: :assistant,
          tool_calls: nil,
          metadata: nil
        },
        %LangChain.MessageDelta{
          content:
            ContentPart.new!(%{
              type: :text,
              content: ""
            }),
          status: :incomplete,
          index: 1,
          role: :assistant,
          tool_calls: nil,
          metadata: nil
        },
        %LangChain.MessageDelta{
          content:
            ContentPart.new!(%{
              type: :text,
              content: "The answer is 453.\n\n400 + 50 = 450\n450 + 3 ="
            }),
          status: :incomplete,
          index: 1,
          role: :assistant,
          tool_calls: nil,
          metadata: nil
        },
        %LangChain.MessageDelta{
          content:
            ContentPart.new!(%{
              type: :text,
              content: " 453"
            }),
          status: :incomplete,
          index: 1,
          role: :assistant,
          tool_calls: nil,
          metadata: nil
        },
        %LangChain.MessageDelta{
          content: nil,
          status: :complete,
          index: nil,
          role: :assistant,
          tool_calls: nil,
          metadata: %{
            usage: %LangChain.TokenUsage{
              input: nil,
              output: 80,
              raw: %{"output_tokens" => 80}
            }
          }
        }
      ]

      assert processed == expected
    end

    test "handles a streamed thinking response with redacted_thinking data", %{model: model} do
      # NOTE: Modified to compress some of the deltas for length
      processed =
        [
          %{
            "message" => %{
              "content" => [],
              "id" => "msg_01RsGSfsGLQb6yhuzWMBQSg1",
              "model" => "claude-3-7-sonnet-20250219",
              "role" => "assistant",
              "stop_reason" => nil,
              "stop_sequence" => nil,
              "type" => "message",
              "usage" => %{
                "cache_creation_input_tokens" => 0,
                "cache_read_input_tokens" => 0,
                "input_tokens" => 99,
                "output_tokens" => 128
              }
            },
            "type" => "message_start"
          },
          %{
            "content_block" => %{
              "data" =>
                "EvQECkYIAhgCKkDvEa/WZMw1F/dtvM39wAkA/15hBdsvURBke1dUppZjaXioL+jyNrIyDrh3dWAo89tXAxfh0Q/dUW47okn3GKF3EgwaAHR6sf2mjOXvnKQaDFn6KLce6N0KixDL7yIwW0Sc4Niv2Smpa2ORkILXaxruojR4GbyljCyre9xxvciM35PnDNvT5jVAYS1peE4oKtsDKogDdVs4tobPY1LPCfduO/EZM16fvK2rmPV9BNB+S0/kvjMBwnk7pNfosLkqB/ZFyqyJIkqAHKH+AW+Xoa+P17AkINS41qIIAM0U784Xee6hCSHQ2Cb9s8oGvbksLLONSwMi7IWJmXyTslMRSBX4VfOIDzkoWVtXH1/Vq1UQCAFgKc5TZM0FtycCsFycZtTDhgcc/1+jwgWndNBB8LDQfTdfvgdxHbbj8/7pyqYWUsGPT/7HYksbkcVBoKLBYvGB0pFrSZiK6ypgXuJyNLJ7jjA4DXyvHe4EWxnZgyFwECmWDan5gGlH+LkG0NfZuEOEWw8XJGKjDIp1EgIw8jGqZ2uzPNpQlIOoJ3XiV9qPxHjN2wKu9u1UDUpk58p5LxkDPV+nY/lAiP0usJyekBEoTZTuQvXmJRt7i9KRrT9xitA3qAl1vAMwSnRQu4LhLeMZWcNKdsVPaWmQcAVrhxvXHBy4cEzb2C3wkCFPjN/98vAHmhXrTbuI2Jx3/VLD23T9XYai56aABEYDeFvstaRYAos1Aa0qknoOmHKPdeNuE+SRGw59BDdTgYQKlWEjU/EHchyGLbjAu3KOCbWK2l5LbSv9upDsp701Xyf9oQByMwTVyytgZwCFexq/bBgB",
              "type" => "redacted_thinking"
            },
            "index" => 0,
            "type" => "content_block_start"
          },
          %{"type" => "ping"},
          %{"index" => 0, "type" => "content_block_stop"},
          %{
            "content_block" => %{
              "data" =>
                "EuYCCkYIAhgCKkBSkyxhK6POgXTXPAclNtjp78AAASV2HS2ZAzZR2lv0Okejxi0rgTIgr9ClXtxQdar10138sgdmjM7wbCgkb3dSEgw2scaN2MhglBVrItgaDASQ2DnWN3hUfTcgoSIwgWHGG0VsLZ5LMZRO0FLhjCTnUE3SZBhNwsf0jDdsTgsyhyHbR1Pv7DFuJ4ZgKZ6GKs0B8cML342Jo3TOR4ZH1VeYuXPjeLzdEIH5y/oDje6YRoNc0ms9haqifiVYwvQaVFdFwl3H/Cca1/Bg57zdtyrUl6PyYRTM7XIwRkbGWc7nSnAF8Jr0YslZRMThjM1Fw/Ygrp/X6o3Wth9YNU9dSNirIois0fAdgxUaik0tNVqXOeoLGiKk8UfNrY8y5lGhqah6OCk7dzhU0azns6OmflRIpvqMqXGlPZIxxxTHwZCVD02Sri+LHNl87dIr2k6rOQq7KOwG0ViNIGxt3KCiIRgB",
              "type" => "redacted_thinking"
            },
            "index" => 1,
            "type" => "content_block_start"
          },
          %{"index" => 1, "type" => "content_block_stop"},
          %{
            "content_block" => %{"text" => "", "type" => "text"},
            "index" => 2,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{
              "text" => "I notice you've sent what appears to be some",
              "type" => "text_delta"
            },
            "index" => 2,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "text" => " kind of test string or trigger phrase.",
              "type" => "text_delta"
            },
            "index" => 2,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
            "type" => "message_delta",
            "usage" => %{"output_tokens" => 234}
          },
          %{"type" => "message_stop"}
        ]
        |> Enum.filter(&ChatAnthropic.relevant_event?/1)
        |> Enum.map(&ChatAnthropic.do_process_response(model, &1))

      # merge the deltas and convert to a message
      {:ok, %Message{} = merged} =
        MessageDelta.merge_deltas(processed) |> MessageDelta.to_message()

      # IO.inspect(merged, label: "PROCESSED")
      assert merged == %LangChain.Message{
               content: [
                 %LangChain.Message.ContentPart{
                   type: :unsupported,
                   content:
                     "EvQECkYIAhgCKkDvEa/WZMw1F/dtvM39wAkA/15hBdsvURBke1dUppZjaXioL+jyNrIyDrh3dWAo89tXAxfh0Q/dUW47okn3GKF3EgwaAHR6sf2mjOXvnKQaDFn6KLce6N0KixDL7yIwW0Sc4Niv2Smpa2ORkILXaxruojR4GbyljCyre9xxvciM35PnDNvT5jVAYS1peE4oKtsDKogDdVs4tobPY1LPCfduO/EZM16fvK2rmPV9BNB+S0/kvjMBwnk7pNfosLkqB/ZFyqyJIkqAHKH+AW+Xoa+P17AkINS41qIIAM0U784Xee6hCSHQ2Cb9s8oGvbksLLONSwMi7IWJmXyTslMRSBX4VfOIDzkoWVtXH1/Vq1UQCAFgKc5TZM0FtycCsFycZtTDhgcc/1+jwgWndNBB8LDQfTdfvgdxHbbj8/7pyqYWUsGPT/7HYksbkcVBoKLBYvGB0pFrSZiK6ypgXuJyNLJ7jjA4DXyvHe4EWxnZgyFwECmWDan5gGlH+LkG0NfZuEOEWw8XJGKjDIp1EgIw8jGqZ2uzPNpQlIOoJ3XiV9qPxHjN2wKu9u1UDUpk58p5LxkDPV+nY/lAiP0usJyekBEoTZTuQvXmJRt7i9KRrT9xitA3qAl1vAMwSnRQu4LhLeMZWcNKdsVPaWmQcAVrhxvXHBy4cEzb2C3wkCFPjN/98vAHmhXrTbuI2Jx3/VLD23T9XYai56aABEYDeFvstaRYAos1Aa0qknoOmHKPdeNuE+SRGw59BDdTgYQKlWEjU/EHchyGLbjAu3KOCbWK2l5LbSv9upDsp701Xyf9oQByMwTVyytgZwCFexq/bBgB",
                   options: [type: "redacted_thinking"]
                 },
                 %LangChain.Message.ContentPart{
                   type: :unsupported,
                   content:
                     "EuYCCkYIAhgCKkBSkyxhK6POgXTXPAclNtjp78AAASV2HS2ZAzZR2lv0Okejxi0rgTIgr9ClXtxQdar10138sgdmjM7wbCgkb3dSEgw2scaN2MhglBVrItgaDASQ2DnWN3hUfTcgoSIwgWHGG0VsLZ5LMZRO0FLhjCTnUE3SZBhNwsf0jDdsTgsyhyHbR1Pv7DFuJ4ZgKZ6GKs0B8cML342Jo3TOR4ZH1VeYuXPjeLzdEIH5y/oDje6YRoNc0ms9haqifiVYwvQaVFdFwl3H/Cca1/Bg57zdtyrUl6PyYRTM7XIwRkbGWc7nSnAF8Jr0YslZRMThjM1Fw/Ygrp/X6o3Wth9YNU9dSNirIois0fAdgxUaik0tNVqXOeoLGiKk8UfNrY8y5lGhqah6OCk7dzhU0azns6OmflRIpvqMqXGlPZIxxxTHwZCVD02Sri+LHNl87dIr2k6rOQq7KOwG0ViNIGxt3KCiIRgB",
                   options: [type: "redacted_thinking"]
                 },
                 %LangChain.Message.ContentPart{
                   type: :text,
                   content:
                     "I notice you've sent what appears to be some kind of test string or trigger phrase.",
                   options: []
                 }
               ],
               processed_content: nil,
               index: 2,
               status: :complete,
               role: :assistant,
               name: nil,
               tool_calls: [],
               tool_results: nil,
               metadata: %{
                 usage: %LangChain.TokenUsage{
                   input: 99,
                   output: 234,
                   raw: %{
                     "cache_creation_input_tokens" => 0,
                     "cache_read_input_tokens" => 0,
                     "input_tokens" => 99,
                     "output_tokens" => 234
                   }
                 }
               }
             }

      # going back to the server should keep the redacted_thinking data
      data = ChatAnthropic.message_for_api(merged)
      # IO.inspect(data, label: "DATA")
      assert data == %{
               "content" => [
                 %{
                   "data" =>
                     "EvQECkYIAhgCKkDvEa/WZMw1F/dtvM39wAkA/15hBdsvURBke1dUppZjaXioL+jyNrIyDrh3dWAo89tXAxfh0Q/dUW47okn3GKF3EgwaAHR6sf2mjOXvnKQaDFn6KLce6N0KixDL7yIwW0Sc4Niv2Smpa2ORkILXaxruojR4GbyljCyre9xxvciM35PnDNvT5jVAYS1peE4oKtsDKogDdVs4tobPY1LPCfduO/EZM16fvK2rmPV9BNB+S0/kvjMBwnk7pNfosLkqB/ZFyqyJIkqAHKH+AW+Xoa+P17AkINS41qIIAM0U784Xee6hCSHQ2Cb9s8oGvbksLLONSwMi7IWJmXyTslMRSBX4VfOIDzkoWVtXH1/Vq1UQCAFgKc5TZM0FtycCsFycZtTDhgcc/1+jwgWndNBB8LDQfTdfvgdxHbbj8/7pyqYWUsGPT/7HYksbkcVBoKLBYvGB0pFrSZiK6ypgXuJyNLJ7jjA4DXyvHe4EWxnZgyFwECmWDan5gGlH+LkG0NfZuEOEWw8XJGKjDIp1EgIw8jGqZ2uzPNpQlIOoJ3XiV9qPxHjN2wKu9u1UDUpk58p5LxkDPV+nY/lAiP0usJyekBEoTZTuQvXmJRt7i9KRrT9xitA3qAl1vAMwSnRQu4LhLeMZWcNKdsVPaWmQcAVrhxvXHBy4cEzb2C3wkCFPjN/98vAHmhXrTbuI2Jx3/VLD23T9XYai56aABEYDeFvstaRYAos1Aa0qknoOmHKPdeNuE+SRGw59BDdTgYQKlWEjU/EHchyGLbjAu3KOCbWK2l5LbSv9upDsp701Xyf9oQByMwTVyytgZwCFexq/bBgB",
                   "type" => "redacted_thinking"
                 },
                 %{
                   "data" =>
                     "EuYCCkYIAhgCKkBSkyxhK6POgXTXPAclNtjp78AAASV2HS2ZAzZR2lv0Okejxi0rgTIgr9ClXtxQdar10138sgdmjM7wbCgkb3dSEgw2scaN2MhglBVrItgaDASQ2DnWN3hUfTcgoSIwgWHGG0VsLZ5LMZRO0FLhjCTnUE3SZBhNwsf0jDdsTgsyhyHbR1Pv7DFuJ4ZgKZ6GKs0B8cML342Jo3TOR4ZH1VeYuXPjeLzdEIH5y/oDje6YRoNc0ms9haqifiVYwvQaVFdFwl3H/Cca1/Bg57zdtyrUl6PyYRTM7XIwRkbGWc7nSnAF8Jr0YslZRMThjM1Fw/Ygrp/X6o3Wth9YNU9dSNirIois0fAdgxUaik0tNVqXOeoLGiKk8UfNrY8y5lGhqah6OCk7dzhU0azns6OmflRIpvqMqXGlPZIxxxTHwZCVD02Sri+LHNl87dIr2k6rOQq7KOwG0ViNIGxt3KCiIRgB",
                   "type" => "redacted_thinking"
                 },
                 %{
                   "text" =>
                     "I notice you've sent what appears to be some kind of test string or trigger phrase.",
                   "type" => "text"
                 }
               ],
               "role" => "assistant"
             }
    end

    # -- Citation tests --

    test "handles receiving a non-streaming response with char_location citations", %{
      model: model
    } do
      response = %{
        "id" => "msg_123",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 100, "output_tokens" => 50},
        "content" => [
          %{"type" => "text", "text" => "According to the document, "},
          %{
            "type" => "text",
            "text" => "the sky is blue",
            "citations" => [
              %{
                "type" => "char_location",
                "cited_text" => "The sky is blue.",
                "document_index" => 0,
                "document_title" => "Science Facts",
                "start_char_index" => 0,
                "end_char_index" => 16
              }
            ]
          }
        ]
      }

      result = ChatAnthropic.do_process_response(model, response)
      assert %Message{} = msg = result

      assert [part1, part2] = msg.content
      assert part1.content == "According to the document, "
      assert part1.citations == []

      assert part2.content == "the sky is blue"
      assert [%Citation{} = citation] = part2.citations
      assert citation.cited_text == "The sky is blue."
      assert citation.source.type == :document
      assert citation.source.title == "Science Facts"
      assert citation.source.document_id == "0"
      assert citation.metadata["provider_type"] == "char_location"
      assert citation.metadata["start_char_index"] == 0
      assert citation.metadata["end_char_index"] == 16
    end

    test "handles receiving a non-streaming response with page_location citations", %{
      model: model
    } do
      response = %{
        "id" => "msg_124",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 100, "output_tokens" => 50},
        "content" => [
          %{
            "type" => "text",
            "text" => "on page 3 it says",
            "citations" => [
              %{
                "type" => "page_location",
                "cited_text" => "Important finding.",
                "document_index" => 1,
                "document_title" => "Research Paper",
                "start_page_number" => 3,
                "end_page_number" => 3
              }
            ]
          }
        ]
      }

      result = ChatAnthropic.do_process_response(model, response)
      assert %Message{} = msg = result

      assert [part] = msg.content
      assert [%Citation{} = citation] = part.citations
      assert citation.metadata["provider_type"] == "page_location"
      assert citation.metadata["start_page_number"] == 3
      assert citation.metadata["end_page_number"] == 3
    end

    test "handles receiving a non-streaming response with content_block_location citations", %{
      model: model
    } do
      response = %{
        "id" => "msg_125",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 100, "output_tokens" => 50},
        "content" => [
          %{
            "type" => "text",
            "text" => "the introduction states",
            "citations" => [
              %{
                "type" => "content_block_location",
                "cited_text" => "This paper examines...",
                "document_index" => 0,
                "document_title" => "Paper",
                "start_block_index" => 0,
                "end_block_index" => 2
              }
            ]
          }
        ]
      }

      result = ChatAnthropic.do_process_response(model, response)
      assert %Message{} = msg = result

      assert [part] = msg.content
      assert [%Citation{} = citation] = part.citations
      assert citation.metadata["provider_type"] == "content_block_location"
      assert citation.metadata["start_block_index"] == 0
      assert citation.metadata["end_block_index"] == 2
    end

    test "handles receiving a non-streaming response with web_search_result_location citations",
         %{
           model: model
         } do
      response = %{
        "id" => "msg_web_1",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{
          "input_tokens" => 120,
          "output_tokens" => 60,
          "server_tool_use" => %{"web_search_requests" => 1}
        },
        "content" => [
          %{
            "type" => "server_tool_use",
            "id" => "srvtoolu_01",
            "name" => "web_search",
            "input" => %{"query" => "eiffel tower height"}
          },
          %{
            "type" => "web_search_tool_result",
            "tool_use_id" => "srvtoolu_01",
            "content" => [
              %{
                "type" => "web_search_result",
                "url" => "https://example.com/eiffel-tower",
                "title" => "Eiffel Tower",
                "encrypted_content" => "enc_abc"
              }
            ]
          },
          %{
            "type" => "text",
            "text" => "The Eiffel Tower is 330 metres tall.",
            "citations" => [
              %{
                "type" => "web_search_result_location",
                "url" => "https://example.com/eiffel-tower",
                "title" => "Eiffel Tower",
                "encrypted_index" => "Eo8BCioI...",
                "cited_text" => "The tower is 330 metres (1,083 ft) tall."
              },
              %{
                "type" => "web_search_result_location",
                "url" => "https://example.com/untitled",
                "title" => nil,
                "encrypted_index" => "Eo8BCioJ...",
                "cited_text" => "It was completed in 1889."
              }
            ]
          }
        ]
      }

      assert %Message{} = msg = ChatAnthropic.do_process_response(model, response)
      assert [server_use, search_result, text_part] = msg.content
      assert server_use.type == :provider_item
      assert search_result.type == :provider_item
      assert text_part.type == :text

      assert [%Citation{} = citation1, %Citation{} = citation2] = text_part.citations
      assert citation1.cited_text == "The tower is 330 metres (1,083 ft) tall."
      assert citation1.source.type == :web
      assert citation1.source.url == "https://example.com/eiffel-tower"
      assert citation1.source.title == "Eiffel Tower"
      assert citation1.metadata["provider_type"] == "web_search_result_location"
      assert citation1.metadata["encrypted_index"] == "Eo8BCioI..."

      assert citation2.source.type == :web
      assert citation2.source.url == "https://example.com/untitled"
      assert is_nil(citation2.source.title)
      assert citation2.metadata["encrypted_index"] == "Eo8BCioJ..."

      assert Citation.source_urls(Message.all_citations(msg)) == [
               "https://example.com/eiffel-tower",
               "https://example.com/untitled"
             ]
    end

    test "preserves unknown Anthropic citation types without crashing", %{model: model} do
      raw_citation = %{
        "type" => "future_location_type",
        "cited_text" => "Future snippet",
        "custom_field" => "abc"
      }

      response = %{
        "id" => "msg_unknown_1",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 50, "output_tokens" => 20},
        "content" => [
          %{
            "type" => "text",
            "text" => "Future citation text",
            "citations" => [raw_citation]
          }
        ]
      }

      {result, log} =
        ExUnit.CaptureLog.with_log(fn ->
          ChatAnthropic.do_process_response(model, response)
        end)

      assert log =~ ~s(Unknown Anthropic citation type: "future_location_type")
      assert %Message{content: [part]} = result
      assert [%Citation{} = citation] = part.citations
      assert citation.cited_text == "Future snippet"
      assert is_nil(citation.source)

      assert citation.metadata == %{
               "provider_type" => "future_location_type",
               "raw" => raw_citation
             }
    end

    test "preserves a citation without a type as raw metadata", %{model: model} do
      raw_citation = %{"cited_text" => "Untyped snippet", "custom_field" => "abc"}

      response = %{
        "id" => "msg_untyped_1",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 50, "output_tokens" => 20},
        "content" => [
          %{"type" => "text", "text" => "Untyped citation text", "citations" => [raw_citation]}
        ]
      }

      {result, log} =
        ExUnit.CaptureLog.with_log(fn ->
          ChatAnthropic.do_process_response(model, response)
        end)

      assert log =~ "Unknown Anthropic citation type: nil"
      assert %Message{content: [part]} = result
      assert [%Citation{} = citation] = part.citations
      assert citation.cited_text == "Untyped snippet"
      assert is_nil(citation.source)
      assert citation.metadata == %{"provider_type" => nil, "raw" => raw_citation}
    end

    test "handles receiving search_result_location citations", %{model: model} do
      response = %{
        "id" => "msg_search_result_1",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 120, "output_tokens" => 60},
        "content" => [
          %{
            "type" => "text",
            "text" => "All API requests must include an API key.",
            "citations" => [
              %{
                "type" => "search_result_location",
                "cited_text" => "All API requests must include an API key.",
                "source" => "https://docs.example.com/api-reference",
                "title" => "API Reference - Authentication",
                "search_result_index" => 0,
                "start_block_index" => 0,
                "end_block_index" => 1
              },
              %{
                "type" => "search_result_location",
                "cited_text" => "Keys rotate every 90 days.",
                "source" => "kb-article-42",
                "title" => nil,
                "search_result_index" => 1,
                "start_block_index" => 2,
                "end_block_index" => 3
              }
            ]
          }
        ]
      }

      {result, log} =
        ExUnit.CaptureLog.with_log(fn ->
          ChatAnthropic.do_process_response(model, response)
        end)

      refute log =~ "Unknown Anthropic citation type"
      assert %Message{content: [part]} = msg = result
      assert [%Citation{} = url_citation, %Citation{} = id_citation] = part.citations

      assert url_citation.cited_text == "All API requests must include an API key."
      assert url_citation.source.type == :document
      assert url_citation.source.document_id == "https://docs.example.com/api-reference"
      assert url_citation.source.url == "https://docs.example.com/api-reference"
      assert url_citation.source.title == "API Reference - Authentication"

      assert url_citation.metadata == %{
               "provider_type" => "search_result_location",
               "search_result_index" => 0,
               "start_block_index" => 0,
               "end_block_index" => 1
             }

      # A source that is not a URL is kept as the document id only.
      assert id_citation.source.type == :document
      assert id_citation.source.document_id == "kb-article-42"
      assert is_nil(id_citation.source.url)
      assert is_nil(id_citation.source.title)
      assert id_citation.metadata["search_result_index"] == 1

      assert Citation.source_urls(Message.all_citations(msg)) == [
               "https://docs.example.com/api-reference"
             ]
    end

    test "handles receiving a streaming citations_delta with search_result_location", %{
      model: model
    } do
      delta_event = %{
        "type" => "content_block_delta",
        "index" => 0,
        "delta" => %{
          "type" => "citations_delta",
          "citation" => %{
            "type" => "search_result_location",
            "cited_text" => "Rate limits: 1000 requests per hour.",
            "source" => "https://docs.example.com/limits",
            "title" => "Rate Limits",
            "search_result_index" => 0,
            "start_block_index" => 1,
            "end_block_index" => 2
          }
        }
      }

      assert %MessageDelta{} = delta = ChatAnthropic.do_process_response(model, delta_event)
      assert [%Citation{} = citation] = delta.content.citations
      assert citation.source.type == :document
      assert citation.source.document_id == "https://docs.example.com/limits"
      assert citation.metadata["provider_type"] == "search_result_location"
      assert citation.metadata["start_block_index"] == 1
    end

    test "handles receiving a streaming citations_delta with web_search_result_location", %{
      model: model
    } do
      delta_event = %{
        "type" => "content_block_delta",
        "index" => 0,
        "delta" => %{
          "type" => "citations_delta",
          "citation" => %{
            "type" => "web_search_result_location",
            "url" => "https://example.com/a",
            "title" => "Example A",
            "encrypted_index" => "enc_stream_1",
            "cited_text" => "The sky is blue."
          }
        }
      }

      assert %MessageDelta{} = delta = ChatAnthropic.do_process_response(model, delta_event)
      assert [%Citation{} = citation] = delta.content.citations
      assert citation.source.type == :web
      assert citation.source.url == "https://example.com/a"
      assert citation.source.title == "Example A"
      assert citation.metadata["provider_type"] == "web_search_result_location"
      assert citation.metadata["encrypted_index"] == "enc_stream_1"
    end

    test "handles receiving multiple text blocks with mixed citations", %{model: model} do
      response = %{
        "id" => "msg_126",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 100, "output_tokens" => 50},
        "content" => [
          %{"type" => "text", "text" => "According to the document, "},
          %{
            "type" => "text",
            "text" => "the sky is blue",
            "citations" => [
              %{
                "type" => "char_location",
                "cited_text" => "The sky is blue.",
                "document_index" => 0,
                "document_title" => "Science Facts",
                "start_char_index" => 0,
                "end_char_index" => 16
              }
            ]
          },
          %{"type" => "text", "text" => " and "},
          %{
            "type" => "text",
            "text" => "water is wet",
            "citations" => [
              %{
                "type" => "char_location",
                "cited_text" => "Water is wet.",
                "document_index" => 0,
                "document_title" => "Science Facts",
                "start_char_index" => 50,
                "end_char_index" => 63
              }
            ]
          }
        ]
      }

      result = ChatAnthropic.do_process_response(model, response)
      assert %Message{} = msg = result

      assert length(msg.content) == 4
      all_citations = Message.all_citations(msg)
      assert length(all_citations) == 2
      assert Enum.all?(all_citations, &(&1.source.type == :document))
    end

    test "handles receiving a citations_delta streaming event", %{model: model} do
      response = %{
        "type" => "content_block_delta",
        "index" => 0,
        "delta" => %{
          "type" => "citations_delta",
          "citation" => %{
            "type" => "char_location",
            "cited_text" => "42 is the answer.",
            "document_index" => 0,
            "document_title" => "Hitchhiker's Guide",
            "start_char_index" => 0,
            "end_char_index" => 17
          }
        }
      }

      assert %MessageDelta{} = struct = ChatAnthropic.do_process_response(model, response)
      assert struct.role == :assistant
      assert struct.index == 0
      assert struct.status == :incomplete

      assert %ContentPart{} = part = struct.content
      assert part.type == :text
      assert part.content == nil
      assert [%Citation{} = citation] = part.citations
      assert citation.cited_text == "42 is the answer."
      assert citation.source.type == :document
      assert citation.source.title == "Hitchhiker's Guide"
      assert citation.metadata["provider_type"] == "char_location"
    end

    test "accumulates citations across streaming deltas", %{model: model} do
      processed =
        [
          %{
            "message" => %{
              "content" => [],
              "id" => "msg_127",
              "model" => @test_model,
              "role" => "assistant",
              "stop_reason" => nil,
              "stop_sequence" => nil,
              "type" => "message",
              "usage" => %{
                "input_tokens" => 100,
                "output_tokens" => 0
              }
            },
            "type" => "message_start"
          },
          %{
            "content_block" => %{"type" => "text", "text" => ""},
            "index" => 0,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => "The answer is "},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "type" => "citations_delta",
              "citation" => %{
                "type" => "char_location",
                "cited_text" => "42 is the answer.",
                "document_index" => 0,
                "document_title" => "Hitchhiker's Guide",
                "start_char_index" => 0,
                "end_char_index" => 17
              }
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => "42."},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{"index" => 0, "type" => "content_block_stop"},
          %{
            "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
            "type" => "message_delta",
            "usage" => %{"output_tokens" => 25}
          },
          %{"type" => "message_stop"}
        ]
        |> Enum.filter(&ChatAnthropic.relevant_event?/1)
        |> Enum.map(&ChatAnthropic.do_process_response(model, &1))

      # merge the deltas and convert to a message
      {:ok, %Message{} = merged} =
        MessageDelta.merge_deltas(processed) |> MessageDelta.to_message()

      assert merged.status == :complete
      assert merged.role == :assistant

      assert [%ContentPart{} = part] = merged.content
      assert part.type == :text
      assert part.content == "The answer is 42."
      assert [%Citation{} = citation] = part.citations
      assert citation.cited_text == "42 is the answer."
      assert citation.source.document_id == "0"
    end

    test "handles interleaved text and multiple citation deltas", %{model: model} do
      processed =
        [
          %{
            "message" => %{
              "content" => [],
              "id" => "msg_128",
              "model" => @test_model,
              "role" => "assistant",
              "stop_reason" => nil,
              "stop_sequence" => nil,
              "type" => "message",
              "usage" => %{
                "input_tokens" => 100,
                "output_tokens" => 0
              }
            },
            "type" => "message_start"
          },
          %{
            "content_block" => %{"type" => "text", "text" => ""},
            "index" => 0,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => "Fact one: "},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "type" => "citations_delta",
              "citation" => %{
                "type" => "char_location",
                "cited_text" => "First fact.",
                "document_index" => 0,
                "document_title" => "Doc A",
                "start_char_index" => 0,
                "end_char_index" => 11
              }
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => "sky is blue. "},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => "Fact two: "},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "type" => "citations_delta",
              "citation" => %{
                "type" => "char_location",
                "cited_text" => "Second fact.",
                "document_index" => 1,
                "document_title" => "Doc B",
                "start_char_index" => 0,
                "end_char_index" => 12
              }
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => "water is wet."},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{"index" => 0, "type" => "content_block_stop"},
          %{
            "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
            "type" => "message_delta",
            "usage" => %{"output_tokens" => 40}
          },
          %{"type" => "message_stop"}
        ]
        |> Enum.filter(&ChatAnthropic.relevant_event?/1)
        |> Enum.map(&ChatAnthropic.do_process_response(model, &1))

      {:ok, %Message{} = merged} =
        MessageDelta.merge_deltas(processed) |> MessageDelta.to_message()

      assert [%ContentPart{} = part] = merged.content
      assert part.content == "Fact one: sky is blue. Fact two: water is wet."
      assert [citation1, citation2] = part.citations
      assert citation1.cited_text == "First fact."
      assert citation1.source.title == "Doc A"
      assert citation2.cited_text == "Second fact."
      assert citation2.source.title == "Doc B"
    end

    test "handles multi-block streaming with citations on only some blocks", %{model: model} do
      processed =
        [
          %{
            "message" => %{
              "content" => [],
              "id" => "msg_129",
              "model" => @test_model,
              "role" => "assistant",
              "stop_reason" => nil,
              "stop_sequence" => nil,
              "type" => "message",
              "usage" => %{
                "input_tokens" => 100,
                "output_tokens" => 0
              }
            },
            "type" => "message_start"
          },
          # Block 0: text without citations
          %{
            "content_block" => %{"type" => "text", "text" => ""},
            "index" => 0,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => "Intro text."},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{"index" => 0, "type" => "content_block_stop"},
          # Block 1: text with citation
          %{
            "content_block" => %{"type" => "text", "text" => ""},
            "index" => 1,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => "cited text"},
            "index" => 1,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "type" => "citations_delta",
              "citation" => %{
                "type" => "char_location",
                "cited_text" => "From the source.",
                "document_index" => 0,
                "document_title" => "Source Doc",
                "start_char_index" => 0,
                "end_char_index" => 16
              }
            },
            "index" => 1,
            "type" => "content_block_delta"
          },
          %{"index" => 1, "type" => "content_block_stop"},
          %{
            "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
            "type" => "message_delta",
            "usage" => %{"output_tokens" => 30}
          },
          %{"type" => "message_stop"}
        ]
        |> Enum.filter(&ChatAnthropic.relevant_event?/1)
        |> Enum.map(&ChatAnthropic.do_process_response(model, &1))

      {:ok, %Message{} = merged} =
        MessageDelta.merge_deltas(processed) |> MessageDelta.to_message()

      assert [block0, block1] = merged.content
      assert block0.content == "Intro text."
      assert block0.citations == []
      assert block1.content == "cited text"
      assert [%Citation{}] = block1.citations
    end
  end

  describe "call/2" do
    @tag live_call: true, live_anthropic: true
    test "handles when invalid API key given" do
      {:ok, chat} = ChatAnthropic.new(%{stream: true, api_key: "invalid"})

      {:error, %LangChainError{} = exception} =
        ChatAnthropic.call(chat, [
          Message.new_user!("Return the response 'Colorful Threads'.")
        ])

      assert exception.message == "Authentication failure with request"
    end

    @tag live_call: true, live_anthropic_bedrock: true
    test "Bedrock: handles when invalid credentials given" do
      {:ok, chat} =
        ChatAnthropic.new(%{
          stream: true,
          bedrock: %{
            credentials: fn -> [access_key_id: "invalid", secret_access_key: "invalid"] end,
            region: "us-east-1"
          }
        })

      {:error, %LangChainError{} = exception} =
        ChatAnthropic.call(chat, [
          Message.new_user!("Return the response 'Colorful Threads'.")
        ])

      assert exception.message ==
               "Received error from API: The security token included in the request is invalid."
    end

    @tag live_call: true, live_anthropic_vertex: true
    test "Vertex AI: handles when an invalid access token is given" do
      vertex = %{
        project_id: Application.fetch_env!(:langchain, :vertex_project_id),
        access_token: fn -> "invalid" end
      }

      messages = [Message.new_user!("Return the response 'Colorful Threads'.")]

      streamed = ChatAnthropic.new!(%{stream: true, model: @vertex_test_model, vertex: vertex})

      assert {:error, %LangChainError{message: "Authentication failure with request"}} =
               ChatAnthropic.call(streamed, messages)

      not_streamed =
        ChatAnthropic.new!(%{stream: false, model: @vertex_test_model, vertex: vertex})

      assert {:error, %LangChainError{type: "authentication_error"}} =
               ChatAnthropic.call(not_streamed, messages)
    end

    @tag live_call: true, live_anthropic: true
    test "handles strict tool_call with text content response when NOT streaming" do
      chat =
        ChatAnthropic.new!(%{
          stream: false,
          model: @sonnet,
          verbose_api: false
        })

      {:ok, message} =
        ChatAnthropic.call(
          chat,
          [
            Message.new_user!(
              "Use the do_thing tool passing 'test value' and tell me you are using it at the same time."
            )
          ],
          [
            Function.new!(%{
              name: "do_thing",
              parameters_schema: %{
                "type" => "object",
                "properties" => %{"value" => %{"type" => "string"}},
                "required" => ["value"],
                "additionalProperties" => false
              },
              function: fn _args, _context -> :ok end,
              strict: true
            })
          ]
        )

      # should be saying something about the tool call
      assert ContentPart.parts_to_string(message.content) =~ "do_thing"
      assert message.status == :complete
      assert message.role == :assistant
      [%ToolCall{} = tool_call] = message.tool_calls
      assert tool_call.status == :complete
      assert tool_call.type == :function
      assert tool_call.name == "do_thing"
      assert tool_call.arguments == %{"value" => "test value"}
    end

    test "merges req_opts into the request (streaming)" do
      expect(Req, :post, fn req_struct, _opts ->
        assert req_struct.options.retry == false

        {:error, RuntimeError.exception("Something went wrong")}
      end)

      model = ChatAnthropic.new!(%{stream: true, model: @test_model, req_opts: [retry: false]})

      assert {:error, %LangChainError{message: error_message}} =
               ChatAnthropic.call(model, "prompt", [])

      assert error_message =~ "Unhanded error in streaming response"
    end

    test "merges req_opts into the request (non-streaming)" do
      expect(Req, :post, fn req_struct ->
        assert req_struct.options.retry == false

        {:error, RuntimeError.exception("Something went wrong")}
      end)

      model =
        ChatAnthropic.new!(%{stream: false, model: @test_model, req_opts: [retry: false]})

      assert {:error, %LangChainError{message: error_message}} =
               ChatAnthropic.call(model, "prompt", [])

      assert error_message =~ "Unhanded error in non-streamed response"
    end

    test "returns unhandled error in original attribute (streaming)" do
      expect(Req, :post, fn _req_struct, _opts ->
        {:error, RuntimeError.exception("Something went wrong")}
      end)

      model = ChatAnthropic.new!(%{stream: true, model: @test_model})

      assert {:error, %LangChainError{message: error_message} = error} =
               ChatAnthropic.call(model, "prompt", [])

      assert error_message =~ "Unhanded error in streaming response"

      assert %RuntimeError{message: "Something went wrong"} =
               error.original
    end

    test "returns unexpected response in original attribute (streaming)" do
      expect(Req, :post, fn _req_struct, _opts ->
        {:what, "RANDOM!"}
      end)

      model = ChatAnthropic.new!(%{stream: true, model: @test_model})

      assert {:error, %LangChainError{message: error_message} = error} =
               ChatAnthropic.call(model, "prompt", [])

      assert error_message =~ "Unexpected response"

      assert {:what, "RANDOM!"} = error.original
    end

    test "returns unhandled error in original attribute (non-streaming)" do
      expect(Req, :post, fn _req_struct ->
        {:error, RuntimeError.exception("Something went wrong")}
      end)

      model =
        ChatAnthropic.new!(%{stream: false, model: @test_model})

      assert {:error, %LangChainError{message: error_message} = error} =
               ChatAnthropic.call(model, "prompt", [])

      assert error_message =~ "Unhanded error in non-streamed response"

      assert %RuntimeError{message: "Something went wrong"} =
               error.original
    end

    test "returns unexpected response in original attribute (non-streaming)" do
      expect(Req, :post, fn _req_struct ->
        {:what, "RANDOM!"}
      end)

      model =
        ChatAnthropic.new!(%{stream: false, model: @test_model})

      assert {:error, %LangChainError{message: error_message} = error} =
               ChatAnthropic.call(model, "prompt", [])

      assert error_message =~ "Unexpected response"
      assert {:what, "RANDOM!"} = error.original
    end

    test "returns error tuple when receiving overloaded_error" do
      # Made NOT LIVE here
      expect(Req, :post, fn _req_struct, _opts ->
        # IO.puts "REQ OVERLOAD USED!!!!"
        {:ok,
         {:error,
          LangChainError.exception(type: "overloaded_error", message: "Overloaded (from test)")}}
      end)

      model = ChatAnthropic.new!(%{stream: true, model: @test_model})
      assert {:error, reason} = ChatAnthropic.call(model, "prompt", [])

      assert reason.type == "overloaded_error"
      assert reason.message == "Overloaded (from test)"
    end

    test "returns error when overloaded_error arrives as SSE event in streaming response" do
      # Simulates the real streaming scenario: HTTP 200 succeeds, but an
      # overloaded_error arrives as an SSE event. The streaming accumulator
      # puts the {:error, error} tuple into the response body list.
      error =
        LangChainError.exception(
          type: "overloaded_error",
          message: "Overloaded",
          original: %{
            "type" => "error",
            "error" => %{"type" => "overloaded_error", "message" => "Overloaded"}
          }
        )

      expect(Req, :post, fn _req_struct, _opts ->
        {:ok, %Req.Response{status: 200, body: [[{:error, error}]], headers: %{}}}
      end)

      model = ChatAnthropic.new!(%{stream: true, model: @test_model})
      assert {:error, reason} = ChatAnthropic.call(model, "prompt", [])

      assert reason.type == "overloaded_error"
      assert reason.message == "Overloaded"
    end

    for api <- @apis do
      Module.put_attribute(__MODULE__, :tag, {:"live_#{api}", true})
      @tag live_call: true, live_api: api
      test "#{BedrockHelpers.prefix_for(api)}basic streamed content example and fires ratelimit callback",
           %{live_api: api, api_config: api_config} do
        # NOTE: These callback handlers are not wrapped because they are not
        # being run through the LLMChain. They are being run directly from the
        # Chat model.
        handlers = %{
          on_llm_ratelimit_info: fn headers ->
            send(self(), {:fired_ratelimit_info, headers})
          end,
          on_llm_response_headers: fn response_headers ->
            send(self(), {:fired_response_headers, response_headers})
          end
        }

        {:ok, %ChatAnthropic{} = chat} =
          ChatAnthropic.new(%{stream: true} |> Map.merge(api_config))

        chat = %ChatAnthropic{chat | callbacks: [handlers]}

        {:ok, result} =
          ChatAnthropic.call(chat, [
            Message.new_user!("Return the response 'Keep up the good work!'.")
          ])

        # NOTE: The results differ pretty significantly between the Bedrock and
        # Anthropic APIs. To avoid test failures, we combine the results into a
        # merged delta for final comparison.
        merged = result |> List.flatten() |> MessageDelta.merge_deltas()

        assert merged.merged_content == [ContentPart.text!("Keep up the good work!")]
        assert %TokenUsage{input: input, output: 10} = merged.metadata.usage
        # NOTE: Each API computes tokens differently. Anthropic is 25 while Bedrock is 50.
        assert input >= 25
        assert merged.status == :complete
        assert merged.role == :assistant

        assert_received {:fired_ratelimit_info, info}

        if api == :anthropic do
          assert %{
                   "anthropic-ratelimit-requests-limit" => _,
                   "anthropic-ratelimit-requests-remaining" => _,
                   "anthropic-ratelimit-requests-reset" => _,
                   "anthropic-ratelimit-tokens-limit" => _,
                   "anthropic-ratelimit-tokens-remaining" => _,
                   "anthropic-ratelimit-tokens-reset" => _,
                   #  Not always included
                   #  "retry-after" => _,
                   "request-id" => _
                 } = info
        end

        assert_received {:fired_response_headers, response_headers}

        # Google's front end for Vertex AI does not send a connection header.
        if api != :anthropic_vertex do
          assert %{"connection" => ["keep-alive"]} = response_headers
        end

        if api == :anthropic_bedrock do
          assert response_headers["content-type"] == ["application/vnd.amazon.eventstream"]
        else
          assert response_headers["content-type"] == ["text/event-stream; charset=utf-8"]
        end
      end
    end
  end

  describe "decode_stream/2 with Bedrock" do
    setup do
      {:ok, model} =
        ChatAnthropic.new(
          %{}
          |> Map.merge(api_config_for(:anthropic_bedrock))
        )

      %{model: model}
    end

    test "filters irrelevant events", %{model: model} do
      relevant_events = [
        %{"type" => "message_start"},
        %{"type" => "content_block_start"},
        %{"type" => "content_block_delta"},
        %{"type" => "message_delta"}
      ]

      BedrockStreamDecoder
      |> stub(:decode_stream, fn _, _ ->
        {[
           %{"type" => "message_stop"}
         ] ++ relevant_events, ""}
      end)

      {chunks, remaining} = ChatAnthropic.decode_stream(model, {"", ""})

      assert chunks == relevant_events
      assert remaining == ""
    end

    test "it passes through exception_message", %{model: model} do
      BedrockStreamDecoder
      |> stub(:decode_stream, fn _, _ -> {[%{bedrock_exception: "internalServerError"}], ""} end)

      {chunks, remaining} = ChatAnthropic.decode_stream(model, {"", ""})
      assert chunks == [%{bedrock_exception: "internalServerError"}]
      assert remaining == ""
    end
  end

  describe "decode_stream/2" do
    test "when data is broken" do
      data1 =
        ~s|event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"hr"}       }\n\n
event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"asing"}      }\n\n
event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" back"}           }\n\n
event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" what"}             }\n\nevent: content_block_delta\ndata: {"type":"content_block_delta","index":0|

      {processed1, incomplete} = ChatAnthropic.decode_stream(%ChatAnthropic{}, {data1, ""})

      assert incomplete ==
               ~s|event: content_block_delta\ndata: {"type":"content_block_delta","index":0|

      assert processed1 == [
               %{
                 "delta" => %{"text" => "hr", "type" => "text_delta"},
                 "index" => 0,
                 "type" => "content_block_delta"
               },
               %{
                 "delta" => %{"text" => "asing", "type" => "text_delta"},
                 "index" => 0,
                 "type" => "content_block_delta"
               },
               %{
                 "delta" => %{"text" => " back", "type" => "text_delta"},
                 "index" => 0,
                 "type" => "content_block_delta"
               },
               %{
                 "delta" => %{"text" => " what", "type" => "text_delta"},
                 "index" => 0,
                 "type" => "content_block_delta"
               }
             ]

      data2 =
        ~s|,"delta":{"type":"text_delta","text":" your"}    }\n\n
event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" friend"}               }\n\n
event: content_block_delta\ndata: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" said"}   }\n\n|

      {processed2, incomplete} =
        ChatAnthropic.decode_stream(%ChatAnthropic{}, {data2, incomplete})

      assert incomplete == ""

      assert processed2 == [
               %{
                 "delta" => %{"text" => " your", "type" => "text_delta"},
                 "index" => 0,
                 "type" => "content_block_delta"
               },
               %{
                 "delta" => %{"text" => " friend", "type" => "text_delta"},
                 "index" => 0,
                 "type" => "content_block_delta"
               },
               %{
                 "delta" => %{"text" => " said", "type" => "text_delta"},
                 "index" => 0,
                 "type" => "content_block_delta"
               }
             ]
    end

    test "can parse streaming events" do
      chunk = """
      event: message_start
      data: {"type":"message_start","message":{"id":"msg_01CsrHBjq3eHRQjYG5ayuo5o","type":"message","role":"assistant","content":[],"model":"claude-3-sonnet-20240229","stop_reason":null,"stop_sequence":null,"usage":{"input_tokens":14,"output_tokens":1}}}

      event: content_block_start
      data: {"type":"content_block_start","index":0,"content_block":{"type":"text","text":""}}

      event: ping
      data: {"type": "ping"}

      event: content_block_delta
      data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"Hello"}}

      """

      {parsed, buffer} = ChatAnthropic.decode_stream(%ChatAnthropic{}, {chunk, ""})

      assert [
               %{
                 "message" => %{
                   "content" => [],
                   "id" => "msg_01CsrHBjq3eHRQjYG5ayuo5o",
                   "model" => "claude-3-sonnet-20240229",
                   "role" => "assistant",
                   "stop_reason" => nil,
                   "stop_sequence" => nil,
                   "type" => "message",
                   "usage" => %{"input_tokens" => 14, "output_tokens" => 1}
                 },
                 "type" => "message_start"
               },
               %{
                 "type" => "content_block_start",
                 "content_block" => %{"text" => "", "type" => "text"},
                 "index" => 0
               },
               %{
                 "type" => "content_block_delta",
                 "delta" => %{"text" => "Hello", "type" => "text_delta"},
                 "index" => 0
               }
             ] = parsed

      assert buffer == ""

      chunk = """
      event: content_block_delta
      data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":"!"}}

      """

      {parsed, buffer} = ChatAnthropic.decode_stream(%ChatAnthropic{}, {chunk, ""})

      assert [
               %{
                 "type" => "content_block_delta",
                 "delta" => %{"text" => "!", "type" => "text_delta"},
                 "index" => 0
               }
             ] = parsed

      assert buffer == ""

      chunk = """
      event: content_block_stop
      data: {"type":"content_block_stop","index":0}

      event: message_delta
      data: {"type":"message_delta","delta":{"stop_reason":"end_turn","stop_sequence":null},"usage":{"output_tokens": 3}}

      event: message_stop
      data: {"type":"message_stop"}

      """

      {parsed, buffer} = ChatAnthropic.decode_stream(%ChatAnthropic{}, {chunk, ""})

      assert [
               %{
                 "type" => "message_delta",
                 "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
                 "usage" => %{"output_tokens" => 3}
               }
             ] = parsed

      assert buffer == ""
    end

    test "non-ascii unicode character (en dash U+2013)" do
      chunk = """
      event: content_block_delta
      data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" –"}}

      event: content_block_delta
      data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" Anthrop"}}

      """

      {parsed, buffer} = ChatAnthropic.decode_stream(%ChatAnthropic{}, {chunk, ""})

      assert [
               %{
                 "type" => "content_block_delta",
                 "index" => 0,
                 "delta" => %{"type" => "text_delta", "text" => " –"}
               },
               %{
                 "type" => "content_block_delta",
                 "index" => 0,
                 "delta" => %{"type" => "text_delta", "text" => " Anthrop"}
               }
             ] = parsed

      assert buffer == ""
    end

    test "handles incomplete chunks" do
      chunk_1 =
        "event: content_blo"

      {parsed, buffer} = ChatAnthropic.decode_stream(%ChatAnthropic{}, {chunk_1, ""})

      assert [] = parsed
      assert buffer == chunk_1

      chunk_2 =
        "ck_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"de"

      {parsed, buffer} = ChatAnthropic.decode_stream(%ChatAnthropic{}, {chunk_2, buffer})

      assert [] = parsed
      assert buffer == chunk_1 <> chunk_2

      chunk_3 = ~s|lta":{"type":"text_delta","text":"!"}}

event: content_block_delta
data: {"type":"content_block_delta","index":0,"delta":{"type":"text_delta","text":" Anthrop"}}

|

      {parsed, buffer} = ChatAnthropic.decode_stream(%ChatAnthropic{}, {chunk_3, buffer})

      assert [
               %{
                 "type" => "content_block_delta",
                 "delta" => %{"text" => "!", "type" => "text_delta"},
                 "index" => 0
               },
               %{
                 "type" => "content_block_delta",
                 "delta" => %{"text" => " Anthrop", "type" => "text_delta"},
                 "index" => 0
               }
             ] = parsed

      assert buffer == ""
    end

    test "handles error overloaded message" do
      chunk = """
      event: error\ndata: {\"type\":\"error\",\"error\":{\"details\":null,\"type\":\"overloaded_error\",\"message\":\"Overloaded\"}}

      """

      {parsed, buffer} = ChatAnthropic.decode_stream(%ChatAnthropic{}, {chunk, ""})

      assert [
               %{
                 "type" => "error",
                 "error" => %{
                   "details" => nil,
                   "type" => "overloaded_error",
                   "message" => "Overloaded"
                 }
               }
             ] = parsed

      assert buffer == ""
    end
  end

  describe "parse_stream_events/2" do
    setup _ do
      model = ChatAnthropic.new!(%{stream: true, model: @sonnet})

      chunks = [
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_017vYxGobHipWyoZT5uDbGnJ\",\"type\":\"message\",\"role\":\"assistant\",\"model\":\"claude-3-7-sonnet-20250219\",\"content\":[],\"stop_reason\":null,\"stop_sequence\":null,\"usage\":{\"input_tokens\":55,\"cache_creation_input_tokens\":0,\"cache_read_input_tokens\":0,\"output_tokens\":4}} }\n\nevent: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}             }\n\n",
        "event: ping\ndata: {\"type\": \"ping\"}\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"Let's ad\"}               }\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"d these numbers.\\n400 + 50 = 450\\n450 \"}               }\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\"+ 3 = 453\\n\\nSo 400 + 50\"}           }\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\" + 3 = 453\"}        }\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"signature_delta\",\"signature\":\"ErUBCkYIARgCIkCspHHl1+BPuvAExtRMzy6e6DGYV4vI7D8dgqnzLm7RbQ5e4j+aAopCyq29fZqUNNdZbOLleuq/DYIyXjX4HIyIEgwE4N3Vb+9hzkFk/NwaDOy3fw0f0zqRZhAk4CIwp18hR9UsOWYC+pkvt1SnIOGCXBcLdwUxIoUeG3z6WfNwWJV7fulSvz7EVCN5ypzwKh2m/EY9LS1DK1EdUc770O8XdI/j4i0ibc8zRNIjvA==\"}             }\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0    }\n\nevent: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":1,\"content_block\":{\"type\":\"text\",\"text\":\"\"}           }\n\nevent: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\"The answer is 453.\\n\\n400 + 50 = 450\\n450 + 3 =\"}   }\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":1,\"delta\":{\"type\":\"text_delta\",\"text\":\" 453\"}       }\n\nevent: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":1  }\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\",\"stop_sequence\":null},\"usage\":{\"output_tokens\":80}   }\n\nevent: message_stop\ndata: {\"type\":\"message_stop\"             }\n\n"
      ]

      %{model: model, chunks: chunks}
    end

    test "decodes single chunk lines as received from a real server call", %{
      model: model,
      chunks: chunks
    } do
      first_chunk = List.first(chunks)
      {parsed, buffer} = ChatAnthropic.parse_stream_events(model, {first_chunk, ""})

      assert parsed == [
               %{
                 "type" => "message_start",
                 "message" => %{
                   "id" => "msg_017vYxGobHipWyoZT5uDbGnJ",
                   "type" => "message",
                   "role" => "assistant",
                   "model" => "claude-3-7-sonnet-20250219",
                   "content" => [],
                   "stop_reason" => nil,
                   "stop_sequence" => nil,
                   "usage" => %{
                     "input_tokens" => 55,
                     "cache_creation_input_tokens" => 0,
                     "cache_read_input_tokens" => 0,
                     "output_tokens" => 4
                   }
                 }
               },
               %{
                 "type" => "content_block_start",
                 "index" => 0,
                 "content_block" => %{"type" => "thinking", "thinking" => "", "signature" => ""}
               }
             ]

      assert buffer == ""

      # Line 2
      next_chunk = Enum.at(chunks, 1)

      {parsed, buffer} = ChatAnthropic.parse_stream_events(model, {next_chunk, ""})

      assert parsed == [
               %{"type" => "ping"},
               %{
                 "type" => "content_block_delta",
                 "index" => 0,
                 "delta" => %{"type" => "thinking_delta", "thinking" => "Let's ad"}
               }
             ]

      assert buffer == ""

      # Line 3
      next_chunk = Enum.at(chunks, 2)

      {parsed, buffer} = ChatAnthropic.parse_stream_events(model, {next_chunk, ""})

      assert parsed == [
               %{
                 "type" => "content_block_delta",
                 "delta" => %{
                   "thinking" => "d these numbers.\n400 + 50 = 450\n450 ",
                   "type" => "thinking_delta"
                 },
                 "index" => 0
               }
             ]

      assert buffer == ""

      # Line 6
      next_chunk = Enum.at(chunks, 5)

      {parsed, buffer} = ChatAnthropic.parse_stream_events(model, {next_chunk, ""})

      assert parsed == [
               %{
                 "delta" => %{
                   "type" => "signature_delta",
                   "signature" =>
                     "ErUBCkYIARgCIkCspHHl1+BPuvAExtRMzy6e6DGYV4vI7D8dgqnzLm7RbQ5e4j+aAopCyq29fZqUNNdZbOLleuq/DYIyXjX4HIyIEgwE4N3Vb+9hzkFk/NwaDOy3fw0f0zqRZhAk4CIwp18hR9UsOWYC+pkvt1SnIOGCXBcLdwUxIoUeG3z6WfNwWJV7fulSvz7EVCN5ypzwKh2m/EY9LS1DK1EdUc770O8XdI/j4i0ibc8zRNIjvA=="
                 },
                 "index" => 0,
                 "type" => "content_block_delta"
               },
               %{"index" => 0, "type" => "content_block_stop"},
               %{
                 "content_block" => %{"text" => "", "type" => "text"},
                 "index" => 1,
                 "type" => "content_block_start"
               },
               %{
                 "delta" => %{
                   "text" => "The answer is 453.\n\n400 + 50 = 450\n450 + 3 =",
                   "type" => "text_delta"
                 },
                 "index" => 1,
                 "type" => "content_block_delta"
               }
             ]

      assert buffer == ""
    end

    test "decodes a complete stream of events", %{model: model, chunks: chunks} do
      parsed =
        Enum.map(chunks, fn chunk ->
          {parsed, buffer} = ChatAnthropic.parse_stream_events(model, {chunk, ""})
          assert buffer == ""
          parsed
        end)
        |> List.flatten()

      # complete and unfiltered
      expected =
        [
          %{
            "message" => %{
              "content" => [],
              "id" => "msg_017vYxGobHipWyoZT5uDbGnJ",
              "model" => "claude-3-7-sonnet-20250219",
              "role" => "assistant",
              "stop_reason" => nil,
              "stop_sequence" => nil,
              "type" => "message",
              "usage" => %{
                "cache_creation_input_tokens" => 0,
                "cache_read_input_tokens" => 0,
                "input_tokens" => 55,
                "output_tokens" => 4
              }
            },
            "type" => "message_start"
          },
          %{
            "content_block" => %{"signature" => "", "thinking" => "", "type" => "thinking"},
            "index" => 0,
            "type" => "content_block_start"
          },
          %{"type" => "ping"},
          %{
            "delta" => %{"thinking" => "Let's ad", "type" => "thinking_delta"},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "thinking" => "d these numbers.\n400 + 50 = 450\n450 ",
              "type" => "thinking_delta"
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"thinking" => "+ 3 = 453\n\nSo 400 + 50", "type" => "thinking_delta"},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"thinking" => " + 3 = 453", "type" => "thinking_delta"},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "signature" =>
                "ErUBCkYIARgCIkCspHHl1+BPuvAExtRMzy6e6DGYV4vI7D8dgqnzLm7RbQ5e4j+aAopCyq29fZqUNNdZbOLleuq/DYIyXjX4HIyIEgwE4N3Vb+9hzkFk/NwaDOy3fw0f0zqRZhAk4CIwp18hR9UsOWYC+pkvt1SnIOGCXBcLdwUxIoUeG3z6WfNwWJV7fulSvz7EVCN5ypzwKh2m/EY9LS1DK1EdUc770O8XdI/j4i0ibc8zRNIjvA==",
              "type" => "signature_delta"
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{"index" => 0, "type" => "content_block_stop"},
          %{
            "content_block" => %{"text" => "", "type" => "text"},
            "index" => 1,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{
              "text" => "The answer is 453.\n\n400 + 50 = 450\n450 + 3 =",
              "type" => "text_delta"
            },
            "index" => 1,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"text" => " 453", "type" => "text_delta"},
            "index" => 1,
            "type" => "content_block_delta"
          },
          %{"index" => 1, "type" => "content_block_stop"},
          %{
            "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
            "type" => "message_delta",
            "usage" => %{"output_tokens" => 80}
          },
          %{"type" => "message_stop"}
        ]

      assert parsed == expected
    end
  end

  describe "live thinking test" do
    @tag live_call: true, live_anthropic: true
    test "decodes a live streamed thinking call" do
      llm =
        ChatAnthropic.new!(%{
          stream: true,
          model: @sonnet,
          thinking: %{type: "enabled", budget_tokens: 1024},
          verbose_api: false
        })

      {:ok, deltas} = ChatAnthropic.call(llm, "What is 400 + 50 + 3?")
      # IO.inspect(deltas, label: "RESULT DELTAS")

      {:ok, %Message{} = merged} =
        deltas |> List.flatten() |> MessageDelta.merge_deltas() |> MessageDelta.to_message()

      # IO.inspect(merged, label: "MERGED")

      answer = ContentPart.parts_to_string(merged.content)
      # IO.inspect(answer, label: "ANSWER")
      assert answer =~ "453"
    end

    # @tag live_call: true, live_anthropic: true
    # test "decodes a live NON-streamed thinking call with redacted thinking content" do
    #   llm =
    #     ChatAnthropic.new!(%{
    #       stream: true,
    #       model: @sonnet,
    #       thinking: %{type: "enabled", budget_tokens: 1024},
    #       verbose_api: true
    #     })

    #   {:ok, result} =
    #     ChatAnthropic.call(
    #       llm,
    #       "ANTHROPIC_MAGIC_STRING_TRIGGER_REDACTED_THINKING_46C9A13E193C177646C7398A98432ECCCE4C1253D5E2D82641AC0E52CC2876CB"
    #     )

    #   IO.inspect(result, label: "RESULT")

    #   assert false
    # end
  end

  describe "message_for_api/1" do
    test "turns a basic user message into the expected JSON format" do
      expected = %{"role" => "user", "content" => [%{"text" => "Hi.", "type" => "text"}]}
      result = ChatAnthropic.message_for_api(Message.new_user!("Hi."))
      assert result == expected
    end

    test "turns a multi-modal user message into the expected JSON format" do
      expected = %{
        "role" => "user",
        "content" => [
          %{"type" => "text", "text" => "Tell me about this image:"},
          %{
            "type" => "image",
            "source" => %{
              "data" => "base64-text-data",
              "type" => "base64",
              "media_type" => "image/jpeg"
            }
          }
        ]
      }

      result =
        ChatAnthropic.message_for_api(
          Message.new_user!([
            ContentPart.text!("Tell me about this image:"),
            ContentPart.image!("base64-text-data", media: :jpeg)
          ])
        )

      assert result == expected
    end

    test "turns an assistant message with basic content and tool calls into expected JSON format" do
      msg =
        Message.new_assistant!(%{
          content: "Hi! I think I'll call a tool.",
          tool_calls: [
            ToolCall.new!(%{call_id: "toolu_123", name: "greet", arguments: %{"name" => "John"}})
          ]
        })

      expected = %{
        "role" => "assistant",
        "content" => [
          %{
            "type" => "text",
            "text" => "Hi! I think I'll call a tool."
          },
          %{
            "type" => "tool_use",
            "id" => "toolu_123",
            "name" => "greet",
            "input" => %{"name" => "John"}
          }
        ]
      }

      assert expected == ChatAnthropic.message_for_api(msg)
    end

    test "strips thinking ContentParts without a signature from assistant messages with tool calls" do
      # When a conversation crosses models (e.g. Kimi K2 → Claude), the history
      # may include assistant messages whose :thinking ContentParts have no
      # Anthropic signature. content_part_for_api/1 returns nil for those, and
      # they must not appear in the serialized content array or Anthropic rejects
      # the request with "Input should be a valid dictionary or object to extract
      # fields from" (the exact error seen in production logs).
      msg = %Message{
        role: :assistant,
        status: :complete,
        content: [
          %ContentPart{
            type: :thinking,
            content: "Let me look that up.",
            options: []
          }
        ],
        tool_calls: [
          ToolCall.new!(%{
            call_id: "toolu_abc",
            name: "web_lookup",
            arguments: %{"query" => "elixir"}
          })
        ]
      }

      result = ChatAnthropic.message_for_api(msg)

      assert result["role"] == "assistant"
      # The nil produced by the signatureless thinking part must be gone;
      # only the tool_use block should remain.
      assert [%{"type" => "tool_use", "id" => "toolu_abc"}] = result["content"]
    end

    test "turns a tool message into expected JSON format" do
      tool_success_result =
        Message.new_tool_result!(%{
          tool_results: [
            ToolResult.new!(%{tool_call_id: "toolu_123", content: "tool answer"})
          ]
        })

      expected = %{
        "role" => "user",
        "content" => [
          %{
            "type" => "tool_result",
            "tool_use_id" => "toolu_123",
            "content" => [%{"text" => "tool answer", "type" => "text"}],
            "is_error" => false
          }
        ]
      }

      assert expected == ChatAnthropic.message_for_api(tool_success_result)

      tool_error_result =
        Message.new_tool_result!(%{
          tool_results: [
            ToolResult.new!(%{tool_call_id: "toolu_234", content: "stuff failed", is_error: true})
          ]
        })

      expected = %{
        "role" => "user",
        "content" => [
          %{
            "type" => "tool_result",
            "tool_use_id" => "toolu_234",
            "content" => [%{"text" => "stuff failed", "type" => "text"}],
            "is_error" => true
          }
        ]
      }

      assert expected == ChatAnthropic.message_for_api(tool_error_result)
    end

    test "tool result supports prompt caching in the result options" do
      # NOTE: This is legacy support isn't listed in the current API docs.
      tool_success_result =
        Message.new_tool_result!(%{
          tool_results: [
            ToolResult.new!(%{
              tool_call_id: "toolu_123",
              # content is a plain string
              content: "tool answer",
              options: [cache_control: true]
            })
          ]
        })

      expected = %{
        "role" => "user",
        "content" => [
          %{
            "type" => "tool_result",
            "tool_use_id" => "toolu_123",
            "content" => [%{"text" => "tool answer", "type" => "text"}],
            "is_error" => false,
            "cache_control" => %{"type" => "ephemeral"}
          }
        ]
      }

      assert expected == ChatAnthropic.message_for_api(tool_success_result)
    end

    test "tool result supports prompt caching in content parts" do
      tool_success_result =
        Message.new_tool_result!(%{
          tool_results: [
            ToolResult.new!(%{
              tool_call_id: "toolu_123",
              content: [ContentPart.text!("tool answer", cache_control: true)]
            })
          ]
        })

      expected = %{
        "role" => "user",
        "content" => [
          %{
            "type" => "tool_result",
            "tool_use_id" => "toolu_123",
            "content" => [
              %{
                "text" => "tool answer",
                "type" => "text",
                "cache_control" => %{"type" => "ephemeral"}
              }
            ],
            "is_error" => false
          }
        ]
      }

      assert expected == ChatAnthropic.message_for_api(tool_success_result)
    end
  end

  describe "content_part_for_api/1" do
    test "turns a text ContentPart into the expected JSON format" do
      expected = %{"type" => "text", "text" => "Tell me about this image:"}
      result = ChatAnthropic.content_part_for_api(ContentPart.text!("Tell me about this image:"))
      assert result == expected
    end

    test "turns an image ContentPart into the expected JSON format" do
      expected = %{
        "type" => "image",
        "source" => %{
          "data" => "image_base64_data",
          "type" => "base64",
          "media_type" => "image/png"
        }
      }

      result =
        ChatAnthropic.content_part_for_api(ContentPart.image!("image_base64_data", media: :png))

      assert result == expected
    end

    test "turns a file ContentPart into the expected JSON format" do
      expected = %{
        "type" => "document",
        "source" => %{
          "data" => "pdf_base64_data",
          "type" => "base64",
          "media_type" => "application/pdf"
        }
      }

      result =
        ChatAnthropic.content_part_for_api(ContentPart.file!("pdf_base64_data", media: :pdf))

      assert result == expected
    end

    test "turns image ContentPart's media_type into the expected value" do
      assert %{"source" => %{"media_type" => "image/png"}} =
               ChatAnthropic.content_part_for_api(
                 ContentPart.image!("image_base64_data", media: :png)
               )

      assert %{"source" => %{"media_type" => "image/jpeg"}} =
               ChatAnthropic.content_part_for_api(
                 ContentPart.image!("image_base64_data", media: :jpg)
               )

      assert %{"source" => %{"media_type" => "image/jpeg"}} =
               ChatAnthropic.content_part_for_api(
                 ContentPart.image!("image_base64_data", media: :jpeg)
               )

      assert %{"source" => %{"media_type" => "image/webp"}} =
               ChatAnthropic.content_part_for_api(
                 ContentPart.image!("image_base64_data", media: "image/webp")
               )
    end

    test "turns file ContentPart's media_type into the expected value" do
      assert %{"source" => %{"media_type" => "application/pdf"}} =
               ChatAnthropic.content_part_for_api(
                 ContentPart.file!("pdf_base64_data", media: :pdf)
               )
    end

    test "turns a file_url ContentPart into the expected JSON format" do
      expected = %{
        "type" => "document",
        "source" => %{
          "type" => "url",
          "url" => "https://example.com/myfile.pdf"
        }
      }

      result =
        ChatAnthropic.content_part_for_api(
          ContentPart.file_url!("https://example.com/myfile.pdf")
        )

      assert result == expected
    end

    test "turns a file ContentPart with file_id into the expected document format" do
      result =
        ChatAnthropic.content_part_for_api(
          ContentPart.file!("file_011CNha8iCJcU1wXNR6q4V8w", type: :file_id)
        )

      assert %{
               "type" => "document",
               "source" => %{
                 "type" => "file",
                 "file_id" => "file_011CNha8iCJcU1wXNR6q4V8w"
               }
             } = result

      refute Map.has_key?(result, "title")
      refute Map.has_key?(result, "citations")
      refute Map.has_key?(result, "cache_control")
    end

    test "file ContentPart with file_id includes title when provided" do
      result =
        ChatAnthropic.content_part_for_api(
          ContentPart.file!("file_011CNha8iCJcU1wXNR6q4V8w",
            type: :file_id,
            title: "My Report"
          )
        )

      assert %{
               "type" => "document",
               "source" => %{"type" => "file", "file_id" => "file_011CNha8iCJcU1wXNR6q4V8w"},
               "title" => "My Report"
             } = result
    end

    test "file ContentPart with file_id includes citations when enabled" do
      result =
        ChatAnthropic.content_part_for_api(
          ContentPart.file!("file_011CNha8iCJcU1wXNR6q4V8w",
            type: :file_id,
            citations: true
          )
        )

      assert %{
               "type" => "document",
               "source" => %{"type" => "file", "file_id" => "file_011CNha8iCJcU1wXNR6q4V8w"},
               "citations" => %{"enabled" => true}
             } = result
    end

    test "file ContentPart with file_id includes cache_control when enabled" do
      result =
        ChatAnthropic.content_part_for_api(
          ContentPart.file!("file_011CNha8iCJcU1wXNR6q4V8w",
            type: :file_id,
            cache_control: true
          )
        )

      assert %{
               "type" => "document",
               "source" => %{"type" => "file", "file_id" => "file_011CNha8iCJcU1wXNR6q4V8w"},
               "cache_control" => %{"type" => "ephemeral"}
             } = result
    end

    test "turns an image ContentPart with file_id into the expected image format" do
      result =
        ChatAnthropic.content_part_for_api(
          ContentPart.image!("file_011CPMxVD3fHLUhvTqtsQA5w", type: :file_id)
        )

      assert %{
               "type" => "image",
               "source" => %{
                 "type" => "file",
                 "file_id" => "file_011CPMxVD3fHLUhvTqtsQA5w"
               }
             } = result
    end

    test "cache_control: true uses default settings" do
      part = ContentPart.text!("content", cache_control: true)

      result = ChatAnthropic.content_part_for_api(part)

      assert result == %{
               "type" => "text",
               "text" => "content",
               "cache_control" => %{"type" => "ephemeral"}
             }
    end

    test "cache_control supports explicit settings" do
      part = ContentPart.text!("content", cache_control: %{"type" => "ephemeral", "ttl" => "1h"})

      result = ChatAnthropic.content_part_for_api(part)

      assert result == %{
               "type" => "text",
               "text" => "content",
               "cache_control" => %{"type" => "ephemeral", "ttl" => "1h"}
             }
    end

    test "errors on ContentPart type image_url" do
      assert_raise LangChain.LangChainError, "Anthropic does not support image_url", fn ->
        ChatAnthropic.content_part_for_api(ContentPart.image_url!("url-to-image"))
      end
    end

    test "includes citations in API output for text part with citations" do
      citation =
        Citation.new!(%{
          cited_text: "The sky is blue.",
          source: %{type: :document, title: "Science Facts", document_id: "0"},
          metadata: %{
            "provider_type" => "char_location",
            "start_char_index" => 0,
            "end_char_index" => 16
          }
        })

      part = ContentPart.text!("the sky is blue")
      part = %{part | citations: [citation]}

      result = ChatAnthropic.content_part_for_api(part)

      assert result == %{
               "type" => "text",
               "text" => "the sky is blue",
               "citations" => [
                 %{
                   "type" => "char_location",
                   "cited_text" => "The sky is blue.",
                   "document_index" => 0,
                   "document_title" => "Science Facts",
                   "start_char_index" => 0,
                   "end_char_index" => 16
                 }
               ]
             }
    end

    test "round-trips all three citation types through content_part_for_api" do
      char_citation =
        Citation.new!(%{
          cited_text: "Text A",
          source: %{type: :document, title: "Doc", document_id: "0"},
          metadata: %{
            "provider_type" => "char_location",
            "start_char_index" => 10,
            "end_char_index" => 20
          }
        })

      page_citation =
        Citation.new!(%{
          cited_text: "Text B",
          source: %{type: :document, title: "Paper", document_id: "1"},
          metadata: %{
            "provider_type" => "page_location",
            "start_page_number" => 3,
            "end_page_number" => 5
          }
        })

      block_citation =
        Citation.new!(%{
          cited_text: "Text C",
          source: %{type: :document, title: "Report", document_id: "2"},
          metadata: %{
            "provider_type" => "content_block_location",
            "start_block_index" => 0,
            "end_block_index" => 2
          }
        })

      part = ContentPart.text!("some text")
      part = %{part | citations: [char_citation, page_citation, block_citation]}

      result = ChatAnthropic.content_part_for_api(part)
      assert [c1, c2, c3] = result["citations"]

      assert c1["type"] == "char_location"
      assert c1["start_char_index"] == 10
      assert c1["end_char_index"] == 20

      assert c2["type"] == "page_location"
      assert c2["start_page_number"] == 3
      assert c2["end_page_number"] == 5

      assert c3["type"] == "content_block_location"
      assert c3["start_block_index"] == 0
      assert c3["end_block_index"] == 2
    end

    test "omits citations from API output when content part has no citations" do
      part = ContentPart.text!("no citations here")
      result = ChatAnthropic.content_part_for_api(part)

      refute Map.has_key?(result, "citations")
      assert result == %{"type" => "text", "text" => "no citations here"}
    end

    test "round-trips message with citations through message_for_api" do
      citation =
        Citation.new!(%{
          cited_text: "The sky is blue.",
          source: %{type: :document, title: "Science Facts", document_id: "0"},
          metadata: %{
            "provider_type" => "char_location",
            "start_char_index" => 0,
            "end_char_index" => 16
          }
        })

      part_with = %{ContentPart.text!("the sky is blue") | citations: [citation]}
      part_without = ContentPart.text!("According to the document, ")

      msg =
        Message.new_assistant!(%{
          content: [part_without, part_with]
        })

      api_data = ChatAnthropic.message_for_api(msg)

      assert api_data["role"] == "assistant"
      assert [api_part1, api_part2] = api_data["content"]

      refute Map.has_key?(api_part1, "citations")
      assert api_part1 == %{"type" => "text", "text" => "According to the document, "}

      assert [api_citation] = api_part2["citations"]
      assert api_citation["type"] == "char_location"
      assert api_citation["cited_text"] == "The sky is blue."
      assert api_citation["document_index"] == 0
    end

    test "round-trips web_search_result_location citations through content_part_for_api" do
      citation =
        Citation.new!(%{
          cited_text: "The tower is 330 metres (1,083 ft) tall.",
          source: %{
            type: :web,
            title: "Eiffel Tower",
            url: "https://example.com/eiffel-tower"
          },
          metadata: %{
            "provider_type" => "web_search_result_location",
            "encrypted_index" => "Eo8BCioI..."
          }
        })

      part = %{ContentPart.text!("The tower is 330 metres tall.") | citations: [citation]}
      result = ChatAnthropic.content_part_for_api(part)

      assert result == %{
               "type" => "text",
               "text" => "The tower is 330 metres tall.",
               "citations" => [
                 %{
                   "type" => "web_search_result_location",
                   "cited_text" => "The tower is 330 metres (1,083 ft) tall.",
                   "url" => "https://example.com/eiffel-tower",
                   "title" => "Eiffel Tower",
                   "encrypted_index" => "Eo8BCioI..."
                 }
               ]
             }
    end

    test "round-trips unknown Anthropic citations from raw metadata" do
      raw = %{
        "type" => "future_location_type",
        "cited_text" => "Future snippet",
        "custom_field" => "abc"
      }

      citation =
        Citation.new!(%{
          cited_text: "Future snippet",
          metadata: %{"provider_type" => "future_location_type", "raw" => raw}
        })

      part = %{ContentPart.text!("Future text") | citations: [citation]}
      result = ChatAnthropic.content_part_for_api(part)

      assert result["citations"] == [raw]
    end

    test "sends a parsed web search response back exactly as received" do
      content = [
        %{"type" => "text", "text" => "I'll search for the height of the Eiffel Tower."},
        %{
          "type" => "server_tool_use",
          "id" => "srvtoolu_01",
          "name" => "web_search",
          "input" => %{"query" => "eiffel tower height"}
        },
        %{
          "type" => "web_search_tool_result",
          "tool_use_id" => "srvtoolu_01",
          "content" => [
            %{
              "type" => "web_search_result",
              "url" => "https://example.com/eiffel-tower",
              "title" => "Eiffel Tower",
              "encrypted_content" => "enc_abc",
              "page_age" => "May 1, 2026"
            }
          ]
        },
        %{
          "type" => "text",
          "text" => "The Eiffel Tower is 330 metres tall.",
          "citations" => [
            %{
              "type" => "web_search_result_location",
              "url" => "https://example.com/eiffel-tower",
              "title" => "Eiffel Tower",
              "encrypted_index" => "Eo8BCioI...",
              "cited_text" => "The tower is 330 metres (1,083 ft) tall."
            },
            %{
              "type" => "web_search_result_location",
              "url" => "https://example.com/untitled",
              "title" => nil,
              "encrypted_index" => "Eo8BCioJ...",
              "cited_text" => "It was completed in 1889."
            }
          ]
        }
      ]

      response = %{
        "id" => "msg_web_roundtrip",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 120, "output_tokens" => 60},
        "content" => content
      }

      msg = ChatAnthropic.do_process_response(ChatAnthropic.new!(%{stream: false}), response)

      assert ChatAnthropic.message_for_api(msg) == %{"role" => "assistant", "content" => content}
    end

    test "sends parsed search_result_location citations back exactly as received" do
      content = [
        %{
          "type" => "text",
          "text" => "All API requests must include an API key.",
          "citations" => [
            %{
              "type" => "search_result_location",
              "cited_text" => "All API requests must include an API key.",
              "source" => "https://docs.example.com/api-reference",
              "title" => "API Reference - Authentication",
              "search_result_index" => 0,
              "start_block_index" => 0,
              "end_block_index" => 1
            },
            %{
              "type" => "search_result_location",
              "cited_text" => "Keys rotate every 90 days.",
              "source" => "kb-article-42",
              "title" => nil,
              "search_result_index" => 1,
              "start_block_index" => 2,
              "end_block_index" => 3
            }
          ]
        }
      ]

      response = %{
        "id" => "msg_search_result_roundtrip",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 120, "output_tokens" => 60},
        "content" => content
      }

      msg = ChatAnthropic.do_process_response(ChatAnthropic.new!(%{stream: false}), response)

      assert ChatAnthropic.message_for_api(msg) == %{"role" => "assistant", "content" => content}
    end

    test "sends a citation without a type back exactly as received" do
      content = [
        %{
          "type" => "text",
          "text" => "Untyped citation text",
          "citations" => [%{"cited_text" => "Untyped snippet", "custom_field" => "abc"}]
        }
      ]

      response = %{
        "id" => "msg_untyped_roundtrip",
        "type" => "message",
        "role" => "assistant",
        "stop_reason" => "end_turn",
        "usage" => %{"input_tokens" => 50, "output_tokens" => 20},
        "content" => content
      }

      {msg, _log} =
        ExUnit.CaptureLog.with_log(fn ->
          ChatAnthropic.do_process_response(ChatAnthropic.new!(%{stream: false}), response)
        end)

      assert ChatAnthropic.message_for_api(msg) == %{"role" => "assistant", "content" => content}
    end

    test "raises LangChainError (not KeyError) when :media option is missing for base64 image" do
      # Previously this raised KeyError which bypassed LangChainError rescue blocks
      part =
        ContentPart.new!(%{
          type: :image,
          content: "base64encodeddata",
          options: [source: :base64]
        })

      assert_raise LangChainError,
                   ~r/Required :media option missing for base64-encoded image/,
                   fn ->
                     ChatAnthropic.content_part_for_api(part)
                   end
    end

    test "raises LangChainError (not KeyError) when :media option is missing for base64 document" do
      part =
        ContentPart.new!(%{
          type: :file,
          content: "base64encodeddata",
          options: [source: :base64]
        })

      assert_raise LangChainError,
                   ~r/Required :media option missing for base64-encoded document/,
                   fn ->
                     ChatAnthropic.content_part_for_api(part)
                   end
    end
  end

  describe "function_for_api/1" do
    test "turns a function definition into the expected JSON format" do
      # with no description
      tool =
        Function.new!(%{
          name: "do_something",
          parameters: [],
          function: fn _args, _context -> :ok end
        })

      output = ChatAnthropic.function_for_api(tool)

      assert output == %{
               "name" => "do_something",
               "input_schema" => %{
                 "properties" => %{},
                 "type" => "object",
                 "additionalProperties" => false
               }
             }

      # with no parameters but has description
      tool =
        Function.new!(%{
          name: "do_something",
          parameters: [],
          description: "Does something",
          function: fn _args, _context -> :ok end
        })

      output = ChatAnthropic.function_for_api(tool)

      assert output == %{
               "name" => "do_something",
               "description" => "Does something",
               "input_schema" => %{
                 "properties" => %{},
                 "type" => "object",
                 "additionalProperties" => false
               }
             }

      # with parameters
      tool =
        Function.new!(%{
          name: "do_something",
          parameters: [
            FunctionParam.new!(%{
              name: "person",
              type: :object,
              required: true,
              object_properties: [
                FunctionParam.new!(%{type: :string, name: "name", required: true}),
                FunctionParam.new!(%{type: :number, name: "age"}),
                FunctionParam.new!(%{type: :string, name: "occupation"})
              ]
            })
          ],
          function: fn _args, _context -> :ok end
        })

      output = ChatAnthropic.function_for_api(tool)

      assert output == %{
               "name" => "do_something",
               "input_schema" => %{
                 "type" => "object",
                 "properties" => %{
                   "person" => %{
                     "type" => "object",
                     "properties" => %{
                       "age" => %{"type" => "number"},
                       "name" => %{"type" => "string"},
                       "occupation" => %{"type" => "string"}
                     },
                     "required" => ["name"],
                     "additionalProperties" => false
                   }
                 },
                 "required" => ["person"],
                 "additionalProperties" => false
               }
             }
    end

    test "supports cache_control on the function options" do
      tool =
        Function.new!(%{
          name: "do_something",
          parameters: [],
          function: fn _args, _context -> :ok end,
          options: [cache_control: true]
        })

      output = ChatAnthropic.function_for_api(tool)

      assert output == %{
               "name" => "do_something",
               "input_schema" => %{
                 "properties" => %{},
                 "type" => "object",
                 "additionalProperties" => false
               },
               "cache_control" => %{"type" => "ephemeral"}
             }
    end

    test "supports strict mode on the function definition" do
      json_schema = %{"properties" => %{}, "type" => "object", "additionalProperties" => false}

      tool =
        Function.new!(%{
          name: "do_something",
          parameters_schema: json_schema,
          function: fn _args, _context -> :ok end,
          strict: true
        })

      output = ChatAnthropic.function_for_api(tool)

      assert output == %{
               "name" => "do_something",
               "input_schema" => json_schema,
               "strict" => true
             }
    end

    test "tools work with minimal definition and no parameters" do
      {:ok, fun} =
        Function.new(%{name: "hello_world", function: &hello_world/2})

      result = ChatAnthropic.function_for_api(fun)

      assert result == %{
               "name" => "hello_world",
               #  NOTE: Sends the required empty parameter definition when none set
               "input_schema" => %{
                 "properties" => %{},
                 "type" => "object",
                 "additionalProperties" => false
               }
             }
    end

    test "supports function parameters_schema" do
      params_def = %{
        "type" => "object",
        "properties" => %{
          "p1" => %{"description" => nil, "type" => "string"},
          "p2" => %{"description" => "Param 2", "type" => "number"},
          "p3" => %{
            "description" => nil,
            "enum" => ["yellow", "red", "green"],
            "type" => "string"
          }
        },
        "required" => ["p1"]
      }

      fun =
        Function.new!(%{
          name: "say_hi",
          description: "Provide a friendly greeting.",
          parameters_schema: params_def,
          function: fn _args, _context -> "Hi" end
        })

      result = ChatAnthropic.function_for_api(fun)

      assert result == %{
               "name" => "say_hi",
               "description" => "Provide a friendly greeting.",
               "input_schema" => Map.put(params_def, "additionalProperties", false)
             }
    end

    test "does not override explicit additionalProperties in user-provided schema" do
      params_def = %{
        "type" => "object",
        "properties" => %{
          "data" => %{"type" => "string"}
        },
        "required" => [],
        "additionalProperties" => true
      }

      fun =
        Function.new!(%{
          name: "flexible_tool",
          parameters_schema: params_def,
          function: fn _args, _context -> :ok end
        })

      result = ChatAnthropic.function_for_api(fun)

      # put_new should not override the explicit true value
      assert result["input_schema"]["additionalProperties"] == true
    end
  end

  describe "for_api/1" do
    test "turns a tool_call into expected JSON format" do
      call = ToolCall.new!(%{call_id: "toolu_123", name: "greet", arguments: %{"name" => "John"}})

      json = ChatAnthropic.for_api(call)

      expected = %{
        "type" => "tool_use",
        "id" => "toolu_123",
        "name" => "greet",
        "input" => %{"name" => "John"}
      }

      assert json == expected
    end

    test "normalizes string arguments to a JSON object for tool_use input" do
      # A ToolCall whose arguments never went through completion still holds a
      # raw JSON string. It must be serialized as an object, not a string, or
      # Anthropic rejects the request with "Input should be an object".
      call = %ToolCall{
        status: :incomplete,
        type: :function,
        call_id: "toolu_123",
        name: "create_task",
        arguments: ~s({"title":"x"})
      }

      assert %{"input" => %{"title" => "x"}} = ChatAnthropic.for_api(call)
    end

    test "normalizes empty-string arguments to an empty object for tool_use input" do
      # `"" || %{}` is `""`, so an empty-string accumulation slips through the
      # old guard. A zero-argument tool call must send an empty object.
      call = %ToolCall{
        status: :incomplete,
        type: :function,
        call_id: "toolu_123",
        name: "ping",
        arguments: ""
      }

      assert %{"input" => %{}} = ChatAnthropic.for_api(call)
    end

    test "turns a tool result into expected JSON format" do
      tool_success_result = ToolResult.new!(%{tool_call_id: "toolu_123", content: "tool answer"})

      json = ChatAnthropic.for_api(tool_success_result)

      expected = %{
        "type" => "tool_result",
        "tool_use_id" => "toolu_123",
        "content" => [%{"text" => "tool answer", "type" => "text"}],
        "is_error" => false
      }

      assert json == expected

      tool_error_result =
        ToolResult.new!(%{tool_call_id: "toolu_234", content: "stuff failed", is_error: true})

      json = ChatAnthropic.for_api(tool_error_result)

      expected = %{
        "type" => "tool_result",
        "tool_use_id" => "toolu_234",
        "content" => [%{"text" => "stuff failed", "type" => "text"}],
        "is_error" => true
      }

      assert json == expected
    end
  end

  describe "post_process_and_combines_messages/1" do
    test "returns role alternating messages unchanged" do
      messages =
        [
          Message.new_user!("Hi."),
          Message.new_assistant!(%{content: "Well, hi to you too."}),
          Message.new_user!([
            ContentPart.new!(%{type: :text, content: "No, I said 'hi' first."})
          ]),
          Message.new_assistant!(%{
            tool_calls: [ToolCall.new!(%{call_id: "call_123", name: "greet", arguments: %{}})]
          }),
          Message.new_tool_result!(%{
            tool_results: [
              ToolResult.new!(%{
                tool_call_id: "call_123",
                content: "sudo hi",
                name: "greet",
                arguments: %{}
              })
            ]
          }),
          Message.new_assistant!(%{content: "No, \"sudo hi\""}),
          Message.new_user!("Ah, yes, you win."),
          Message.new_assistant!(%{content: "Thank you for playing."})
        ]
        |> Enum.map(&ChatAnthropic.message_for_api(&1))

      assert messages == ChatAnthropic.post_process_and_combine_messages(messages)
    end
  end

  describe "image vision using message parts" do
    for api <- @apis do
      Module.put_attribute(__MODULE__, :tag, {:"live_#{api}", true})
      @tag live_call: true, live_api: api
      test "#{BedrockHelpers.prefix_for(api)} supports multi-modal user message with image prompt",
           %{api_config: api_config} do
        image_data = load_image_base64("barn_owl.jpg")

        # https://docs.anthropic.com/claude/reference/messages-examples#vision
        {:ok, chat} = ChatAnthropic.new(%{model: @test_model} |> Map.merge(api_config))

        message =
          Message.new_user!([
            ContentPart.text!("Identify what this is a picture of:"),
            ContentPart.image!(image_data, media: :jpg)
          ])

        {:ok, response} = ChatAnthropic.call(chat, [message], [])

        assert %Message{role: :assistant} = response
        text_content = ContentPart.parts_to_string(response.content)
        assert String.contains?(text_content |> String.downcase(), "barn owl")
      end
    end
  end

  describe "a tool use" do
    @tag live_call: true, live_anthropic: true
    test "executes a call with tool_choice set as a specific name" do
      # https://docs.anthropic.com/claude/reference/messages-examples#vision
      {:ok, chat} =
        ChatAnthropic.new(%{
          model: @test_model,
          tool_choice: %{"type" => "tool", "name" => "do_another_thing"}
        })

      message =
        Message.new_user!("Call the tool with the name 'foo'")

      tool_1 =
        Function.new!(%{
          name: "do_something",
          parameters: [FunctionParam.new!(%{type: :string, name: "value", required: true})],
          function: fn _args, _context -> :ok end
        })

      tool_2 =
        Function.new!(%{
          name: "do_another_thing",
          parameters: [FunctionParam.new!(%{type: :string, name: "name", required: true})],
          function: fn _args, _context -> :ok end
        })

      {:ok, response} = ChatAnthropic.call(chat, [message], [tool_1, tool_2])

      assert %Message{role: :assistant} = response
      assert [%ToolCall{} = call] = response.tool_calls
      assert call.status == :complete
      assert call.type == :function
      assert call.name == "do_another_thing"
      assert call.arguments == %{"name" => "foo"}
    end

    for api <- @apis do
      Module.put_attribute(__MODULE__, :tag, {:"live_#{api}", true})
      @tag live_call: true, live_api: api
      test "#{BedrockHelpers.prefix_for(api)} uses a tool with no parameters", %{
        api_config: api_config
      } do
        # https://docs.anthropic.com/en/docs/tool-use
        {:ok, chat} = ChatAnthropic.new(%{model: api_config.model} |> Map.merge(api_config))

        message = Message.new_user!("Use the 'do_something' tool.")

        tool =
          Function.new!(%{
            name: "do_something",
            parameters: [],
            function: fn _args, _context -> :ok end
          })

        {:ok, response} = ChatAnthropic.call(chat, [message], [tool])

        assert %Message{role: :assistant} = response
        assert [%ToolCall{} = call] = response.tool_calls
        assert call.status == :complete
        assert call.type == :function
        assert call.name == "do_something"
        # detects empty and returns nil
        assert call.arguments == nil

        # %LangChain.Message{
        #   content: "<thinking>\nThe user has requested to use the 'do_something' tool. Let's look at the parameters for this tool:\n<function>{\"name\": \"do_something\", \"parameters\": {\"properties\": {}, \"type\": \"object\"}}</function>\n\nThis tool does not require any parameters. Since there are no required parameters missing, we can proceed with invoking the 'do_something' tool.\n</thinking>",
        #   index: nil,
        #   status: :complete,
        #   role: :assistant,
        #   name: nil,
        #   tool_calls: [
        #     %LangChain.Message.ToolCall{
        #       status: :complete,
        #       type: :function,
        #       call_id: "toolu_01Pch8mywrRttVZNK3zvntuF",
        #       name: "do_something",
        #       arguments: %{},
        #       index: nil
        #     }
        #   ],
        # }
      end
    end
  end

  for api <- @apis do
    Module.put_attribute(__MODULE__, :tag, {:"live_#{api}", true})
    @tag live_call: true, live_api: api
    test "#{BedrockHelpers.prefix_for(api)} uses a tool with parameters", %{
      api_config: api_config
    } do
      # https://docs.anthropic.com/claude/reference/messages-examples#vision
      {:ok, chat} = ChatAnthropic.new(%{model: api_config.model} |> Map.merge(api_config))

      message = Message.new_user!("Use the 'do_something' tool with the value 'cat'.")

      tool =
        Function.new!(%{
          name: "do_something",
          parameters: [FunctionParam.new!(%{type: :string, name: "value", required: true})],
          function: fn _args, _context -> :ok end
        })

      {:ok, response} = ChatAnthropic.call(chat, [message], [tool])

      assert %Message{role: :assistant} = response
      assert [%ToolCall{} = call] = response.tool_calls
      assert call.status == :complete
      assert call.type == :function
      assert call.name == "do_something"
      assert call.arguments == %{"value" => "cat"}

      # %LangChain.Message{
      #   content: "<thinking>\nThe user is requesting to call the do_something tool, which has one required parameter 'value'. They have provided the value \"cat\" which is a valid string for this parameter. Since all required parameters are provided, we can proceed with calling the function.\n</thinking>",
      #   index: nil,
      #   status: :complete,
      #   role: :assistant,
      #   name: nil,
      #   tool_calls: [
      #     %LangChain.Message.ToolCall{
      #       status: :complete,
      #       type: :function,
      #       call_id: "toolu_01U7B3rKa12PxbSunG49SRHD",
      #       name: "do_something",
      #       arguments: %{"value" => "cat"},
      #       index: nil
      #     }
      #   ],
      # }
    end

    @tag live_call: true, live_api: api
    test "#{BedrockHelpers.prefix_for(api)} streams a tool call with parameters", %{
      api_config: api_config
    } do
      handler = %{
        on_llm_new_delta: fn %LLMChain{} = _chain, delta ->
          # IO.inspect(delta, label: "DELTA")
          send(self(), {:streamed_fn, delta})
        end
      }

      {:ok, chat} =
        ChatAnthropic.new(%{model: api_config.model, stream: true} |> Map.merge(api_config))

      text =
        "People tell me I should be more patient, but I can't just sit around waiting for that to happen"

      user_message = Message.new_user!("Use the 'do_something' tool with the value '#{text}'.")

      tool =
        Function.new!(%{
          name: "do_something",
          parameters: [FunctionParam.new!(%{type: :string, name: "value", required: true})],
          function: fn _args, _context ->
            # IO.inspect(args, label: "FUNCTION EXECUTED")
            {:ok, "SUCCESS"}
          end
        })

      # verbose: true
      {:ok, updated_chain} =
        LLMChain.new!(%{llm: chat, verbose: false})
        |> LLMChain.add_message(user_message)
        |> LLMChain.add_tools(tool)
        |> LLMChain.add_callback(handler)
        |> LLMChain.run(mode: :until_success)

      # has the result from the function execution
      [tool_result] = updated_chain.last_message.tool_results
      assert tool_result.content == [ContentPart.text!("SUCCESS")]
    end

    describe "#{BedrockHelpers.prefix_for(api)} works within a chain" do
      Module.put_attribute(__MODULE__, :tag, {:"live_#{api}", true})
      @tag live_call: true, live_api: api
      test "works with a streaming response", %{api_config: api_config, live_api: api} do
        test_pid = self()

        handler = %{
          on_llm_new_delta: fn %LLMChain{} = _chain, delta ->
            send(test_pid, {:streamed_fn, delta})
          end
        }

        {:ok, chat} =
          ChatAnthropic.new(
            %{stream: true}
            |> Map.merge(api_config)
          )

        {:ok, updated_chain} =
          %{llm: chat}
          |> LLMChain.new!()
          |> LLMChain.add_message(Message.new_user!("Say, 'Hi!'!"))
          |> LLMChain.add_callback(handler)
          |> LLMChain.run()

        assert updated_chain.last_message.content == [ContentPart.text!("Hi!")]
        assert updated_chain.last_message.status == :complete
        assert updated_chain.last_message.role == :assistant
        # the final message includes the token usage
        assert %TokenUsage{input: usage} = updated_chain.last_message.metadata.usage
        # Anthropic and Bedrock compute token usage differently for the same inputs.
        # The Vertex test model is Claude Haiku 5.5, which counts 30.
        expected_usages =
          if api == :anthropic_vertex do
            [30]
          else
            [20, 40]
          end

        assert usage in expected_usages

        assert_received {:streamed_fn, data}
        assert [%MessageDelta{role: :assistant} | _] = data
      end

      Module.put_attribute(__MODULE__, :tag, {:"live_#{api}", true})
      @tag live_call: true, live_api: api
      test "works with NON streaming response and fires ratelimit callback and token usage", %{
        api_config: api_config,
        live_api: api
      } do
        test_pid = self()

        handler = %{
          on_llm_new_message: fn %LLMChain{} = _chain, message ->
            send(test_pid, {:received_msg, message})
          end,
          on_llm_ratelimit_info: fn %LLMChain{} = _chain, headers ->
            send(test_pid, {:fired_ratelimit_info, headers})
          end,
          on_llm_token_usage: fn %LLMChain{} = _chain, usage ->
            send(self(), {:fired_token_usage, usage})
          end,
          on_llm_response_headers: fn %LLMChain{} = _chain, response_headers ->
            send(self(), {:fired_response_headers, response_headers})
          end
        }

        {:ok, updated_chain} =
          LLMChain.new!(%{
            llm: ChatAnthropic.new!(%{stream: false} |> Map.merge(api_config))
          })
          |> LLMChain.add_message(Message.new_user!("Say, 'Hi!'!"))
          |> LLMChain.add_callback(handler)
          |> LLMChain.run()

        assert updated_chain.last_message.content == [ContentPart.text!("Hi!")]
        assert updated_chain.last_message.status == :complete
        assert updated_chain.last_message.role == :assistant
        # the last message includes the token usage. The Vertex test model is
        # Claude Haiku 5.5, which counts 30 input tokens where Claude Haiku 4.5 counts 20.
        expected_input =
          if api == :anthropic_vertex do
            30
          else
            20
          end

        assert %TokenUsage{input: ^expected_input} = updated_chain.last_message.metadata.usage

        assert_received {:received_msg, data}
        assert %Message{role: :assistant} = data

        assert_received {:fired_ratelimit_info, info}

        # Only the Anthropic API sends rate limit headers.
        if api == :anthropic do
          assert %{
                   "anthropic-ratelimit-requests-limit" => _,
                   "anthropic-ratelimit-requests-remaining" => _,
                   "anthropic-ratelimit-requests-reset" => _,
                   "anthropic-ratelimit-tokens-limit" => _,
                   "anthropic-ratelimit-tokens-remaining" => _,
                   "anthropic-ratelimit-tokens-reset" => _,
                   #  Not always included
                   #  "retry-after" => _,
                   "request-id" => _
                 } = info
        end

        # should have fired the token usage callback
        assert_received {:fired_token_usage, usage}
        assert %TokenUsage{input: ^expected_input} = usage

        # should have fired the response headers callback
        assert_received {:fired_response_headers, response_headers}
        assert %{"content-type" => ["application/json"]} = response_headers

        # Google's front end for Vertex AI does not send a connection header.
        if api != :anthropic_vertex do
          assert %{"connection" => ["keep-alive"]} = response_headers
        end
      end

      Module.put_attribute(__MODULE__, :tag, {:"live_#{api}", true})
      @tag live_call: true, live_api: api
      test "supports continuing a conversation with streaming", %{api_config: api_config} do
        test_pid = self()

        handler = %{
          on_llm_new_delta: fn %LLMChain{} = _chain, delta ->
            # IO.inspect(data, label: "DATA")
            send(test_pid, {:streamed_fn, delta})
          end
        }

        chat =
          ChatAnthropic.new!(
            %{model: api_config.model, stream: true}
            |> Map.merge(api_config)
          )

        {:ok, updated_chain} =
          %{llm: chat}
          |> LLMChain.new!()
          |> LLMChain.add_message(Message.new_system!("You are a helpful and concise assistant."))
          |> LLMChain.add_message(Message.new_user!("Say, 'Hi!'!"))
          |> LLMChain.add_message(Message.new_assistant!("Hi!"))
          |> LLMChain.add_message(Message.new_user!("What's the capitol of Norway?"))
          |> LLMChain.add_callback(handler)
          |> LLMChain.run()

        assert ContentPart.parts_to_string(updated_chain.last_message.content) =~ "Oslo"
        assert updated_chain.last_message.status == :complete
        assert updated_chain.last_message.role == :assistant

        assert_received {:streamed_fn, data}
        assert [%MessageDelta{role: :assistant} | _] = data
      end
    end

    # @tag live_call: true, live_anthropic: true
    # test "supports starting the assistant's response message and continuing it" do
    #   test_pid = self()

    #   handler = %{
    #     on_llm_new_delta: fn _model, delta ->
    #       # IO.inspect(data, label: "DATA")
    #       send(test_pid, {:streamed_fn, data})
    #     end
    #   }

    #   {:ok, result_chain, last_message} =
    #     LLMChain.new!(%{llm: %ChatAnthropic{model: api_config.model, stream: true, callbacks: [handler]}})
    #     |> LLMChain.add_message(Message.new_system!("You are a helpful and concise assistant."))
    #     |> LLMChain.add_message(
    #       Message.new_user!(
    #         "What's the capitol of Norway? Please respond with the answer <answer>{{ANSWER}}</answer>."
    #       )
    #     )
    #     |> LLMChain.add_message(Message.new_assistant!("<answer>"))
    #     |> LLMChain.run()

    #   assert last_message.content =~ "Oslo"
    #   assert last_message.status == :complete
    #   assert last_message.role == :assistant

    #   # TODO: MERGE A CONTINUED Assistant message with the one we provided.

    #   IO.inspect(result_chain, label: "FINAL CHAIN")
    #   IO.inspect(last_message)

    #   assert_received {:streamed_fn, data}
    #   assert %MessageDelta{role: :assistant} = data

    #   assert false
    # end
  end

  describe "use in LLMChain" do
    @tag live_call: true, live_anthropic: true
    test "NOT STREAMED with callbacks and token usage" do
      handler = %{
        on_llm_new_delta: fn %LLMChain{} = _chain, deltas ->
          send(self(), {:test_stream_deltas, deltas})
        end,
        on_message_processed: fn %LLMChain{} = _chain, message ->
          send(self(), {:test_message_processed, message})
        end,
        on_llm_token_usage: fn %LLMChain{} = _chain, usage ->
          send(self(), {:test_token_usage, usage})
        end
      }

      # We can construct an LLMChain from a PromptTemplate and an LLM.
      model = ChatAnthropic.new!(%{temperature: 1, seed: 0, stream: false})

      {:ok, updated_chain} =
        %{llm: model}
        |> LLMChain.new!()
        |> LLMChain.add_callback(handler)
        |> LLMChain.add_messages([
          Message.new_user!("Suggest one good name for a company that makes colorful socks?")
        ])
        |> LLMChain.run()

      assert %Message{role: :assistant} = updated_chain.last_message
      assert %TokenUsage{input: 28} = updated_chain.last_message.metadata.usage

      assert_received {:test_message_processed, message}
      assert %Message{role: :assistant} = message
      # the final returned message should match the callback message
      assert message == updated_chain.last_message
      # we should have received the final combined message
      refute_received {:test_stream_deltas, _delta}

      assert_received {:test_token_usage, usage}
      assert %TokenUsage{input: 28} = usage
    end

    @tag live_call: true, live_anthropic: true
    test "STREAMED with callbacks and token usage" do
      handler = %{
        on_llm_new_delta: fn %LLMChain{} = _chain, deltas ->
          send(self(), deltas)
        end,
        on_message_processed: fn %LLMChain{} = _chain, message ->
          send(self(), {:test_message_processed, message})
        end,
        on_llm_token_usage: fn %LLMChain{} = _chain, usage ->
          send(self(), {:test_token_usage, usage})
        end
      }

      # We can construct an LLMChain from a PromptTemplate and an LLM.
      model =
        ChatAnthropic.new!(%{
          temperature: 1,
          seed: 0,
          stream: true
        })

      original_chain =
        %{llm: model}
        |> LLMChain.new!()
        |> LLMChain.add_callback(handler)
        |> LLMChain.add_messages([
          Message.new_user!("Suggest one good name for a company that makes colorful socks?")
        ])

      {:ok, updated_chain} = original_chain |> LLMChain.run()

      assert %Message{role: :assistant, status: :complete} = updated_chain.last_message
      assert %TokenUsage{input: 56} = updated_chain.last_message.metadata.usage

      assert_received {:test_message_processed, message}
      assert %Message{role: :assistant} = message
      # the final returned message should match the callback message
      assert message == updated_chain.last_message

      assert_received {:test_token_usage, usage}
      assert %TokenUsage{input: 56} = usage

      # get all the deltas sent to the test process
      deltas = collect_messages() |> List.flatten()

      # apply the deltas to the original chain
      {:ok, delta_merged_chain} = LLMChain.apply_deltas(original_chain, deltas)

      # the received merged deltas should match the ones assembled by the chain.
      # This is also verifying that we're receiving the token usage via sent
      # deltas.
      assert delta_merged_chain.last_message == updated_chain.last_message
    end
  end

  describe "serialize_config/2" do
    test "does not include the API key or callbacks" do
      model = ChatAnthropic.new!(%{model: "claude-3-haiku-20240307"})
      result = ChatAnthropic.serialize_config(model)
      assert result["version"] == 1
      refute Map.has_key?(result, "api_key")
      refute Map.has_key?(result, "callbacks")
    end

    test "creates expected map" do
      model =
        ChatAnthropic.new!(%{
          model: "claude-3-haiku-20240307",
          temperature: 0,
          max_tokens: 1234
        })

      result = ChatAnthropic.serialize_config(model)

      assert result == %{
               "endpoint" => "https://api.anthropic.com/v1/messages",
               "model" => "claude-3-haiku-20240307",
               "max_tokens" => 1234,
               "receive_timeout" => 60000,
               "stream" => false,
               "temperature" => 0.0,
               "api_version" => "2023-06-01",
               "top_k" => nil,
               "top_p" => nil,
               "beta_headers" => ["structured-outputs-2025-11-13"],
               "json_response" => false,
               "json_schema" => nil,
               "module" => "Elixir.LangChain.ChatModels.ChatAnthropic",
               "version" => 1
             }
    end

    test "includes json_response and json_schema in the serialized config" do
      json_schema = %{
        "type" => "object",
        "properties" => %{"name" => %{"type" => "string"}},
        "required" => ["name"],
        "additionalProperties" => false
      }

      model =
        ChatAnthropic.new!(%{
          model: "claude-3-haiku-20240307",
          json_response: true,
          json_schema: json_schema
        })

      result = ChatAnthropic.serialize_config(model)
      assert result["json_response"] == true
      assert result["json_schema"] == json_schema
    end

    test "includes beta_headers in the serialized config" do
      custom_beta_headers = ["custom-beta-feature-1", "custom-beta-feature-2"]

      model =
        ChatAnthropic.new!(%{
          model: "claude-3-haiku-20240307",
          beta_headers: custom_beta_headers
        })

      result = ChatAnthropic.serialize_config(model)

      assert result["beta_headers"] == custom_beta_headers
    end
  end

  describe "beta_headers" do
    test "adds beta headers to request headers when provided" do
      expect(Req, :post, fn req_struct, _opts ->
        assert req_struct.headers["anthropic-beta"] == ["beta1"]
      end)

      model = ChatAnthropic.new!(%{stream: true, model: @test_model, beta_headers: ["beta1"]})
      ChatAnthropic.call(model, "prompt", [])
    end

    test "joins multiple beta headers with commas" do
      expect(Req, :post, fn req_struct, _opts ->
        assert req_struct.headers["anthropic-beta"] == ["beta1,beta2"]
      end)

      model =
        ChatAnthropic.new!(%{stream: true, model: @test_model, beta_headers: ["beta1", "beta2"]})

      ChatAnthropic.call(model, "prompt", [])
    end

    test "does not add anthropic-beta header when beta_headers is empty" do
      expect(Req, :post, fn req_struct, _opts ->
        refute Map.has_key?(req_struct.headers, "anthropic-beta")
      end)

      model =
        ChatAnthropic.new!(%{stream: true, model: @test_model, beta_headers: []})

      ChatAnthropic.call(model, "prompt", [])
    end

    test "defaults to structured-outputs-2025-11-13 when beta_headers is not provided" do
      expect(Req, :post, fn req_struct, _opts ->
        assert req_struct.headers["anthropic-beta"] == ["structured-outputs-2025-11-13"]
      end)

      model = ChatAnthropic.new!(%{stream: true, model: @test_model})

      ChatAnthropic.call(model, "prompt", [])
    end
  end

  describe "suppress_api_key" do
    test "defaults to false" do
      model = ChatAnthropic.new!(%{model: @test_model})
      assert model.suppress_api_key == false
    end

    test "new!/1 accepts suppress_api_key: true" do
      model = ChatAnthropic.new!(%{model: @test_model, suppress_api_key: true})
      assert model.suppress_api_key == true
    end

    test "new/1 accepts a string-keyed \"suppress_api_key\" => true" do
      assert {:ok, model} =
               ChatAnthropic.new(%{"model" => @test_model, "suppress_api_key" => true})

      assert model.suppress_api_key == true
    end

    test "omits the x-api-key header when suppress_api_key is true" do
      expect(Req, :post, fn req_struct, _opts ->
        refute Map.has_key?(req_struct.headers, "x-api-key")
      end)

      model =
        ChatAnthropic.new!(%{
          stream: true,
          model: @test_model,
          api_key: "secret-key",
          suppress_api_key: true
        })

      ChatAnthropic.call(model, "prompt", [])
    end

    test "sends the x-api-key header when suppress_api_key is false" do
      expect(Req, :post, fn req_struct, _opts ->
        assert req_struct.headers["x-api-key"] == ["secret-key"]
      end)

      model = ChatAnthropic.new!(%{stream: true, model: @test_model, api_key: "secret-key"})
      ChatAnthropic.call(model, "prompt", [])
    end
  end

  describe "Vertex AI" do
    setup do
      vertex = %{project_id: "my-project", access_token: fn -> "vertex-token" end}
      %{vertex: vertex}
    end

    test "new/1 accepts a vertex config with the defaults", %{vertex: vertex} do
      assert {:ok, %ChatAnthropic{vertex: %AnthropicVertexConfig{} = config}} =
               ChatAnthropic.new(%{model: @vertex_test_model, vertex: vertex})

      assert %AnthropicVertexConfig{project_id: "my-project", region: "global"} = config
    end

    test "new/1 rejects vertex together with bedrock", %{vertex: vertex} do
      assert {:error, changeset} =
               ChatAnthropic.new(%{
                 model: @vertex_test_model,
                 vertex: vertex,
                 bedrock: %{credentials: fn -> [] end, region: "us-east-1"}
               })

      assert {"cannot be used together with bedrock", _} = changeset.errors[:vertex]
    end

    test "for_api/3 moves the model out of the body and adds the Vertex anthropic_version",
         %{vertex: vertex} do
      model = ChatAnthropic.new!(%{model: @vertex_test_model, stream: true, vertex: vertex})

      data = ChatAnthropic.for_api(model, [Message.new_user!("Hi")], [])

      refute Map.has_key?(data, :model)
      assert %{anthropic_version: "vertex-2023-10-16", stream: true} = data
    end

    test "sends the request to Vertex with the Google access token", %{vertex: vertex} do
      expect(Req, :post, fn req_struct, _opts ->
        assert URI.to_string(req_struct.url) ==
                 "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/publishers/anthropic/models/#{@vertex_test_model}:streamRawPredict"

        assert req_struct.headers["authorization"] == ["Bearer vertex-token"]
        assert req_struct.headers["anthropic-beta"] == ["structured-outputs-2025-11-13"]
        refute Map.has_key?(req_struct.headers, "x-api-key")
        refute Map.has_key?(req_struct.headers, "anthropic-version")
      end)

      model =
        ChatAnthropic.new!(%{
          stream: true,
          model: @vertex_test_model,
          api_key: "anthropic-key",
          vertex: vertex
        })

      ChatAnthropic.call(model, "prompt", [])
    end

    test "sends a non-streamed request to Vertex with the transformed body and access token",
         %{vertex: vertex} do
      expect(Req, :post, fn req_struct ->
        assert URI.to_string(req_struct.url) ==
                 "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/publishers/anthropic/models/#{@vertex_test_model}:rawPredict"

        assert req_struct.headers["authorization"] == ["Bearer vertex-token"]
        assert req_struct.headers["anthropic-beta"] == ["structured-outputs-2025-11-13"]
        refute Map.has_key?(req_struct.headers, "x-api-key")
        refute Map.has_key?(req_struct.headers, "anthropic-version")

        refute Map.has_key?(req_struct.options.json, :model)
        assert %{anthropic_version: "vertex-2023-10-16", stream: false} = req_struct.options.json
      end)

      model =
        ChatAnthropic.new!(%{
          stream: false,
          model: @vertex_test_model,
          api_key: "anthropic-key",
          vertex: vertex
        })

      ChatAnthropic.call(model, "prompt", [])
    end

    test "call/3 returns an authentication error when the access_token function raises" do
      vertex = %{project_id: "my-project", access_token: fn -> raise "metadata server down" end}
      model = ChatAnthropic.new!(%{model: @vertex_test_model, vertex: vertex})

      assert {:error, %LangChainError{type: "authentication_error", message: message}} =
               ChatAnthropic.call(model, "prompt", [])

      assert message == "Failed to get the Vertex AI access token: metadata server down"
    end

    test "do_process_response/2 reads a streamed Google Cloud error", %{vertex: vertex} do
      model = ChatAnthropic.new!(%{model: @vertex_test_model, stream: true, vertex: vertex})

      not_found = [
        %{
          "error" => %{
            "code" => 404,
            "message" => "Publisher model `claude-does-not-exist` was not found",
            "status" => "NOT_FOUND"
          }
        }
      ]

      assert {:error,
              %LangChainError{
                type: nil,
                message: "Publisher model `claude-does-not-exist` was not found"
              }} = ChatAnthropic.do_process_response(model, not_found)
    end

    test "do_process_response/2 reads a streamed Google Cloud quota error as a rate limit",
         %{vertex: vertex} do
      model = ChatAnthropic.new!(%{model: @vertex_test_model, stream: true, vertex: vertex})

      quota_exceeded = [
        %{
          "error" => %{
            "code" => 429,
            "message" => "Quota exceeded for aiplatform.googleapis.com",
            "status" => "RESOURCE_EXHAUSTED"
          }
        }
      ]

      assert {:error, %LangChainError{type: "rate_limit_exceeded"} = error} =
               ChatAnthropic.do_process_response(model, quota_exceeded)

      assert error.message == "Quota exceeded for aiplatform.googleapis.com"
      assert ChatAnthropic.retry_on_fallback?(error)
    end

    test "do_process_response/2 reads a Google Cloud unavailable error as overloaded",
         %{vertex: vertex} do
      model = ChatAnthropic.new!(%{model: @vertex_test_model, vertex: vertex})

      unavailable = %{
        "error" => %{
          "code" => 503,
          "message" => "The service is currently unavailable.",
          "status" => "UNAVAILABLE"
        }
      }

      assert {:error, %LangChainError{type: "overloaded"} = error} =
               ChatAnthropic.do_process_response(model, unavailable)

      assert error.message == "The service is currently unavailable."
      assert ChatAnthropic.retry_on_fallback?(error)
    end

    test "do_process_response/2 reads a streamed Google Cloud deadline error as a timeout",
         %{vertex: vertex} do
      model = ChatAnthropic.new!(%{model: @vertex_test_model, stream: true, vertex: vertex})

      deadline_exceeded = [
        %{
          "error" => %{
            "code" => 504,
            "message" => "Deadline expired before operation could complete.",
            "status" => "DEADLINE_EXCEEDED"
          }
        }
      ]

      assert {:error, %LangChainError{type: "timeout"} = error} =
               ChatAnthropic.do_process_response(model, deadline_exceeded)

      assert error.message == "Deadline expired before operation could complete."
      assert ChatAnthropic.retry_on_fallback?(error)
    end
  end

  describe "cache_messages for multi-turn conversations" do
    test "when cache_messages is enabled, adds cache_control to last user message's last ContentPart" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true}})

      messages = [
        Message.new_user!("First message"),
        Message.new_assistant!("First response"),
        Message.new_user!("Second message")
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # Find the last user message in the API data
      last_user_message = List.last(data.messages)

      assert last_user_message["role"] == "user"
      # Get the last content part
      last_content = List.last(last_user_message["content"])
      # Should have cache_control set
      assert last_content["cache_control"] == %{"type" => "ephemeral"}
    end

    test "when cache_messages is disabled, does not add cache_control automatically" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: false}})

      messages = [
        Message.new_user!("First message"),
        Message.new_assistant!("First response"),
        Message.new_user!("Second message")
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # Find the last user message in the API data
      last_user_message = List.last(data.messages)

      assert last_user_message["role"] == "user"
      # Get the last content part
      last_content = List.last(last_user_message["content"])
      # Should NOT have cache_control
      refute Map.has_key?(last_content, "cache_control")
    end

    test "when cache_messages is not set, does not add cache_control automatically" do
      anthropic = ChatAnthropic.new!(%{})

      messages = [
        Message.new_user!("First message"),
        Message.new_assistant!("First response"),
        Message.new_user!("Second message")
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # Find the last user message in the API data
      last_user_message = List.last(data.messages)

      assert last_user_message["role"] == "user"
      # Get the last content part
      last_content = List.last(last_user_message["content"])
      # Should NOT have cache_control
      refute Map.has_key?(last_content, "cache_control")
    end

    test "cache_messages works with multi-part messages" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true}})

      messages = [
        Message.new_user!([
          ContentPart.text!("First part"),
          ContentPart.text!("Second part")
        ]),
        Message.new_assistant!("Response"),
        Message.new_user!([
          ContentPart.text!("Question about document"),
          ContentPart.text!("Additional context")
        ])
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # Find the last user message
      last_user_message = List.last(data.messages)

      assert last_user_message["role"] == "user"
      content_parts = last_user_message["content"]
      assert length(content_parts) == 2

      # Only the LAST content part should have cache_control
      first_part = Enum.at(content_parts, 0)
      refute Map.has_key?(first_part, "cache_control")

      last_part = List.last(content_parts)
      assert last_part["cache_control"] == %{"type" => "ephemeral"}
    end

    test "cache_messages supports TTL configuration with map value" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true, ttl: "1h"}})

      messages = [
        Message.new_user!("First message"),
        Message.new_assistant!("Response"),
        Message.new_user!("Second message")
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # Find the last user message
      last_user_message = List.last(data.messages)

      assert last_user_message["role"] == "user"
      last_content = List.last(last_user_message["content"])
      assert last_content["cache_control"] == %{"type" => "ephemeral", "ttl" => "1h"}
    end

    test "cache_messages with tool results in conversation" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true}})

      messages = [
        Message.new_user!("Use a tool"),
        Message.new_assistant!(%{
          tool_calls: [ToolCall.new!(%{call_id: "call_123", name: "greet", arguments: nil})]
        }),
        Message.new_tool_result!(%{
          tool_results: [ToolResult.new!(%{tool_call_id: "call_123", content: "result"})]
        }),
        Message.new_assistant!("Tool executed"),
        Message.new_user!("What was the result?")
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # The last message in the API should be the last user message
      # Note: tool results get combined with the previous user message by post_process
      last_message = List.last(data.messages)

      assert last_message["role"] == "user"
      # Find the last text content part (not tool_result)
      text_parts =
        Enum.filter(last_message["content"], fn part -> part["type"] == "text" end)

      last_text_part = List.last(text_parts)
      assert last_text_part["cache_control"] == %{"type" => "ephemeral"}
    end

    test "cache_messages does not override explicit cache_control in ContentParts" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true}})

      messages = [
        Message.new_user!([
          ContentPart.text!("First part", cache_control: %{"type" => "ephemeral", "ttl" => "5m"}),
          ContentPart.text!("Second part")
        ])
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      last_user_message = List.last(data.messages)
      content_parts = last_user_message["content"]

      # First part should keep its explicit cache_control
      first_part = Enum.at(content_parts, 0)
      assert first_part["cache_control"] == %{"type" => "ephemeral", "ttl" => "5m"}

      # Last part should get the cache_messages setting
      last_part = List.last(content_parts)
      assert last_part["cache_control"] == %{"type" => "ephemeral"}
    end

    test "simulates moving cache breakpoint in multi-turn conversation" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true}})

      # First turn
      messages_turn1 = [
        Message.new_user!("First question")
      ]

      data1 = ChatAnthropic.for_api(anthropic, messages_turn1, [])
      last_msg1 = List.last(data1.messages)
      assert last_msg1["role"] == "user"
      last_content1 = List.last(last_msg1["content"])
      assert last_content1["cache_control"] == %{"type" => "ephemeral"}

      # Second turn - with default count=3, both user messages should have cache_control
      messages_turn2 = [
        Message.new_user!("First question"),
        Message.new_assistant!("First answer"),
        Message.new_user!("Second question")
      ]

      data2 = ChatAnthropic.for_api(anthropic, messages_turn2, [])

      # Both user messages should have cache_control (since count=3 and only 2 user messages)
      last_msg2 = List.last(data2.messages)
      assert last_msg2["role"] == "user"
      last_content2 = List.last(last_msg2["content"])
      assert last_content2["cache_control"] == %{"type" => "ephemeral"}

      first_msg2 = Enum.at(data2.messages, 0)
      assert first_msg2["role"] == "user"
      first_content2 = List.last(first_msg2["content"])
      assert first_content2["cache_control"] == %{"type" => "ephemeral"}
    end

    test "supports custom count for cache breakpoints" do
      # Test with count: 1 - only last user message
      anthropic_1 = ChatAnthropic.new!(%{cache_messages: %{enabled: true, count: 1}})

      messages = [
        Message.new_user!("First"),
        Message.new_assistant!("Response 1"),
        Message.new_user!("Second"),
        Message.new_assistant!("Response 2"),
        Message.new_user!("Third")
      ]

      data = ChatAnthropic.for_api(anthropic_1, messages, [])

      # Get all user messages
      user_messages = Enum.filter(data.messages, fn msg -> msg["role"] == "user" end)
      assert length(user_messages) == 3

      # Only the last user message should have cache_control
      first_user = Enum.at(user_messages, 0)
      first_content = List.last(first_user["content"])
      refute Map.has_key?(first_content, "cache_control")

      second_user = Enum.at(user_messages, 1)
      second_content = List.last(second_user["content"])
      refute Map.has_key?(second_content, "cache_control")

      last_user = Enum.at(user_messages, 2)
      last_content = List.last(last_user["content"])
      assert last_content["cache_control"] == %{"type" => "ephemeral"}
    end

    test "supports count: 2 for cache breakpoints" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true, count: 2}})

      messages = [
        Message.new_user!("First"),
        Message.new_assistant!("Response 1"),
        Message.new_user!("Second"),
        Message.new_assistant!("Response 2"),
        Message.new_user!("Third"),
        Message.new_assistant!("Response 3"),
        Message.new_user!("Fourth")
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # Get all user messages
      user_messages = Enum.filter(data.messages, fn msg -> msg["role"] == "user" end)
      assert length(user_messages) == 4

      # First two user messages should NOT have cache_control
      first_user = Enum.at(user_messages, 0)
      first_content = List.last(first_user["content"])
      refute Map.has_key?(first_content, "cache_control")

      second_user = Enum.at(user_messages, 1)
      second_content = List.last(second_user["content"])
      refute Map.has_key?(second_content, "cache_control")

      # Last two user messages SHOULD have cache_control
      third_user = Enum.at(user_messages, 2)
      third_content = List.last(third_user["content"])
      assert third_content["cache_control"] == %{"type" => "ephemeral"}

      fourth_user = Enum.at(user_messages, 3)
      fourth_content = List.last(fourth_user["content"])
      assert fourth_content["cache_control"] == %{"type" => "ephemeral"}
    end

    test "defaults to count: 3 for cache breakpoints" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true}})

      messages = [
        Message.new_user!("First"),
        Message.new_assistant!("Response 1"),
        Message.new_user!("Second"),
        Message.new_assistant!("Response 2"),
        Message.new_user!("Third"),
        Message.new_assistant!("Response 3"),
        Message.new_user!("Fourth"),
        Message.new_assistant!("Response 4"),
        Message.new_user!("Fifth")
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # Get all user messages
      user_messages = Enum.filter(data.messages, fn msg -> msg["role"] == "user" end)
      assert length(user_messages) == 5

      # First two user messages should NOT have cache_control
      first_user = Enum.at(user_messages, 0)
      first_content = List.last(first_user["content"])
      refute Map.has_key?(first_content, "cache_control")

      second_user = Enum.at(user_messages, 1)
      second_content = List.last(second_user["content"])
      refute Map.has_key?(second_content, "cache_control")

      # Last three user messages SHOULD have cache_control (default count=3)
      third_user = Enum.at(user_messages, 2)
      third_content = List.last(third_user["content"])
      assert third_content["cache_control"] == %{"type" => "ephemeral"}

      fourth_user = Enum.at(user_messages, 3)
      fourth_content = List.last(fourth_user["content"])
      assert fourth_content["cache_control"] == %{"type" => "ephemeral"}

      fifth_user = Enum.at(user_messages, 4)
      fifth_content = List.last(fifth_user["content"])
      assert fifth_content["cache_control"] == %{"type" => "ephemeral"}
    end

    test "limits count to maximum of 4 breakpoints" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true, count: 10}})

      messages = [
        Message.new_user!("First"),
        Message.new_assistant!("Response 1"),
        Message.new_user!("Second"),
        Message.new_assistant!("Response 2"),
        Message.new_user!("Third"),
        Message.new_assistant!("Response 3"),
        Message.new_user!("Fourth"),
        Message.new_assistant!("Response 4"),
        Message.new_user!("Fifth"),
        Message.new_assistant!("Response 5"),
        Message.new_user!("Sixth")
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # Get all user messages
      user_messages = Enum.filter(data.messages, fn msg -> msg["role"] == "user" end)
      assert length(user_messages) == 6

      # First two user messages should NOT have cache_control
      first_user = Enum.at(user_messages, 0)
      first_content = List.last(first_user["content"])
      refute Map.has_key?(first_content, "cache_control")

      second_user = Enum.at(user_messages, 1)
      second_content = List.last(second_user["content"])
      refute Map.has_key?(second_content, "cache_control")

      # Last four user messages SHOULD have cache_control (clamped to max of 4)
      third_user = Enum.at(user_messages, 2)
      third_content = List.last(third_user["content"])
      assert third_content["cache_control"] == %{"type" => "ephemeral"}

      fourth_user = Enum.at(user_messages, 3)
      fourth_content = List.last(fourth_user["content"])
      assert fourth_content["cache_control"] == %{"type" => "ephemeral"}

      fifth_user = Enum.at(user_messages, 4)
      fifth_content = List.last(fifth_user["content"])
      assert fifth_content["cache_control"] == %{"type" => "ephemeral"}

      sixth_user = Enum.at(user_messages, 5)
      sixth_content = List.last(sixth_user["content"])
      assert sixth_content["cache_control"] == %{"type" => "ephemeral"}
    end

    test "count works with TTL configuration" do
      anthropic = ChatAnthropic.new!(%{cache_messages: %{enabled: true, count: 2, ttl: "1h"}})

      messages = [
        Message.new_user!("First"),
        Message.new_assistant!("Response 1"),
        Message.new_user!("Second"),
        Message.new_assistant!("Response 2"),
        Message.new_user!("Third")
      ]

      data = ChatAnthropic.for_api(anthropic, messages, [])

      # Get all user messages
      user_messages = Enum.filter(data.messages, fn msg -> msg["role"] == "user" end)
      assert length(user_messages) == 3

      # First user message should NOT have cache_control
      first_user = Enum.at(user_messages, 0)
      first_content = List.last(first_user["content"])
      refute Map.has_key?(first_content, "cache_control")

      # Last two user messages SHOULD have cache_control with TTL
      second_user = Enum.at(user_messages, 1)
      second_content = List.last(second_user["content"])
      assert second_content["cache_control"] == %{"type" => "ephemeral", "ttl" => "1h"}

      third_user = Enum.at(user_messages, 2)
      third_content = List.last(third_user["content"])
      assert third_content["cache_control"] == %{"type" => "ephemeral", "ttl" => "1h"}
    end
  end

  describe "inspect" do
    test "redacts the API key" do
      chain = ChatAnthropic.new!()

      changeset = Ecto.Changeset.cast(chain, %{api_key: "1234567890"}, [:api_key])

      refute inspect(changeset) =~ "1234567890"
      assert inspect(changeset) =~ "**redacted**"
    end
  end

  describe "live citations" do
    # Historical document with stable, unchanging facts
    @historical_document """
    The Apollo 11 mission launched on July 16, 1969, from Kennedy Space Center in Florida. \
    The crew consisted of Commander Neil Armstrong, Command Module Pilot Michael Collins, \
    and Lunar Module Pilot Edwin "Buzz" Aldrin. On July 20, 1969, Armstrong and Aldrin \
    landed the lunar module Eagle on the Moon's Sea of Tranquility. Armstrong became the \
    first human to step onto the lunar surface at 10:56 PM EDT. He famously declared, \
    "That's one small step for man, one giant leap for mankind." The crew returned safely \
    to Earth on July 24, 1969, splashing down in the Pacific Ocean.\
    """

    @tag live_call: true, live_anthropic: true
    test "parses citations from non-streaming response with plain text document" do
      chat =
        ChatAnthropic.new!(%{
          stream: false,
          model: @test_model,
          temperature: 0.0,
          max_tokens: 512
        })

      message =
        Message.new_user!([
          ContentPart.file!(@historical_document,
            media: :text,
            citations: true,
            title: "Apollo 11 Facts"
          ),
          ContentPart.text!(
            "According to the document, who was the commander of Apollo 11 and when did the mission launch? Use citations to back up your answer."
          )
        ])

      {:ok, response} = ChatAnthropic.call(chat, [message], [])

      assert %Message{role: :assistant, status: :complete} = response
      assert is_list(response.content)

      all_citations = Message.all_citations(response)
      assert length(all_citations) > 0, "Expected at least one citation in the response"

      Enum.each(all_citations, fn citation ->
        assert %Citation{} = citation
        assert citation.source.type == :document
        assert is_binary(citation.cited_text)
        assert citation.metadata["provider_type"] == "char_location"
      end)
    end

    @tag live_call: true, live_anthropic: true
    test "parses citations from streaming response with plain text document" do
      chat =
        ChatAnthropic.new!(%{
          stream: true,
          model: @test_model,
          temperature: 0.0,
          max_tokens: 512
        })

      message =
        Message.new_user!([
          ContentPart.file!(@historical_document,
            media: :text,
            citations: true,
            title: "Apollo 11 Facts"
          ),
          ContentPart.text!(
            "According to the document, when did Apollo 11 launch? Use citations to back up your answer."
          )
        ])

      {:ok, deltas} = ChatAnthropic.call(chat, [message], [])

      {:ok, %Message{} = merged} =
        deltas |> List.flatten() |> MessageDelta.merge_deltas() |> MessageDelta.to_message()

      assert merged.role == :assistant
      assert merged.status == :complete

      all_citations = Message.all_citations(merged)
      assert length(all_citations) > 0, "Expected at least one citation in the streaming response"

      Enum.each(all_citations, fn citation ->
        assert %Citation{} = citation
        assert citation.source.type == :document
        assert is_binary(citation.cited_text)
        assert citation.metadata["provider_type"] == "char_location"
      end)
    end
  end

  describe "streaming citation delta merging (captured from live API)" do
    setup do
      model = ChatAnthropic.new!(%{stream: true})
      %{model: model}
    end

    test "merges citation-first streaming sequence into message with text and citations", %{
      model: model
    } do
      # Captured from a real Anthropic streaming response with citations enabled.
      # The citation delta arrives BEFORE the text deltas for the same content block.
      processed =
        [
          %{
            "message" => %{
              "content" => [],
              "id" => "msg_live_citation_001",
              "model" => @test_model,
              "role" => "assistant",
              "stop_reason" => nil,
              "stop_sequence" => nil,
              "type" => "message",
              "usage" => %{
                "input_tokens" => 811,
                "output_tokens" => 5
              }
            },
            "type" => "message_start"
          },
          # content_block_start for cited text block
          %{
            "content_block" => %{"type" => "text", "text" => ""},
            "index" => 0,
            "type" => "content_block_start"
          },
          # Citation arrives BEFORE the text (this is how Anthropic sends it)
          %{
            "delta" => %{
              "type" => "citations_delta",
              "citation" => %{
                "type" => "char_location",
                "cited_text" =>
                  "The Apollo 11 mission launched on July 16, 1969, from Kennedy Space Center in Florida. ",
                "document_index" => 0,
                "document_title" => "Apollo 11 Facts",
                "start_char_index" => 0,
                "end_char_index" => 87
              }
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          # Text deltas arrive after the citation
          %{
            "delta" => %{"type" => "text_delta", "text" => "Apollo"},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => " 11 launched on July 16"},
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "type" => "text_delta",
              "text" => ", 1969, from Kennedy Space Center in Florida."
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{"index" => 0, "type" => "content_block_stop"},
          %{
            "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
            "type" => "message_delta",
            "usage" => %{"output_tokens" => 45}
          },
          %{"type" => "message_stop"}
        ]
        |> Enum.filter(&ChatAnthropic.relevant_event?/1)
        |> Enum.map(&ChatAnthropic.do_process_response(model, &1))

      {:ok, %Message{} = merged} =
        MessageDelta.merge_deltas(processed) |> MessageDelta.to_message()

      assert merged.role == :assistant
      assert merged.status == :complete

      # Single content block with both text and citation
      assert [%ContentPart{} = part] = merged.content

      assert part.content ==
               "Apollo 11 launched on July 16, 1969, from Kennedy Space Center in Florida."

      assert [%Citation{} = citation] = part.citations
      assert citation.cited_text =~ "Apollo 11 mission launched"
      assert citation.source.type == :document
      assert citation.source.title == "Apollo 11 Facts"
      assert citation.source.document_id == "0"
      assert citation.metadata["provider_type"] == "char_location"
      assert citation.metadata["start_char_index"] == 0
      assert citation.metadata["end_char_index"] == 87
    end

    test "merges multi-block response with cited and uncited blocks", %{model: model} do
      # Captured pattern: Anthropic splits response into separate text blocks
      # for cited vs uncited spans
      processed =
        [
          %{
            "message" => %{
              "content" => [],
              "id" => "msg_live_citation_002",
              "model" => @test_model,
              "role" => "assistant",
              "stop_reason" => nil,
              "stop_sequence" => nil,
              "type" => "message",
              "usage" => %{
                "input_tokens" => 819,
                "output_tokens" => 5
              }
            },
            "type" => "message_start"
          },
          # Block 0: cited text
          %{
            "content_block" => %{"type" => "text", "text" => ""},
            "index" => 0,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{
              "type" => "citations_delta",
              "citation" => %{
                "type" => "char_location",
                "cited_text" =>
                  "The crew consisted of Commander Neil Armstrong, Command Module Pilot Michael Collins, and Lunar Module Pilot Edwin \"Buzz\" Aldrin. ",
                "document_index" => 0,
                "document_title" => "Apollo 11 Facts",
                "start_char_index" => 87,
                "end_char_index" => 217
              }
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "type" => "text_delta",
              "text" => "The commander of Apollo 11 was Neil Armstrong"
            },
            "index" => 0,
            "type" => "content_block_delta"
          },
          %{"index" => 0, "type" => "content_block_stop"},
          # Block 1: uncited connector text
          %{
            "content_block" => %{"type" => "text", "text" => ""},
            "index" => 1,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{"type" => "text_delta", "text" => ", and "},
            "index" => 1,
            "type" => "content_block_delta"
          },
          %{"index" => 1, "type" => "content_block_stop"},
          # Block 2: another cited text
          %{
            "content_block" => %{"type" => "text", "text" => ""},
            "index" => 2,
            "type" => "content_block_start"
          },
          %{
            "delta" => %{
              "type" => "citations_delta",
              "citation" => %{
                "type" => "char_location",
                "cited_text" =>
                  "The Apollo 11 mission launched on July 16, 1969, from Kennedy Space Center in Florida. ",
                "document_index" => 0,
                "document_title" => "Apollo 11 Facts",
                "start_char_index" => 0,
                "end_char_index" => 87
              }
            },
            "index" => 2,
            "type" => "content_block_delta"
          },
          %{
            "delta" => %{
              "type" => "text_delta",
              "text" =>
                "the mission launched on July 16, 1969, from Kennedy Space Center in Florida."
            },
            "index" => 2,
            "type" => "content_block_delta"
          },
          %{"index" => 2, "type" => "content_block_stop"},
          %{
            "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
            "type" => "message_delta",
            "usage" => %{"output_tokens" => 66}
          },
          %{"type" => "message_stop"}
        ]
        |> Enum.filter(&ChatAnthropic.relevant_event?/1)
        |> Enum.map(&ChatAnthropic.do_process_response(model, &1))

      {:ok, %Message{} = merged} =
        MessageDelta.merge_deltas(processed) |> MessageDelta.to_message()

      assert merged.status == :complete
      assert [block0, block1, block2] = merged.content

      # Block 0: cited
      assert block0.content == "The commander of Apollo 11 was Neil Armstrong"
      assert [%Citation{} = c0] = block0.citations
      assert c0.cited_text =~ "Commander Neil Armstrong"

      # Block 1: uncited connector
      assert block1.content == ", and "
      assert block1.citations == []

      # Block 2: cited
      assert block2.content =~
               "the mission launched on July 16, 1969, from Kennedy Space Center in Florida."

      assert [%Citation{} = c2] = block2.citations
      assert c2.cited_text =~ "Apollo 11 mission launched"

      # Message-level helper collects all citations
      all_citations = Message.all_citations(merged)
      assert length(all_citations) == 2
    end
  end

  describe "non-streamed API error responses" do
    test "returns the API's error type and message for a 400" do
      stub(Req, :post, fn _req_struct ->
        {:ok,
         %Req.Response{
           status: 400,
           body: %{
             "type" => "error",
             "error" => %{
               "type" => "invalid_request_error",
               "message" =>
                 "messages.1.content.0: Invalid `signature` in `thinking` block. " <>
                   "The block is bound to a different conversation."
             }
           }
         }}
      end)

      model = ChatAnthropic.new!(%{stream: false, model: @test_model})

      assert {:error, %LangChainError{type: "invalid_request_error", message: message}} =
               ChatAnthropic.call(model, "prompt", [])

      assert message =~ "bound to a different conversation"
    end

    test "returns the API's error type and message for a 5xx" do
      stub(Req, :post, fn _req_struct ->
        {:ok,
         %Req.Response{
           status: 500,
           body: %{
             "type" => "error",
             "error" => %{"type" => "api_error", "message" => "Internal server error"}
           }
         }}
      end)

      model = ChatAnthropic.new!(%{stream: false, model: @test_model})

      assert {:error, %LangChainError{type: "api_error", message: "Internal server error"}} =
               ChatAnthropic.call(model, "prompt", [])
    end

    test "returns an unexpected_response error for an error status without an error body" do
      stub(Req, :post, fn _req_struct ->
        {:ok, %Req.Response{status: 502, body: "Bad Gateway"}}
      end)

      model = ChatAnthropic.new!(%{stream: false, model: @test_model})

      assert {:error, %LangChainError{type: "unexpected_response"}} =
               ChatAnthropic.call(model, "prompt", [])
    end
  end

  describe "retry_count" do
    test "defaults to 2" do
      model = ChatAnthropic.new!(%{model: @test_model})
      assert model.retry_count == 2
    end

    test "is configurable via new/1" do
      model = ChatAnthropic.new!(%{model: @test_model, retry_count: 0})
      assert model.retry_count == 0
    end

    test "retry_count controls the number of retries after the initial attempt" do
      call_count = :counters.new(1, [])

      stub(Req, :post, fn _req_struct ->
        count = :counters.get(call_count, 1) + 1
        :counters.put(call_count, 1, count)
        {:error, %Req.TransportError{reason: :closed}}
      end)

      # retry_count: 2 = 1 initial attempt + 2 retries = 3 total HTTP requests
      model = ChatAnthropic.new!(%{stream: false, model: @test_model, retry_count: 2})

      assert {:error, %LangChainError{message: "Retries exceeded. Connection failed."}} =
               ChatAnthropic.call(model, "prompt", [])

      assert :counters.get(call_count, 1) == 3
    end

    test "retry_count: 0 makes one attempt with no retries" do
      call_count = :counters.new(1, [])

      stub(Req, :post, fn _req_struct ->
        count = :counters.get(call_count, 1) + 1
        :counters.put(call_count, 1, count)
        {:error, %Req.TransportError{reason: :closed}}
      end)

      model = ChatAnthropic.new!(%{stream: false, model: @test_model, retry_count: 0})

      assert {:error, %LangChainError{message: "Retries exceeded. Connection failed."}} =
               ChatAnthropic.call(model, "prompt", [])

      # Exactly 1 HTTP request, no retries
      assert :counters.get(call_count, 1) == 1
    end
  end

  describe "retry_on_fallback?/1" do
    test "returns true for overloaded (non-streaming HTTP 529 type)" do
      assert ChatAnthropic.retry_on_fallback?(
               LangChainError.exception(type: "overloaded", message: "Overloaded")
             )
    end

    test "returns true for overloaded_error (streaming SSE event type)" do
      assert ChatAnthropic.retry_on_fallback?(
               LangChainError.exception(type: "overloaded_error", message: "Overloaded")
             )
    end

    test "returns true for rate_limited" do
      assert ChatAnthropic.retry_on_fallback?(
               LangChainError.exception(type: "rate_limited", message: "Rate limited")
             )
    end

    test "returns true for timeout" do
      assert ChatAnthropic.retry_on_fallback?(
               LangChainError.exception(type: "timeout", message: "Timed out")
             )
    end

    test "returns false for invalid_request_error" do
      refute ChatAnthropic.retry_on_fallback?(
               LangChainError.exception(type: "invalid_request_error", message: "Bad request")
             )
    end

    test "returns false for unknown error types" do
      refute ChatAnthropic.retry_on_fallback?(
               LangChainError.exception(type: "something_else", message: "Unknown")
             )
    end
  end

  describe "streamed token usage" do
    setup do
      %{model: ChatAnthropic.new!(%{stream: true})}
    end

    # The events below are transcribed from Anthropic's streaming documentation.
    # A stream reports usage twice: `message_start` opens the message and
    # `message_delta` closes it with the totals for the whole message, repeating
    # the input classes rather than adding to them.
    defp stream_to_message(model, events) do
      {:ok, %Message{} = message} =
        events
        |> Enum.filter(&ChatAnthropic.relevant_event?/1)
        |> Enum.map(&ChatAnthropic.do_process_response(model, &1))
        |> MessageDelta.merge_deltas()
        |> MessageDelta.to_message()

      message
    end

    defp message_start_event(usage) do
      %{
        "type" => "message_start",
        "message" => %{
          "id" => "msg_01G",
          "type" => "message",
          "role" => "assistant",
          "model" => "claude-3-7-sonnet-20250219",
          "content" => [],
          "stop_reason" => nil,
          "stop_sequence" => nil,
          "usage" => usage
        }
      }
    end

    defp text_events do
      [
        %{
          "type" => "content_block_start",
          "index" => 0,
          "content_block" => %{"type" => "text", "text" => ""}
        },
        %{
          "type" => "content_block_delta",
          "index" => 0,
          "delta" => %{"type" => "text_delta", "text" => "Hello"}
        },
        %{"type" => "content_block_stop", "index" => 0}
      ]
    end

    defp message_delta_event(usage) do
      %{
        "type" => "message_delta",
        "delta" => %{"stop_reason" => "end_turn", "stop_sequence" => nil},
        "usage" => usage
      }
    end

    test "the closing total is the message's usage, not a sum", %{model: model} do
      message =
        stream_to_message(
          model,
          [
            message_start_event(%{
              "input_tokens" => 2679,
              "cache_creation_input_tokens" => 0,
              "cache_read_input_tokens" => 0,
              "output_tokens" => 3
            })
          ] ++
            text_events() ++
            [
              message_delta_event(%{
                "input_tokens" => 10_682,
                "cache_creation_input_tokens" => 0,
                "cache_read_input_tokens" => 0,
                "output_tokens" => 510,
                "server_tool_use" => %{"web_search_requests" => 1}
              })
            ]
        )

      usage = TokenUsage.get(message)

      assert usage.input == 10_682
      assert usage.output == 510
      assert usage.raw["input_tokens"] == 10_682
      assert usage.raw["server_tool_use"] == %{"web_search_requests" => 1}
    end

    test "cache classes are reported once, not doubled", %{model: model} do
      message =
        stream_to_message(
          model,
          [
            message_start_event(%{
              "input_tokens" => 10,
              "cache_creation_input_tokens" => 31_350,
              "cache_read_input_tokens" => 0,
              "output_tokens" => 1
            })
          ] ++
            text_events() ++
            [
              message_delta_event(%{
                "input_tokens" => 10,
                "cache_creation_input_tokens" => 31_350,
                "cache_read_input_tokens" => 0,
                "output_tokens" => 93
              })
            ]
        )

      usage = TokenUsage.get(message)

      assert usage.input == 10
      assert usage.output == 93
      assert usage.raw["cache_creation_input_tokens"] == 31_350
      assert usage.raw["cache_read_input_tokens"] == 0
    end

    test "a closing total that omits the input classes keeps the opening ones", %{model: model} do
      # Anthropic's documentation also shows `message_delta` carrying only
      # `output_tokens`. Nothing is added, but nothing is lost either.
      message =
        stream_to_message(
          model,
          [
            message_start_event(%{
              "input_tokens" => 25,
              "cache_creation_input_tokens" => 4096,
              "cache_read_input_tokens" => 128,
              "output_tokens" => 1
            })
          ] ++ text_events() ++ [message_delta_event(%{"output_tokens" => 15})]
        )

      usage = TokenUsage.get(message)

      assert usage.input == 25
      assert usage.output == 15
      assert usage.raw["cache_creation_input_tokens"] == 4096
      assert usage.raw["cache_read_input_tokens"] == 128
    end

    test "no input class exceeds the largest single event reporting it", %{model: model} do
      start_usage = %{
        "input_tokens" => 10,
        "cache_creation_input_tokens" => 31_350,
        "cache_read_input_tokens" => 7,
        "output_tokens" => 1
      }

      delta_usage = %{
        "input_tokens" => 10,
        "cache_creation_input_tokens" => 31_350,
        "cache_read_input_tokens" => 7,
        "output_tokens" => 93
      }

      message =
        stream_to_message(
          model,
          [message_start_event(start_usage)] ++
            text_events() ++ [message_delta_event(delta_usage)]
        )

      usage = TokenUsage.get(message)

      for key <- ["input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"] do
        largest_reported = max(start_usage[key], delta_usage[key])

        assert usage.raw[key] <= largest_reported,
               "#{key} accumulated to #{usage.raw[key]}, above the largest single reading of #{largest_reported}"
      end

      assert usage.input <= max(start_usage["input_tokens"], delta_usage["input_tokens"])
    end
  end

  describe "progress updates (thinking display: \"updates\")" do
    defp updates_model do
      ChatAnthropic.new!(%{
        thinking: %{type: "enabled", budget_tokens: 2000, display: "updates"}
      })
    end

    defp thinking_response(blocks) do
      %{
        "id" => "msg_progress",
        "type" => "message",
        "role" => "assistant",
        "content" => blocks,
        "model" => "claude-haiku-4-5",
        "stop_reason" => "tool_use",
        "stop_details" => nil,
        "usage" => %{"input_tokens" => 10, "output_tokens" => 5}
      }
    end

    test "marks a non-empty thinking block as narration" do
      response =
        thinking_response([
          %{"type" => "thinking", "thinking" => "Checking the logs next.", "signature" => "SIG"}
        ])

      assert %Message{content: [part]} =
               ChatAnthropic.do_process_response(updates_model(), response)

      assert part.type == :thinking
      assert ContentPart.utterance(part) == "narration"
    end

    test "leaves a thinking block unmarked under the default display" do
      response =
        thinking_response([
          %{"type" => "thinking", "thinking" => "Reasoning about this.", "signature" => "SIG"}
        ])

      model = ChatAnthropic.new!(%{thinking: %{type: "enabled", budget_tokens: 2000}})

      assert %Message{content: [part]} = ChatAnthropic.do_process_response(model, response)
      assert ContentPart.utterance(part) == nil
    end

    test "leaves a thinking block unmarked under display summarized" do
      response =
        thinking_response([
          %{"type" => "thinking", "thinking" => "A summary.", "signature" => "SIG"}
        ])

      model =
        ChatAnthropic.new!(%{
          thinking: %{type: "enabled", budget_tokens: 2000, display: "summarized"}
        })

      assert %Message{content: [part]} = ChatAnthropic.do_process_response(model, response)
      assert ContentPart.utterance(part) == nil
    end

    test "reads display from a string-keyed thinking map" do
      response =
        thinking_response([
          %{"type" => "thinking", "thinking" => "On it.", "signature" => "SIG"}
        ])

      model =
        ChatAnthropic.new!(%{
          thinking: %{"type" => "enabled", "budget_tokens" => 2000, "display" => "updates"}
        })

      assert %Message{content: [part]} = ChatAnthropic.do_process_response(model, response)
      assert ContentPart.utterance(part) == "narration"
    end

    test "leaves an empty thinking block unmarked" do
      response =
        thinking_response([%{"type" => "thinking", "thinking" => "", "signature" => "SIG"}])

      assert %Message{content: [part]} =
               ChatAnthropic.do_process_response(updates_model(), response)

      assert ContentPart.utterance(part) == nil
    end

    test "leaves text parts unmarked" do
      response =
        thinking_response([
          %{"type" => "thinking", "thinking" => "Looking it up.", "signature" => "SIG"},
          %{"type" => "text", "text" => "Here is the answer."}
        ])

      assert %Message{content: [thinking, text]} =
               ChatAnthropic.do_process_response(updates_model(), response)

      assert ContentPart.utterance(thinking) == "narration"
      assert ContentPart.utterance(text) == nil
    end

    test "a message with a narration thinking part and a tool call is still a tool call" do
      response =
        thinking_response([
          %{"type" => "thinking", "thinking" => "Calling the tool.", "signature" => "SIG"},
          %{
            "type" => "tool_use",
            "id" => "toolu_1",
            "name" => "get_weather",
            "input" => %{"city" => "Paris"}
          }
        ])

      message = ChatAnthropic.do_process_response(updates_model(), response)

      assert Message.is_tool_call?(message)
      refute Message.narration?(message)
    end

    test "a message whose only content is a narration thinking part is not narration" do
      response =
        thinking_response([
          %{"type" => "thinking", "thinking" => "Thinking out loud.", "signature" => "SIG"}
        ])

      message = ChatAnthropic.do_process_response(updates_model(), response)

      # narration? reads text parts. A progress update is a rendering signal,
      # so it never decides whether the turn is over.
      refute Message.narration?(message)
    end

    test "marks a streamed thinking block from its opening event" do
      delta =
        ChatAnthropic.do_process_response(updates_model(), %{
          "type" => "content_block_start",
          "index" => 0,
          "content_block" => %{
            "type" => "thinking",
            "thinking" => "Starting the search.",
            "signature" => ""
          }
        })

      assert %MessageDelta{content: part} = delta
      assert ContentPart.utterance(part) == "narration"
    end

    test "marks streamed thinking deltas and merges to one marker" do
      model = updates_model()

      deltas =
        for text <- ["Checking ", "the logs."] do
          ChatAnthropic.do_process_response(model, %{
            "type" => "content_block_delta",
            "index" => 0,
            "delta" => %{"type" => "thinking_delta", "thinking" => text}
          })
        end

      merged = MessageDelta.merge_deltas(deltas)

      assert [part] = merged.merged_content
      assert part.content == "Checking the logs."
      assert ContentPart.utterance(part) == "narration"
    end

    test "leaves streamed thinking deltas unmarked under the default display" do
      model = ChatAnthropic.new!(%{thinking: %{type: "enabled", budget_tokens: 2000}})

      delta =
        ChatAnthropic.do_process_response(model, %{
          "type" => "content_block_delta",
          "index" => 0,
          "delta" => %{"type" => "thinking_delta", "thinking" => "Reasoning."}
        })

      assert %MessageDelta{content: part} = delta
      assert ContentPart.utterance(part) == nil
    end

    test "a model with no thinking config marks nothing" do
      response =
        thinking_response([
          %{"type" => "thinking", "thinking" => "Hmm.", "signature" => "SIG"}
        ])

      model = ChatAnthropic.new!(%{})

      assert %Message{content: [part]} = ChatAnthropic.do_process_response(model, response)
      assert ContentPart.utterance(part) == nil
    end
  end
end
