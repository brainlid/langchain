defmodule LangChain.Chains.LLMChainTest do
  use LangChain.BaseCase
  use Mimic

  doctest LangChain.Chains.LLMChain

  import LangChain.Fixtures
  alias LangChain.ChatModels.ChatOpenAI
  alias LangChain.ChatModels.ChatAnthropic
  alias LangChain.Chains.LLMChain
  alias LangChain.PromptTemplate
  alias LangChain.Function
  alias LangChain.TokenUsage
  alias LangChain.Message
  alias LangChain.Message.ContentPart
  alias LangChain.Message.ToolCall
  alias LangChain.Message.ToolResult
  alias LangChain.MessageDelta
  alias LangChain.LangChainError
  alias LangChain.MessageProcessors.JsonProcessor
  alias LangChain.Utils

  @anthropic_test_model "claude-3-opus-20240229"

  setup do
    {:ok, chat} = ChatOpenAI.new(%{temperature: 0})

    chain = LLMChain.new!(%{llm: chat})

    hello_world =
      Function.new!(%{
        name: "hello_world",
        description: "Responds with a greeting.",
        function: fn _args, _context -> "Hello world!" end
      })

    greet =
      Function.new!(%{
        name: "greet",
        description: "Greet a person.",
        function: fn %{"name" => name}, _context -> "Hi #{name}!" end
      })

    sync =
      Function.new!(%{
        name: "do_thing",
        description: "Do something by only synchronously.",
        function: fn _args, _context -> "Did something." end,
        async: false
      })

    fail_func =
      Function.new!(%{
        name: "fail_func",
        description: "Return a function failure response.",
        function: fn _args, _context ->
          {:error, "Not what I wanted"}
        end
      })

    get_date =
      Function.new!(%{
        name: "get_date",
        description: "Returns the date as YYYY-MM-DD",
        function: fn _args, _context ->
          # return as a formatted string and the date struct
          date = Date.new!(2024, 11, 1)

          # Format the date as YYYY-MM-DD
          formatted_date = Calendar.strftime(date, "%Y-%m-%d")

          {:ok, formatted_date, date}
        end
      })

    # on setup, delete the Process dictionary key for each test run
    Process.delete(:test_func_failed_once)

    fail_once =
      Function.new!(%{
        name: "fail_once",
        description: "Return a function that fails once and succeeds on the second request.",
        # make it `async: false` so the test process remains the same and our
        # process dictionary hack will work.
        async: false,
        function: fn _args, _context ->
          # uses the process dictionary to store the test state
          #
          # if we haven't failed once yet, do that. After failing once, the
          # state is changed and it will pass the next time.
          if false == Process.get(:test_func_failed_once, false) do
            Process.put(:test_func_failed_once, true)
            {:error, "Not what I wanted"}
          else
            # already failed once, return a success
            {:ok, "It worked this time"}
          end
        end
      })

    %{
      chat: chat,
      chain: chain,
      hello_world: hello_world,
      greet: greet,
      sync: sync,
      fail_func: fail_func,
      fail_once: fail_once,
      get_date: get_date
    }
  end

  def fake_success_processor(%LLMChain{} = _chain, %Message{} = message) do
    {:cont, %Message{message | processed_content: message.processed_content <> " *"}}
  end

  def fake_fail_processor(%LLMChain{} = _chain, %Message{} = _message) do
    {:halt, Message.new_user!("ERROR: I reject your message!")}
  end

  def fake_raise_processor(%LLMChain{} = _chain, %Message{} = _message) do
    raise RuntimeError, "BOOM! Processor exploded"
  end

  describe "new/1" do
    test "works with minimal setup", %{chat: chat} do
      assert {:ok, %LLMChain{} = chain} = LLMChain.new(%{llm: chat})

      assert chain.llm == chat
    end

    test "accepts and includes tools to list and map", %{chat: chat, hello_world: hello_world} do
      assert {:ok, %LLMChain{} = chain} =
               LLMChain.new(%{
                 prompt: "Execute the hello_world tool",
                 llm: chat,
                 tools: [hello_world]
               })

      assert chain.llm == chat
      # include them in the list
      assert chain.tools == [hello_world]
      # tools get mapped to a dictionary by name
      assert chain._tool_map == %{"hello_world" => hello_world}
    end

    test "requires `llm`" do
      assert {:error, changeset} = LLMChain.new(%{llm: nil})
      assert {"can't be blank", _} = changeset.errors[:llm]
    end
  end

  describe "new!/1" do
    test "works with minimal setup", %{chat: chat} do
      assert %LLMChain{} = chain = LLMChain.new!(%{llm: chat})
      assert chain.llm == chat
    end

    test "requires `llm`" do
      assert_raise LangChainError, "llm: can't be blank", fn ->
        LLMChain.new!(%{llm: nil})
      end
    end
  end

  describe "add_tools/2" do
    test "adds a list of tools to the LLM list and map", %{chat: chat, hello_world: hello_world} do
      assert {:ok, %LLMChain{} = chain} =
               LLMChain.new(%{prompt: "Execute the hello_world tool", llm: chat})

      assert chain.tools == []

      # test adding when empty
      updated_chain = LLMChain.add_tools(chain, [hello_world])
      # includes tool in the list and map
      assert updated_chain.tools == [hello_world]
      assert updated_chain._tool_map == %{"hello_world" => hello_world}

      # test adding more when not empty
      {:ok, howdy_fn} =
        Function.new(%{
          name: "howdy",
          description: "Say howdy.",
          function: fn _args, _context -> "HOWDY!!" end
        })

      updated_chain2 = LLMChain.add_tools(updated_chain, [howdy_fn])
      # includes function in the list and map
      assert updated_chain2.tools == [hello_world, howdy_fn]
      assert updated_chain2._tool_map == %{"hello_world" => hello_world, "howdy" => howdy_fn}
    end
  end

  describe "message_processors/2" do
    test "assigns processor list to the struct", %{chain: chain} do
      assert chain.message_processors == []

      processors = [JsonProcessor.new!()]
      updated_chain = LLMChain.message_processors(chain, processors)
      assert updated_chain.message_processors == processors
    end
  end

  describe "cancelled_delta/1" do
    test "does nothing when no delta is present" do
      model = ChatOpenAI.new!(%{temperature: 1, stream: true})

      # We can construct an LLMChain from a PromptTemplate and an LLM.
      chain = LLMChain.new!(%{llm: model, verbose: false})
      assert chain.delta == nil

      new_chain = LLMChain.cancel_delta(chain, :cancelled)
      assert new_chain == chain
    end

    test "remove delta and adds cancelled message" do
      model = ChatOpenAI.new!(%{temperature: 1, stream: true})

      # Cancelling happens partway through a stream, so build the chain up to
      # the point a live delta is on it.
      updated_chain =
        %{llm: model, verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_message(
          Message.new_user!("What is a good name for a company that makes colorful socks?")
        )
        |> LLMChain.merge_delta(
          MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete})
        )
        |> LLMChain.merge_delta(MessageDelta.new!(%{content: "Sock", status: :incomplete}))

      assert %MessageDelta{} = updated_chain.delta
      new_chain = LLMChain.cancel_delta(updated_chain, :cancelled)
      assert new_chain.delta == nil

      content = [ContentPart.text!("Sock")]

      assert %Message{
               role: :assistant,
               content: ^content,
               status: :cancelled
             } =
               new_chain.last_message
    end

    test "cancel_delta/3 stores error in message metadata" do
      model = ChatOpenAI.new!(%{temperature: 1, stream: true})
      chain = LLMChain.new!(%{llm: model, verbose: false})

      error =
        LangChainError.exception(
          type: "content_filter",
          message: "Response blocked by safety filter"
        )

      chain_with_delta =
        chain
        |> LLMChain.merge_delta(
          MessageDelta.new!(%{role: :assistant, content: "Partial content"})
        )

      new_chain = LLMChain.cancel_delta(chain_with_delta, :cancelled, error)
      assert new_chain.delta == nil

      assert %Message{status: :cancelled, metadata: metadata} = new_chain.last_message
      assert %LangChainError{type: "content_filter"} = metadata.streaming_error
      assert metadata.streaming_error.message == "Response blocked by safety filter"
    end

    test "cancel_delta/3 with nil error does not set streaming_error in metadata" do
      model = ChatOpenAI.new!(%{temperature: 1, stream: true})
      chain = LLMChain.new!(%{llm: model, verbose: false})

      chain_with_delta =
        chain
        |> LLMChain.merge_delta(MessageDelta.new!(%{role: :assistant, content: "Some text"}))

      new_chain = LLMChain.cancel_delta(chain_with_delta, :cancelled, nil)
      assert new_chain.delta == nil

      msg = new_chain.last_message
      assert msg.status == :cancelled
      refute match?(%{streaming_error: _}, msg.metadata || %{})
    end

    test "cancel_delta/3 does nothing when no delta is present" do
      model = ChatOpenAI.new!(%{temperature: 1, stream: true})
      chain = LLMChain.new!(%{llm: model, verbose: false})
      assert chain.delta == nil

      error = LangChainError.exception(message: "Some error")
      new_chain = LLMChain.cancel_delta(chain, :cancelled, error)
      assert new_chain == chain
    end

    test "cancel_delta/3 with empty delta converts to cancelled message" do
      model = ChatOpenAI.new!(%{temperature: 1, stream: true})
      chain = LLMChain.new!(%{llm: model, verbose: false})

      # Create a delta with no content and no tool_calls
      %LLMChain{} =
        chain_with_empty_delta =
        chain
        |> LLMChain.merge_delta(
          MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete})
        )

      # Force it to :complete so cancel_delta attempts conversion
      %MessageDelta{} = delta = chain_with_empty_delta.delta
      empty_delta = %MessageDelta{delta | status: :complete}
      chain_with_empty_delta = %LLMChain{chain_with_empty_delta | delta: empty_delta}

      error = LangChainError.exception(type: "overloaded", message: "Server overloaded")

      # Empty deltas now convert successfully, so cancel_delta produces a
      # cancelled message rather than an error tuple
      result = LLMChain.cancel_delta(chain_with_empty_delta, :cancelled, error)
      assert %LLMChain{} = result
      assert result.delta == nil
      assert [%LangChain.Message{status: :cancelled}] = result.messages
    end
  end

  describe "JS inspired test" do
    @tag live_call: true, live_open_ai: true
    test "live POST usage with LLM" do
      # https://js.langchain.com/docs/modules/chains/llm_chain

      handler = %{
        on_llm_new_delta: fn %LLMChain{} = _chain, deltas ->
          send(self(), {:test_stream_deltas, deltas})
        end,
        on_message_processed: fn _chain, message ->
          send(self(), {:test_stream_message, message})
        end
      }

      prompt =
        PromptTemplate.from_template!(
          "Suggest one good name for a company that makes <%= @product %>?"
        )

      # We can construct an LLMChain from a PromptTemplate and an LLM.
      model = ChatOpenAI.new!(%{temperature: 1, seed: 0, stream: false})

      {:ok, updated_chain} =
        %{llm: model}
        |> LLMChain.new!()
        |> LLMChain.add_callback(handler)
        |> LLMChain.apply_prompt_templates([prompt], %{product: "colorful socks"})
        |> LLMChain.run()

      assert %Message{role: :assistant} = updated_chain.last_message

      assert_received {:on_message_processed, message}
      assert %Message{role: :assistant} = message
      # the final returned message should match the callback message
      assert message == updated_chain.last_message
      # we should have received the final combined message
      refute_received {:test_stream_message, _delta}
    end

    @tag live_call: true, live_open_ai: true
    test "live STREAM usage with LLM" do
      # https://js.langchain.com/docs/modules/chains/llm_chain

      prompt =
        PromptTemplate.from_template!(
          "Suggest one good name for a company that makes <%= @product %>?"
        )

      handler = %{
        on_llm_new_delta: fn %LLMChain{} = _chain, deltas ->
          send(self(), {:test_stream_deltas, deltas})
        end,
        on_message_processed: fn _chain, message ->
          send(self(), {:test_stream_message, message})
        end
      }

      model =
        ChatOpenAI.new!(%{
          temperature: 1,
          seed: 0,
          stream: true,
          stream_options: %{include_usage: true}
        })

      # model = ChatAnthropic.new!(%{temperature: 1, seed: 0, stream: true, verbose_api: true})

      # We can construct an LLMChain from a PromptTemplate and an LLM.
      {:ok, updated_chain} =
        %{llm: model, verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_callback(handler)
        |> LLMChain.apply_prompt_templates([prompt], %{product: "colorful socks"})
        |> LLMChain.run()

      assert %Message{role: :assistant} = updated_chain.last_message

      # we should have received at least one callback message delta
      assert_received {:test_stream_deltas, deltas}
      assert %MessageDelta{role: :assistant, status: :incomplete} = List.first(deltas)

      # we should have received the final combined message
      assert_received {:test_stream_message, message}
      assert %Message{role: :assistant} = message
      # the final returned message should match the callback message
      assert message.content == updated_chain.last_message.content
    end

    test "non-live not-streamed usage test" do
      # https://js.langchain.com/docs/modules/chains/llm_chain

      prompt =
        PromptTemplate.from_template!(
          "What is a good name for a company that makes <%= @product %>?"
        )

      # Made NOT LIVE here
      fake_message = Message.new!(%{role: :assistant, content: "Socktastic!", status: :complete})

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, [fake_message]}
      end)

      # We can construct an LLMChain from a PromptTemplate and an LLM.
      {:ok, %LLMChain{} = updated_chain} =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.apply_prompt_templates([prompt], %{product: "colorful socks"})
        # The result is an updated LLMChain with a last_message set, also the received message is returned
        |> LLMChain.run()

      assert updated_chain.needs_response == false
      assert updated_chain.last_message == fake_message
    end

    test "non-live STREAM usage test" do
      # testing that a set of deltas can be processed, they fire events, and the
      # full message processed event fires from the chain.

      # https://js.langchain.com/docs/modules/chains/llm_chain

      prompt =
        PromptTemplate.from_template!(
          "Suggest one good name for a company that makes <%= @product %>?"
        )

      llm_handler = %{
        on_llm_new_delta: fn _model, %MessageDelta{} = delta ->
          send(self(), {:fake_stream_deltas, delta})
        end
      }

      chain_handler = %{
        on_message_processed: fn _model, %Message{} = fake_full_message ->
          send(self(), {:fake_full_message, fake_full_message})
        end
      }

      model = ChatOpenAI.new!(%{temperature: 1, stream: true, callbacks: [llm_handler]})

      # Made NOT LIVE here
      fake_messages = [
        [MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete})],
        [MessageDelta.new!(%{content: "Socktastic!", status: :incomplete})],
        [MessageDelta.new!(%{content: nil, status: :complete})]
      ]

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      # We can construct an LLMChain from a PromptTemplate and an LLM.
      {:ok, updated_chain} =
        %{llm: model, verbose: false, callbacks: [chain_handler]}
        |> LLMChain.new!()
        |> LLMChain.apply_prompt_templates([prompt], %{product: "colorful socks"})
        |> LLMChain.run()

      content = [ContentPart.text!("Socktastic!")]

      assert %Message{role: :assistant, content: ^content, status: :complete} =
               updated_chain.last_message

      # we should have received a message for the completed, combined message
      assert_received {:fake_full_message, message}
      assert %Message{role: :assistant, content: ^content} = message
    end
  end

  describe "merge_delta/2" do
    setup do
      # https://js.langchain.com/docs/modules/chains/llm_chain#usage-with-chat-models
      {:ok, chat} = ChatOpenAI.new()
      {:ok, chain} = LLMChain.new(%{prompt: [], llm: chat, verbose: false})

      %{chain: chain}
    end

    test "when the first delta, assigns it to `delta`", %{chain: chain} do
      delta = MessageDelta.new!(%{role: :assistant, content: ContentPart.text!("Greetings from")})

      assert chain.delta == nil
      updated_chain = LLMChain.merge_delta(chain, delta)
      assert updated_chain.delta.merged_content == [ContentPart.text!("Greetings from")]
      assert updated_chain.delta.content == nil
      assert updated_chain.delta.role == :assistant
      assert updated_chain.delta.status == :incomplete
    end

    test "merges to existing delta and returns merged on struct", %{chain: chain} do
      updated_chain =
        chain
        |> LLMChain.merge_delta(
          MessageDelta.new!(%{role: :assistant, content: ContentPart.text!("Greetings from ")})
        )
        |> LLMChain.merge_delta(MessageDelta.new!(%{content: ContentPart.text!("your ")}))

      assert updated_chain.delta.merged_content == [ContentPart.text!("Greetings from your ")]
    end

    test "applies a token usage struct to the chain", %{chain: chain} do
      assert chain.messages == []

      updated_chain =
        chain
        |> LLMChain.merge_delta(
          MessageDelta.new!(%{role: :assistant, content: "Greetings from "})
        )
        |> LLMChain.merge_delta(MessageDelta.new!(%{content: "your "}))
        |> LLMChain.merge_delta(MessageDelta.new!(%{content: "favorite "}))
        |> LLMChain.merge_delta(TokenUsage.new!(%{input: 10, output: 5}))

      assert %MessageDelta{
               role: :assistant,
               status: :incomplete,
               content: nil,
               merged_content: [
                 %ContentPart{
                   type: :text,
                   content: "Greetings from your favorite ",
                   options: []
                 }
               ],
               tool_calls: nil,
               metadata: %{usage: %TokenUsage{input: 10, output: 5, raw: %{}}}
             } = updated_chain.delta
    end

    test "applies list of deltas for tool_call with arguments", %{chain: chain} do
      deltas = deltas_for_tool_call("calculator")

      updated_chain =
        Enum.reduce(deltas, chain, fn delta, acc ->
          # apply each successive delta to the chain
          LLMChain.merge_delta(acc, delta)
        end)

      assert %MessageDelta{
               role: :assistant,
               content: nil,
               index: 0,
               status: :complete,
               metadata: nil,
               tool_calls: [
                 %ToolCall{
                   status: :incomplete,
                   type: :function,
                   call_id: "call_IBDsG5rtgR9rt1CNrWkPMvXG",
                   name: "calculator",
                   arguments: "{\n \"expression\": \"100 + 300 - 200\"}",
                   index: 0
                 }
               ],
               merged_content: []
             } = updated_chain.delta
    end

    test "ends the current delta as a stream error when overloaded", %{chain: chain} do
      assert chain.messages == []

      error = LangChainError.exception(type: "overloaded", message: "Overloaded")

      updated_chain =
        chain
        |> LLMChain.merge_delta(
          MessageDelta.new!(%{role: :assistant, content: "Greetings from "})
        )
        |> LLMChain.merge_delta(MessageDelta.new!(%{content: "your "}))
        |> LLMChain.merge_delta(MessageDelta.new!(%{content: "favorite "}))
        |> LLMChain.merge_delta({:error, error})

      # the delta is complete and removed from the chain
      assert updated_chain.delta == nil
      # the delta is converted to a message and applied to the messages
      assert [%Message{} = new_message] = updated_chain.messages
      assert new_message.role == :assistant
      assert new_message.content == [ContentPart.text!("Greetings from your favorite ")]
      assert new_message.status == :stream_error
      # the error is stored in metadata
      assert new_message.metadata.streaming_error == error
    end

    test "ends the current delta as a stream error on a generic streaming error", %{chain: chain} do
      error =
        LangChainError.exception(
          type: "invalid_request_error",
          message: "Output blocked by content filtering policy"
        )

      updated_chain =
        chain
        |> LLMChain.merge_delta(MessageDelta.new!(%{role: :assistant, content: "Some partial "}))
        |> LLMChain.merge_delta(MessageDelta.new!(%{content: "response"}))
        |> LLMChain.merge_delta({:error, error})

      assert updated_chain.delta == nil
      assert [%Message{} = msg] = updated_chain.messages
      assert msg.role == :assistant
      assert msg.content == [ContentPart.text!("Some partial response")]
      assert msg.status == :stream_error
      assert msg.metadata.streaming_error == error
    end
  end

  describe "delta_to_message_when_complete/1" do
    setup do
      %{chain: LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: true})})}
    end

    test "converts a content filtered delta and keeps the partial content", %{chain: chain} do
      # A provider that stops a response with its content filter still ends the
      # stream. Treating the delta as unfinished would leave it hanging on the
      # chain and the caller waiting on a message that never arrives.
      updated_chain =
        chain
        |> LLMChain.merge_delta(MessageDelta.new!(%{role: :assistant, content: "Some partial "}))
        |> LLMChain.merge_delta(MessageDelta.new!(%{content: "resp", status: :content_filtered}))

      assert {:ok, %LLMChain{} = result} = LLMChain.delta_to_message_when_complete(updated_chain)
      assert result.delta == nil
      assert [%Message{} = msg] = result.messages
      assert msg.status == :content_filtered
      assert msg.content == [ContentPart.text!("Some partial resp")]
    end

    test "leaves an incomplete delta on the chain", %{chain: chain} do
      updated_chain =
        LLMChain.merge_delta(chain, MessageDelta.new!(%{role: :assistant, content: "Still "}))

      assert {:ok, %LLMChain{} = result} = LLMChain.delta_to_message_when_complete(updated_chain)
      assert %MessageDelta{status: :incomplete} = result.delta
      assert result.messages == []
    end
  end

  describe "apply_deltas/2" do
    test "applies list of deltas" do
      deltas = [
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :assistant,
            tool_calls: [
              %LangChain.Message.ToolCall{
                status: :incomplete,
                type: :function,
                call_id: "call_abc123",
                name: "find_by_code",
                arguments: nil,
                index: 0
              }
            ]
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :unknown,
            tool_calls: [
              %LangChain.Message.ToolCall{
                status: :incomplete,
                type: :function,
                call_id: nil,
                name: nil,
                arguments: "{\"",
                index: 0
              }
            ]
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :unknown,
            tool_calls: [
              %LangChain.Message.ToolCall{
                status: :incomplete,
                type: :function,
                call_id: nil,
                name: nil,
                arguments: "code",
                index: 0
              }
            ]
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :unknown,
            tool_calls: [
              %LangChain.Message.ToolCall{
                status: :incomplete,
                type: :function,
                call_id: nil,
                name: nil,
                arguments: "\":\"",
                index: 0
              }
            ]
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :unknown,
            tool_calls: [
              %LangChain.Message.ToolCall{
                status: :incomplete,
                type: :function,
                call_id: nil,
                name: nil,
                arguments: "don",
                index: 0
              }
            ]
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :unknown,
            tool_calls: [
              %LangChain.Message.ToolCall{
                status: :incomplete,
                type: :function,
                call_id: nil,
                name: nil,
                arguments: "ate",
                index: 0
              }
            ]
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :unknown,
            tool_calls: [
              %LangChain.Message.ToolCall{
                status: :incomplete,
                type: :function,
                call_id: nil,
                name: nil,
                arguments: "\"}",
                index: 0
              }
            ]
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :complete,
            index: 0,
            role: :unknown,
            tool_calls: nil
          }
        ],
        %LangChain.TokenUsage{
          input: 15,
          output: 4,
          raw: %{
            "completion_tokens" => 4,
            "completion_tokens_details" => %{
              "accepted_prediction_tokens" => 0,
              "audio_tokens" => 0,
              "reasoning_tokens" => 0,
              "rejected_prediction_tokens" => 0
            },
            "prompt_tokens" => 15,
            "prompt_tokens_details" => %{"audio_tokens" => 0, "cached_tokens" => 0},
            "total_tokens" => 19
          }
        }
      ]

      chain = LLMChain.new!(%{llm: ChatOpenAI.new!()})
      {:ok, updated_chain} = LLMChain.apply_deltas(chain, deltas)

      assert updated_chain.delta == nil
      %Message{} = last = updated_chain.last_message
      assert last.role == :assistant
      [%ToolCall{} = tool_call] = last.tool_calls
      assert tool_call.name == "find_by_code"
      assert tool_call.arguments == %{"code" => "donate"}
      assert updated_chain.messages == [last]
      assert %TokenUsage{input: 15, output: 4, raw: %{}} = last.metadata.usage
    end

    test "empty assistant message converts successfully" do
      # LLMs can return empty assistant messages (e.g., after processing tool
      # results with nothing more to say). These are valid and should produce
      # an empty Message rather than an error.
      empty_deltas = [
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :assistant,
            tool_calls: nil
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :complete,
            index: 0,
            role: :unknown,
            tool_calls: nil
          }
        ]
      ]

      chain = LLMChain.new!(%{llm: ChatOpenAI.new!()})

      {:ok, updated_chain} = LLMChain.apply_deltas(chain, empty_deltas)

      assert updated_chain.delta == nil
      assert updated_chain.last_message.role == :assistant
      assert updated_chain.last_message.status == :complete
      assert updated_chain.last_message.content == []
      assert updated_chain.last_message.tool_calls == []
      assert updated_chain.needs_response == false
    end

    test "empty assistant message followed by valid deltas processes correctly" do
      chain = LLMChain.new!(%{llm: ChatOpenAI.new!()})

      # First, apply empty deltas - these now succeed as empty messages
      empty_deltas = [
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :assistant,
            tool_calls: nil
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :complete,
            index: 0,
            role: :unknown,
            tool_calls: nil
          }
        ]
      ]

      {:ok, chain_after_empty} = LLMChain.apply_deltas(chain, empty_deltas)
      assert chain_after_empty.delta == nil

      # Now apply valid deltas - they should work correctly
      valid_deltas = [
        [
          %LangChain.MessageDelta{
            content: "Hello",
            status: :incomplete,
            index: 0,
            role: :assistant,
            tool_calls: nil
          }
        ],
        [
          %LangChain.MessageDelta{
            content: " world!",
            status: :complete,
            index: 0,
            role: :unknown,
            tool_calls: nil
          }
        ]
      ]

      {:ok, final_chain} = LLMChain.apply_deltas(chain_after_empty, valid_deltas)

      assert final_chain.delta == nil
      assert final_chain.last_message.role == :assistant

      content_text =
        LangChain.Message.ContentPart.parts_to_string(final_chain.last_message.content)

      assert content_text == "Hello world!"
    end

    test "merges empty end-of-turn response with usage metadata" do
      # Simulates the Anthropic scenario: after processing tool results, the
      # model responds with only a message_delta containing stop_reason and
      # usage info but no content or tool calls.
      empty_deltas_with_usage = [
        [
          %LangChain.MessageDelta{
            content: [],
            merged_content: [],
            status: :incomplete,
            index: nil,
            role: :assistant,
            tool_calls: nil,
            metadata: %{
              usage: %LangChain.TokenUsage{
                input: 1,
                output: 2,
                raw: %{
                  "cache_creation_input_tokens" => 221,
                  "cache_read_input_tokens" => 18890,
                  "input_tokens" => 1,
                  "output_tokens" => 2
                }
              }
            }
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :complete,
            role: :assistant,
            tool_calls: nil,
            metadata: %{
              usage: %LangChain.TokenUsage{
                input: 2,
                output: 4,
                raw: %{
                  "cache_creation_input_tokens" => 442,
                  "cache_read_input_tokens" => 37780,
                  "input_tokens" => 2,
                  "output_tokens" => 4
                }
              }
            }
          }
        ]
      ]

      chain = LLMChain.new!(%{llm: ChatOpenAI.new!()})
      {:ok, updated_chain} = LLMChain.apply_deltas(chain, empty_deltas_with_usage)

      assert updated_chain.delta == nil
      assert updated_chain.last_message.role == :assistant
      assert updated_chain.last_message.status == :complete
      assert updated_chain.last_message.content == []
      assert updated_chain.last_message.tool_calls == []
      assert updated_chain.needs_response == false

      # Both deltas report the same message's counts, the second further along,
      # so the message carries the later reading rather than the two added up.
      assert %LangChain.TokenUsage{input: 2, output: 4} =
               updated_chain.last_message.metadata.usage
    end

    test "merges bare end-of-turn response with no additional information" do
      # Simplest empty response: just "I'm done" with no usage or other metadata.
      bare_deltas = [
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            role: :assistant,
            tool_calls: nil
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :complete,
            role: :assistant,
            tool_calls: nil
          }
        ]
      ]

      chain = LLMChain.new!(%{llm: ChatOpenAI.new!()})
      {:ok, updated_chain} = LLMChain.apply_deltas(chain, bare_deltas)

      assert updated_chain.delta == nil
      assert updated_chain.last_message.role == :assistant
      assert updated_chain.last_message.status == :complete
      assert updated_chain.last_message.content == []
      assert updated_chain.needs_response == false
    end

    test "clears delta when tool call has malformed JSON arguments (issue #443)" do
      # When an LLM returns truncated/malformed JSON in tool_call.arguments,
      # the delta must be cleared so subsequent API calls don't append new
      # responses to the old garbage, creating an infinite loop.
      #
      # See: https://github.com/brainlid/langchain/issues/443

      malformed_tool_deltas = [
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            role: :assistant,
            tool_calls: [
              %LangChain.Message.ToolCall{
                status: :incomplete,
                type: :function,
                call_id: "call_test123",
                name: "search_web",
                arguments: nil,
                index: 0
              }
            ]
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :incomplete,
            index: 0,
            tool_calls: [
              %LangChain.Message.ToolCall{
                status: :incomplete,
                type: :function,
                # Truncated JSON - missing closing brace
                arguments: "{\"query\": \"test search\",\"",
                index: 0
              }
            ]
          }
        ],
        [
          %LangChain.MessageDelta{
            content: nil,
            status: :complete,
            index: 0
          }
        ]
      ]

      chain = LLMChain.new!(%{llm: ChatOpenAI.new!()})

      {:error, updated_chain, %LangChainError{type: "delta_conversion_failed"}} =
        LLMChain.apply_deltas(chain, malformed_tool_deltas)

      # Delta must be cleared so it doesn't accumulate garbage on retries
      assert updated_chain.delta == nil

      # No message should have been added since the tool call was malformed
      assert updated_chain.messages == []
      assert updated_chain.last_message == nil
    end
  end

  describe "add_message/2" do
    setup do
      # https://js.langchain.com/docs/modules/chains/llm_chain#usage-with-chat-models
      {:ok, chat} = ChatOpenAI.new()
      {:ok, chain} = LLMChain.new(%{prompt: [], llm: chat, verbose: false})

      %{chain: chain}
    end

    test "appends a message and stores as last_message", %{chain: chain} do
      assert chain.messages == []

      # start with user message
      user_msg = Message.new_user!("Howdy!")
      updated_chain = LLMChain.add_message(chain, user_msg)
      assert updated_chain.messages == [user_msg]
      assert updated_chain.last_message == user_msg

      # add assistant response
      assist_msg = Message.new_assistant!(%{content: "Well hello to you too."})
      updated_chain = LLMChain.add_message(updated_chain, assist_msg)
      assert updated_chain.messages == [user_msg, assist_msg]
      assert updated_chain.last_message == assist_msg
    end

    test "correctly sets the needs_response flag", %{chain: chain} do
      # after applying a message with role of :user, :function_call, or
      # :function, it should set need_response to true.
      user_msg = Message.new_user!("Howdy!")
      updated_chain = LLMChain.add_message(chain, user_msg)
      assert updated_chain.needs_response

      call_msg = new_function_call!("call_abc123", "hello_world", "{}")
      # function_call_msg = Message.new_function_call!("hello_world", "{}")
      updated_chain = LLMChain.add_message(chain, call_msg)
      assert updated_chain.needs_response

      tool_msg =
        Message.new_tool_result!(%{
          tool_results: [
            ToolResult.new!(%{tool_call_id: "call_abc123", content: "Hello world!"})
          ]
        })

      updated_chain = LLMChain.add_message(chain, tool_msg)
      assert updated_chain.needs_response

      # set to false with a :system or :assistant message.
      system_msg = Message.new_system!("You are an overly optimistic assistant.")
      updated_chain = LLMChain.add_message(chain, system_msg)
      refute updated_chain.needs_response

      assistant_msg = Message.new_assistant!(%{content: "Yes, that's correct."})
      updated_chain = LLMChain.add_message(chain, assistant_msg)
      refute updated_chain.needs_response
    end
  end

  describe "apply_prompt_templates/3" do
    test "transforms a list of messages and prompt templates into messages" do
      templates = [
        Message.new_system!("You are a helpful assistant"),
        PromptTemplate.new!(%{
          role: :user,
          text: "Give a brief description of <%= @subject %>."
        })
      ]

      {:ok, chat} = ChatOpenAI.new()
      {:ok, chain} = LLMChain.new(%{prompt: [], llm: chat})
      updated = LLMChain.apply_prompt_templates(chain, templates, %{subject: "Pomeranians"})
      assert length(updated.messages) == 2
      assert [%Message{role: :system}, %Message{role: :user} = user_msg] = updated.messages
      assert user_msg.content == [ContentPart.text!("Give a brief description of Pomeranians.")]
      assert updated.last_message == user_msg
      assert updated.needs_response
    end
  end

  describe "quick_prompt/2" do
    test "creates the needed underlying messages and applies them" do
      {:ok, chat} = ChatOpenAI.new()
      {:ok, chain} = LLMChain.new(%{llm: chat})
      updated = LLMChain.quick_prompt(chain, "Hello!")
      assert length(updated.messages) == 2
      assert [%Message{role: :system}, %Message{role: :user} = user_msg] = updated.messages
      assert user_msg.content == [ContentPart.text!("Hello!")]
      assert updated.last_message == user_msg
      assert updated.needs_response
    end
  end

  describe "run_message_processors/2" do
    test "continues when no processors given", %{chain: chain} do
      assert chain.message_processors == []
      message = Message.new_assistant!(%{content: "Initial"})

      final_message = LLMChain.run_message_processors(chain, message)
      assert final_message == message
    end

    test "applies a single processor to the message", %{chain: chain} do
      chain =
        LLMChain.message_processors(chain, [
          &fake_success_processor/2
        ])

      message = Message.new_assistant!(%{content: "Initial"})

      final_message = LLMChain.run_message_processors(chain, message)
      assert final_message.processed_content == "Initial *"
    end

    test "applies successive processors", %{chain: chain} do
      chain =
        LLMChain.message_processors(chain, [
          &fake_success_processor/2,
          &fake_success_processor/2,
          &fake_success_processor/2
        ])

      message = Message.new_assistant!(%{content: "Initial"})

      final_message = LLMChain.run_message_processors(chain, message)
      assert final_message.processed_content == "Initial * * *"
    end

    test "returns :halted and a new message when :halt returned", %{
      chain: chain
    } do
      chain =
        LLMChain.message_processors(chain, [
          &fake_success_processor/2,
          &fake_success_processor/2,
          &fake_fail_processor/2
        ])

      message = Message.new_assistant!(%{content: "Initial"})

      {:halted, failed_message, new_message} = LLMChain.run_message_processors(chain, message)
      assert failed_message.role == :assistant
      assert failed_message.processed_content == "Initial * *"

      assert new_message.role == :user
      assert new_message.content == [ContentPart.text!("ERROR: I reject your message!")]
    end

    test "handles an exception raised in processor", %{chain: chain} do
      chain =
        LLMChain.message_processors(chain, [
          &fake_success_processor/2,
          &fake_raise_processor/2
        ])

      message = Message.new_assistant!(%{content: "Initial"})

      {:halted, failed_message, error_message} =
        LLMChain.run_message_processors(chain, message)

      # the message-so-far that was being processed when the exception occurred
      assert failed_message.role == :assistant
      assert failed_message.processed_content == "Initial *"

      # the error message generated from the exception
      assert error_message.role == :user

      assert error_message.content ==
               [
                 ContentPart.text!(
                   "ERROR: An exception was raised! Exception: %RuntimeError{message: \"BOOM! Processor exploded\"}"
                 )
               ]
    end

    test "does nothing on other message roles", %{chain: chain} do
      chain =
        LLMChain.message_processors(chain, [
          &fake_success_processor/2
        ])

      message = Message.new_user!("Howdy!")

      assert message == LLMChain.run_message_processors(chain, message)
    end

    test "handles nil content on assistant message", %{chain: chain} do
      chain =
        LLMChain.message_processors(chain, [
          &fake_success_processor/2
        ])

      message = Message.new_assistant!(%{content: nil})

      final_message = LLMChain.run_message_processors(chain, message)
      assert final_message.processed_content == " *"
      assert is_nil(final_message.content)
    end
  end

  describe "process_message/2" do
    test "runs message processors, adds to chain, fires callbacks on final message", %{
      chain: %LLMChain{} = chain
    } do
      handler = %{
        on_message_processed: fn _chain, %Message{} = message ->
          send(self(), {:processed_message_callback, message})
        end,
        on_llm_token_usage: fn _chain, %TokenUsage{} = usage ->
          send(self(), {:token_usage_callback, usage})
        end
      }

      # internal hack to assign a callback. Verifying it gets executed.
      chain = %LLMChain{chain | callbacks: [handler]}

      chain =
        LLMChain.message_processors(chain, [
          &fake_success_processor/2,
          &fake_success_processor/2
        ])

      message =
        Message.new_assistant!(%{
          content: "Initial",
          metadata: %{usage: %TokenUsage{input: 10, output: 15}}
        })

      updated_chain = LLMChain.process_message(chain, message)
      [msg1] = updated_chain.messages
      assert msg1.processed_content == "Initial * *"

      # Expect callback with the updated message
      assert_received {:processed_message_callback, ^msg1}
      assert_received {:token_usage_callback, %TokenUsage{input: 10, output: 15}}
    end

    test "when halted, adds original message plus new message returned from processor and fires 2 callbacks",
         %{chain: chain} do
      # Verifying it gets executed.
      handler = %{
        on_message_processing_error: fn _chain, item ->
          send(self(), {:processing_error_callback, item})
        end,
        on_error_message_created: fn _chain, item ->
          send(self(), {:error_message_created_callback, item})
        end
      }

      assert chain.current_failure_count == 0

      chain =
        chain
        |> LLMChain.add_callback(handler)
        |> LLMChain.message_processors([
          &fake_success_processor/2,
          &fake_fail_processor/2
        ])

      message = Message.new_assistant!(%{content: "Initial"})

      updated_chain = LLMChain.process_message(chain, message)
      # the failure count is incremented
      assert updated_chain.current_failure_count == 1
      [msg1, msg2] = updated_chain.messages
      # includes the message that errored at the point it was before failure
      assert msg1.processed_content == "Initial *"
      # adds a new message with the processor response message
      assert msg2.content == [ContentPart.text!("ERROR: I reject your message!")]

      # Expect callback with the original assistant message
      assert_received {:processing_error_callback, ^msg1}
      # Expect callback with the new user message
      assert_received {:error_message_created_callback, ^msg2}
    end

    test "when halted by exception, adds original message plus error message and fires callbacks",
         %{chain: chain} do
      handler = %{
        on_message_processing_error: fn _chain, item ->
          send(self(), {:processing_error_callback, item})
        end,
        on_error_message_created: fn _chain, item ->
          send(self(), {:error_message_created_callback, item})
        end
      }

      assert chain.current_failure_count == 0

      chain =
        chain
        |> LLMChain.add_callback(handler)
        |> LLMChain.message_processors([
          &fake_success_processor/2,
          &fake_raise_processor/2
        ])

      message = Message.new_assistant!(%{content: "Initial"})

      updated_chain = LLMChain.process_message(chain, message)
      # the failure count is incremented
      assert updated_chain.current_failure_count == 1
      [msg1, msg2] = updated_chain.messages
      # includes the message that was being processed when the exception occurred
      assert msg1.role == :assistant
      assert msg1.processed_content == "Initial *"
      # adds a new user message with the exception error
      assert msg2.role == :user

      assert msg2.content == [
               ContentPart.text!(
                 "ERROR: An exception was raised! Exception: %RuntimeError{message: \"BOOM! Processor exploded\"}"
               )
             ]

      # Expect callback with the original assistant message
      assert_received {:processing_error_callback, ^msg1}
      # Expect callback with the new error message
      assert_received {:error_message_created_callback, ^msg2}
    end

    test "on successful processing, clears or resets the failure count", %{chain: chain} do
      chain =
        chain
        |> LLMChain.increment_current_failure_count()
        |> LLMChain.increment_current_failure_count()
        |> LLMChain.message_processors([&fake_success_processor/2])

      assert chain.current_failure_count == 2

      message = Message.new_assistant!(%{content: "Initial"})

      updated_chain = LLMChain.process_message(chain, message)
      # the failure count is reset
      assert updated_chain.current_failure_count == 0
      [msg1] = updated_chain.messages
      # includes the message that errored at the point it was before failure
      assert msg1.content == [ContentPart.text!("Initial")]
      assert msg1.processed_content == "Initial *"
    end
  end

  describe "run/1" do
    test "returns an error when running without messages", %{chain: chain} do
      assert chain.messages == []

      {:error, error_chain, error} = LLMChain.run(chain)
      assert error_chain == chain
      assert error.message == "LLMChain cannot be run without messages"
    end

    @tag live_call: true, live_open_ai: true
    test "custom_context is passed to a custom function" do
      # map of data we want to be passed as `context` to the function when
      # executed.
      custom_context = %{
        "user_id" => 123,
        "hairbrush" => "drawer",
        "dog" => "backyard",
        "sandwich" => "kitchen"
      }

      test_pid = self()

      # a custom Elixir function made available to the LLM
      custom_fn =
        Function.new!(%{
          name: "item_location",
          description: "Returns the location of the requested element or item.",
          parameters_schema: %{
            type: "object",
            properties: %{
              thing: %{
                type: "string",
                description: "The thing whose location is being requested."
              }
            },
            required: ["thing"]
          },
          function: fn %{"thing" => thing} = arguments, context ->
            send(test_pid, {:function_run, arguments, context})
            # our context is a pretend item/location location map
            {:ok, context[thing]}
          end
        })

      # create and run the chain
      {:ok, updated_chain} =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{seed: 0}),
          custom_context: custom_context,
          verbose: false
        })
        |> LLMChain.add_tools(custom_fn)
        |> LLMChain.add_message(Message.new_user!("Where is the hairbrush located?"))
        |> LLMChain.run(mode: :while_needs_response)

      [_tool_call, _tool_result, %Message{} = final_message] = updated_chain.exchanged_messages

      assert updated_chain.last_message == final_message
      assert final_message.role == :assistant

      assert "The hairbrush is located in the drawer." ==
               ContentPart.content_to_string(final_message.content)

      # assert our custom function was executed with custom_context supplied
      assert_received {:function_run, arguments, context}
      assert context == custom_context
      assert arguments == %{"thing" => "hairbrush"}
    end

    @tag live_call: true, live_open_ai: true
    test "NON-STREAMING handles receiving an error when no messages sent" do
      # create and run the chain
      {:error, _updated_chain, %LangChainError{} = reason} =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{seed: 0, stream: false}),
          verbose: false
        })
        |> LLMChain.run()

      assert reason.type == nil
      assert reason.message == "LLMChain cannot be run without messages"
    end

    @tag live_call: true, live_open_ai: true
    test "STREAMING handles receiving an error when no messages sent" do
      # create and run the chain
      {:error, _updated_chain, %LangChainError{} = reason} =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{seed: 0, stream: true}),
          verbose: false
        })
        |> LLMChain.run()

      assert reason.type == nil
      assert reason.message == "LLMChain cannot be run without messages"
    end

    # runs until tools are evaluated
    @tag live_call: true, live_open_ai: true
    test "handles content response + function call" do
      test_pid = self()

      message =
        Message.new_user!("""
        Please pull the list of available fly_regions and return them to me. List as:

        - (region_abbreviation) Region Name
        """)

      regions_function =
        Function.new!(%{
          name: "fly_regions",
          description:
            "List the currently available regions an app can be deployed to in JSON format.",
          function: fn _args, _context ->
            send(test_pid, {:function_called, "fly_regions"})

            [
              %{name: "ams", location: "Amsterdam, Netherlands"},
              %{name: "arn", location: "Stockholm, Sweden"},
              %{name: "atl", location: "Atlanta, Georgia (US)"},
              %{name: "dfw", location: "Dallas, Texas (US)"},
              %{name: "fra", location: "Frankfurt, Germany"},
              %{name: "iad", location: "Ashburn, Virginia (US)"},
              %{name: "lax", location: "Los Angeles, California (US)"},
              %{name: "nrt", location: "Tokyo, Japan"},
              %{name: "ord", location: "Chicago, Illinois (US)"},
              %{name: "yul", location: "Montreal, Canada"},
              %{name: "yyz", location: "Toronto, Canada"}
            ]
            |> Jason.encode!()
          end
        })

      {:ok, updated_chain} =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{seed: 0, stream: false}),
          custom_context: nil,
          verbose: false
        })
        |> LLMChain.add_tools(regions_function)
        |> LLMChain.add_message(message)
        |> LLMChain.run(mode: :while_needs_response)

      [_tool_call, _tool_result, %Message{} = final_response] = updated_chain.exchanged_messages

      # the final_response should contain data returned from the function
      assert final_response == updated_chain.last_message
      assert ContentPart.content_to_string(final_response.content) =~ "Germany"
      assert ContentPart.content_to_string(final_response.content) =~ "fra"
      assert final_response.role == :assistant
      assert_received {:function_called, "fly_regions"}
    end

    test "ignores empty lists in the list of messages" do
      # Made NOT LIVE here
      expect(ChatOpenAI, :call, fn _model, _prompt, _tools ->
        {:ok,
         [
           [],
           [
             MessageDelta.new!(%{content: "Hello ", role: :assistant}),
             [],
             MessageDelta.new!(%{content: "World", role: :assistant})
           ],
           [MessageDelta.new!(%{content: nil, status: :complete})]
         ]}
      end)

      model = ChatOpenAI.new!(%{stream: true, model: "gpt-4o-mini"})

      assert {:ok, updated_chain} =
               LLMChain.new!(%{llm: model})
               |> LLMChain.add_messages([Message.new_user!("Hi")])
               |> LLMChain.run()

      content = [ContentPart.text!("Hello World")]

      assert %Message{role: :assistant, content: ^content, status: :complete} =
               updated_chain.last_message

      assert updated_chain.delta == nil
    end

    test "returns error when receives overloaded from Anthropic" do
      # Made NOT LIVE here
      expect(ChatAnthropic, :call, fn _model, _prompt, _tools ->
        {:error, LangChainError.exception(type: "overloaded", message: "Overloaded (from test)")}
      end)

      model = ChatAnthropic.new!(%{stream: true, model: @anthropic_test_model})

      assert {:error, _updated_chain, reason} =
               LLMChain.new!(%{llm: model})
               |> LLMChain.add_messages([Message.new_user!("Hi")])
               |> LLMChain.run()

      assert reason.type == "overloaded"
      assert reason.message == "Overloaded (from test)"
    end

    test "errors when messages have PromptTemplates" do
      messages = [
        PromptTemplate.new!(%{
          role: :system,
          text: "You are my personal assistant named <%= @assistant_name %>."
        })
      ]

      # errors when trying to send a PromptTemplate
      assert_raise LangChainError, ~r/PromptTemplates must be/, fn ->
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{seed: 0}),
          verbose: false
        })
        |> LLMChain.add_messages(messages)
        |> LLMChain.run()
      end
    end

    test "mode: :while_needs_response - increments current_failure_count on parse failure", %{
      chain: chain
    } do
      # Made NOT LIVE here
      fake_messages = [
        Message.new_assistant!(%{content: "Not what you wanted"})
      ]

      # expect it to be called 3 times
      expect(ChatOpenAI, :call, 3, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      messages = [
        Message.new_user!("Say what I want you to say.")
      ]

      {:error, error_chain, %LangChainError{} = reason} =
        chain
        |> LLMChain.message_processors([JsonProcessor.new!()])
        |> LLMChain.add_messages(messages)
        # run repeatedly
        |> LLMChain.run(mode: :while_needs_response)

      assert error_chain.current_failure_count == 3
      assert reason.type == "exceeded_failure_count"
      assert reason.message == "Exceeded max failure count"

      [m1, m2, m3, m4, m5, m6, m7] = error_chain.messages

      assert m1.role == :user
      assert m1.content == [ContentPart.text!("Say what I want you to say.")]

      assert m2.role == :assistant
      assert m2.content == [ContentPart.text!("Not what you wanted")]
      assert m2.processed_content == "Not what you wanted"

      assert m3.role == :user

      assert m3.content == [
               ContentPart.text!(
                 "ERROR: Invalid JSON data: unexpected byte at position 0: 0x4E (\"N\")"
               )
             ]

      assert m4.role == :assistant
      assert m4.content == [ContentPart.text!("Not what you wanted")]
      assert m4.processed_content == "Not what you wanted"

      assert m5.role == :user

      assert m5.content == [
               ContentPart.text!(
                 "ERROR: Invalid JSON data: unexpected byte at position 0: 0x4E (\"N\")"
               )
             ]

      assert m6.role == :assistant
      assert m6.content == [ContentPart.text!("Not what you wanted")]
      assert m6.processed_content == "Not what you wanted"

      assert m7.role == :user

      assert m7.content == [
               ContentPart.text!(
                 "ERROR: Invalid JSON data: unexpected byte at position 0: 0x4E (\"N\")"
               )
             ]
    end

    test "mode: :while_needs_response - fires callbacks for failed messages correctly" do
      handler = %{
        on_message_processing_error: fn _chain, data ->
          send(self(), {:processing_error_callback, data})
        end,
        on_error_message_created: fn _chain, data ->
          send(self(), {:error_message_created_callback, data})
        end,
        on_retries_exceeded: fn chain ->
          send(self(), {:retries_exceeded_callback, chain})
        end
      }

      # Made NOT LIVE here
      fake_messages = [
        Message.new_assistant!(%{content: "Not what you wanted"})
      ]

      # expects to be called 2 times
      expect(ChatOpenAI, :call, 2, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{temperature: 0}),
          verbose: false,
          max_retry_count: 2,
          callbacks: [handler]
        })

      {:error, error_chain, %LangChainError{} = reason} =
        chain
        |> LLMChain.message_processors([JsonProcessor.new!()])
        |> LLMChain.add_messages([
          Message.new_user!("Say what I want you to say.")
        ])
        # run repeatedly
        |> LLMChain.run(mode: :while_needs_response)

      assert error_chain.current_failure_count == 2
      assert reason.type == "exceeded_failure_count"
      assert reason.message == "Exceeded max failure count"

      [m1, m2, m3, m4, m5] = error_chain.messages

      assert m1.role == :user
      assert m1.content == [ContentPart.text!("Say what I want you to say.")]

      assert m2.role == :assistant
      assert m2.content == [ContentPart.text!("Not what you wanted")]
      assert m2.processed_content == "Not what you wanted"

      assert m3.role == :user

      assert m3.content == [
               ContentPart.text!(
                 "ERROR: Invalid JSON data: unexpected byte at position 0: 0x4E (\"N\")"
               )
             ]

      assert m4.role == :assistant
      assert m4.content == [ContentPart.text!("Not what you wanted")]
      assert m4.processed_content == "Not what you wanted"

      assert m5.role == :user

      assert m5.content == [
               ContentPart.text!(
                 "ERROR: Invalid JSON data: unexpected byte at position 0: 0x4E (\"N\")"
               )
             ]

      assert_received {:processing_error_callback, ^m2}
      assert_received {:error_message_created_callback, ^m3}
      assert_received {:processing_error_callback, ^m4}
      assert_received {:error_message_created_callback, ^m5}
      assert_received {:retries_exceeded_callback, ^error_chain}
      refute_received {:processing_error_callback, _data}
      refute_received {:error_message_created_callback, _data}
    end

    test "mode: :until_success - message needs processing, succeeds", %{chain: chain} do
      # Made NOT LIVE here
      fake_messages = [
        Message.new_assistant!(%{content: Jason.encode!(%{value: "abc"})})
      ]

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      {:ok, updated_chain} =
        chain
        |> LLMChain.message_processors([JsonProcessor.new!()])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("What's the value in JSON?"))
        |> LLMChain.run(mode: :until_success)

      # stopped after processing a successful assistant response
      assert updated_chain.last_message.role == :assistant
      assert updated_chain.last_message.processed_content == %{"value" => "abc"}
    end

    test "mode: :until_success - message needs processing, fails, then succeeds", %{chat: chat} do
      # Made NOT LIVE here - handles two consecutive calls
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, [Message.new_assistant!(%{content: "invalid"})]}
      end)

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           Message.new_assistant!(%{content: Jason.encode!(%{value: "abc"})})
         ]}
      end)

      {:ok, updated_chain} =
        %{llm: chat}
        |> LLMChain.new!()
        |> LLMChain.message_processors([JsonProcessor.new!()])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("What's the value in JSON?"))
        |> LLMChain.run(mode: :until_success)

      # stopped after processing a successful assistant response
      assert updated_chain.last_message.role == :assistant
      assert updated_chain.last_message.processed_content == %{"value" => "abc"}
    end

    test "mode: :until_success - tool call returns failure once, then succeeds", %{
      fail_once: fail_once
    } do
      # Made NOT LIVE here
      fake_messages = [
        new_function_calls!([
          ToolCall.new!(%{call_id: "call_fake123", name: "fail_once", arguments: nil})
        ])
      ]

      expect(ChatOpenAI, :call, 2, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      {:ok, updated_chain} =
        %{llm: ChatOpenAI.new!(%{stream: false}), verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_tools([fail_once])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Execute the fail_once tool."))
        |> LLMChain.run(mode: :until_success)

      [tool_call_1, tool_result_1, tool_call_2, tool_result_2] = updated_chain.exchanged_messages

      assert %Message{
               tool_calls: [
                 %LangChain.Message.ToolCall{
                   status: :complete,
                   type: :function,
                   call_id: "call_fake123",
                   name: "fail_once"
                 }
               ]
             } = tool_call_1

      assert %Message{
               tool_results: [
                 %LangChain.Message.ToolResult{
                   type: :function,
                   tool_call_id: "call_fake123",
                   name: "fail_once",
                   content: [%ContentPart{type: :text, content: "Not what I wanted", options: []}],
                   # failed
                   is_error: true
                 }
               ]
             } = tool_result_1

      assert %Message{
               tool_calls: [
                 %LangChain.Message.ToolCall{
                   status: :complete,
                   type: :function,
                   call_id: "call_fake123",
                   name: "fail_once"
                 }
               ]
             } = tool_call_2

      assert %Message{
               status: :complete,
               role: :tool,
               tool_results: [
                 %LangChain.Message.ToolResult{
                   type: :function,
                   tool_call_id: "call_fake123",
                   name: "fail_once",
                   content: [
                     %ContentPart{type: :text, content: "It worked this time", options: []}
                   ],
                   # passed
                   is_error: false
                 }
               ]
             } = tool_result_2

      assert updated_chain.last_message.role == :tool
      assert [%ToolResult{is_error: false}] = updated_chain.last_message.tool_results
      assert updated_chain.current_failure_count == 0
    end

    test "mode: :until_success - multiple tool_calls in one message. One succeeds and the other fails then succeeds",
         %{
           hello_world: hello_world,
           fail_once: fail_once
         } do
      # Made NOT LIVE here
      fake_messages = [
        new_function_calls!([
          ToolCall.new!(%{call_id: "call_fakeABC", name: "hello_world", arguments: nil}),
          ToolCall.new!(%{call_id: "call_fake123", name: "fail_once", arguments: nil})
        ])
      ]

      expect(ChatOpenAI, :call, 2, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      {:ok, updated_chain} =
        %{llm: ChatOpenAI.new!(%{stream: false}), verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_tools([hello_world, fail_once])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Execute the fail_once tool."))
        |> LLMChain.run(mode: :until_success)

      assert updated_chain.last_message.role == :tool

      assert [%ToolResult{is_error: false}, %ToolResult{is_error: false}] =
               updated_chain.last_message.tool_results

      assert updated_chain.current_failure_count == 0
    end

    test "mode: :until_success - fails after max count", %{fail_func: fail_func} do
      # Made NOT LIVE here
      fake_messages = [
        new_function_calls!([
          ToolCall.new!(%{call_id: "call_fake123", name: "fail_func", arguments: nil})
        ])
      ]

      # expect 3 calls
      expect(ChatOpenAI, :call, 3, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      {:error, updated_chain, %LangChainError{} = reason} =
        %{llm: ChatOpenAI.new!(%{stream: false}), verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_tools([fail_func])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Execute the fail_func tool."))
        |> LLMChain.run(mode: :until_success)

      assert reason.type == "exceeded_failure_count"
      assert reason.message == "Exceeded max failure count"
      assert updated_chain.current_failure_count == 3
    end

    test "mode: :step - last message is user message -> returns tool calls and stops", %{
      chain: chain,
      hello_world: hello_world
    } do
      fake_messages = [
        new_function_calls!([
          ToolCall.new!(%{call_id: "call_fake123", name: "hello_world", arguments: nil})
        ])
      ]

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      {:ok, updated_chain} =
        chain
        |> LLMChain.add_tools([hello_world])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello!"))
        |> LLMChain.run(mode: :step)

      assert updated_chain.last_message.role == :assistant

      assert [%ToolCall{name: "hello_world", call_id: "call_fake123"}] =
               updated_chain.last_message.tool_calls

      assert updated_chain.needs_response == true

      assert length(updated_chain.exchanged_messages) == 1
      assert hd(updated_chain.exchanged_messages) == updated_chain.last_message
    end

    test "mode: :step - last message is tool call -> executes tool and returns tool results", %{
      chain: chain,
      hello_world: hello_world
    } do
      tool_call_message = new_function_call!("call_fake123", "hello_world", "{}")

      chain_with_tool_call =
        chain
        |> LLMChain.add_tools([hello_world])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello!"))
        |> LLMChain.add_message(tool_call_message)

      {:ok, updated_chain} = LLMChain.run(chain_with_tool_call, mode: :step)

      assert updated_chain.last_message.role == :tool

      assert [
               %ToolResult{
                 content: [
                   %LangChain.Message.ContentPart{
                     type: :text,
                     content: "Hello world!",
                     options: []
                   }
                 ],
                 tool_call_id: "call_fake123",
                 is_error: false
               }
             ] =
               updated_chain.last_message.tool_results

      assert updated_chain.needs_response == true

      assert length(updated_chain.exchanged_messages) == 1
      assert hd(updated_chain.exchanged_messages) == updated_chain.last_message
    end

    test "mode: :step - last message is tool result -> returns assistant comment", %{
      chain: chain,
      hello_world: hello_world
    } do
      tool_result = ToolResult.new!(%{tool_call_id: "call_fake123", content: "Hello world!"})
      tool_result_message = Message.new_tool_result!(%{content: nil, tool_results: [tool_result]})

      chain_with_tool_result =
        chain
        |> LLMChain.add_tools([hello_world])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello!"))
        |> LLMChain.add_message(new_function_call!("call_fake123", "hello_world", "{}"))
        |> LLMChain.add_message(tool_result_message)

      fake_messages = [
        Message.new_assistant!(%{content: "I said hello using the hello_world function!"})
      ]

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      {:ok, updated_chain} = LLMChain.run(chain_with_tool_result, mode: :step)

      assert updated_chain.last_message.role == :assistant

      assert updated_chain.last_message.content == [
               %LangChain.Message.ContentPart{
                 type: :text,
                 content: "I said hello using the hello_world function!",
                 options: []
               }
             ]

      assert updated_chain.last_message.tool_calls == []
      assert updated_chain.needs_response == false

      assert length(updated_chain.exchanged_messages) == 1
      assert hd(updated_chain.exchanged_messages) == updated_chain.last_message
    end

    test "mode: :step - multiple steps to complete a full interaction", %{
      chain: chain,
      greet: greet
    } do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           new_function_calls!([
             ToolCall.new!(%{
               call_id: "call_greet",
               name: "greet",
               arguments: %{"name" => "Alice"}
             })
           ])
         ]}
      end)

      {:ok, step1_chain} =
        chain
        |> LLMChain.add_tools([greet])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Please greet Alice"))
        |> LLMChain.run(mode: :step)

      assert step1_chain.last_message.role == :assistant
      assert [%ToolCall{name: "greet"}] = step1_chain.last_message.tool_calls
      assert step1_chain.needs_response == true

      {:ok, step2_chain} = LLMChain.run(step1_chain, mode: :step)

      assert step2_chain.last_message.role == :tool

      assert [
               %ToolResult{
                 content: [
                   %LangChain.Message.ContentPart{type: :text, content: "Hi Alice!", options: []}
                 ],
                 is_error: false
               }
             ] =
               step2_chain.last_message.tool_results

      assert step2_chain.needs_response == true

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, [Message.new_assistant!(%{content: "I've greeted Alice for you!"})]}
      end)

      {:ok, step3_chain} = LLMChain.run(step2_chain, mode: :step)

      assert step3_chain.last_message.role == :assistant

      assert step3_chain.last_message.content == [
               %LangChain.Message.ContentPart{
                 type: :text,
                 content: "I've greeted Alice for you!",
                 options: []
               }
             ]

      assert step3_chain.last_message.tool_calls == []
      assert step3_chain.needs_response == false
    end

    test "mode: :step - supports fallbacks", %{chain: chain, hello_world: hello_world} do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error, LangChainError.exception(type: "rate_limited", message: "Rate limited")}
      end)

      expect(ChatAnthropic, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           new_function_calls!([
             ToolCall.new!(%{call_id: "call_fallback", name: "hello_world", arguments: nil})
           ])
         ]}
      end)

      {:ok, updated_chain} =
        chain
        |> LLMChain.add_tools([hello_world])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello!"))
        |> LLMChain.run(
          mode: :step,
          with_fallbacks: [ChatAnthropic.new!(%{stream: false})]
        )

      assert updated_chain.last_message.role == :assistant

      assert [%ToolCall{name: "hello_world", call_id: "call_fallback"}] =
               updated_chain.last_message.tool_calls
    end

    test "mode: :step - handles tool execution errors", %{chain: chain, fail_func: fail_func} do
      tool_call_message = new_function_call!("call_fail", "fail_func", "{}")

      chain_with_tool_call =
        chain
        |> LLMChain.add_tools([fail_func])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Execute the failing function"))
        |> LLMChain.add_message(tool_call_message)

      {:ok, updated_chain} = LLMChain.run(chain_with_tool_call, mode: :step)

      assert updated_chain.last_message.role == :tool

      assert [
               %ToolResult{
                 content: [
                   %LangChain.Message.ContentPart{
                     type: :text,
                     content: "Not what I wanted",
                     options: []
                   }
                 ],
                 is_error: true
               }
             ] =
               updated_chain.last_message.tool_results

      assert updated_chain.current_failure_count == 1
      assert updated_chain.needs_response == true
    end

    test "mode: :step - processes message processors correctly", %{chain: chain} do
      fake_messages = [
        Message.new_assistant!(%{content: "Initial response"})
      ]

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      {:ok, updated_chain} =
        chain
        |> LLMChain.message_processors([&fake_success_processor/2])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Test message"))
        |> LLMChain.run(mode: :step)

      assert updated_chain.last_message.processed_content == "Initial response *"

      assert updated_chain.needs_response == false
    end

    test "mode: :step with should_continue? - continues while function returns true", %{
      chain: chain,
      greet: greet
    } do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           new_function_calls!([
             ToolCall.new!(%{
               call_id: "call_greet",
               name: "greet",
               arguments: %{"name" => "Alice"}
             })
           ])
         ]}
      end)

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, [Message.new_assistant!(%{content: "I've greeted Alice for you!"})]}
      end)

      should_continue_fn = fn updated_chain ->
        updated_chain.needs_response and Enum.count(updated_chain.exchanged_messages) < 5
      end

      {:ok, final_chain} =
        chain
        |> LLMChain.add_tools([greet])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Please greet Alice"))
        |> LLMChain.run(mode: :step, should_continue?: should_continue_fn)

      assert final_chain.last_message.role == :assistant
      assert final_chain.needs_response == false

      assert final_chain.last_message.content == [
               %LangChain.Message.ContentPart{
                 type: :text,
                 content: "I've greeted Alice for you!",
                 options: []
               }
             ]

      # Should have exchanged 3 messages: tool call, tool result, final response
      assert length(final_chain.exchanged_messages) == 3
    end

    test "mode: :step with should_continue? - stops when function returns false", %{
      chain: chain,
      greet: greet
    } do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           new_function_calls!([
             ToolCall.new!(%{
               call_id: "call_greet",
               name: "greet",
               arguments: %{"name" => "Alice"}
             })
           ])
         ]}
      end)

      should_continue_fn = fn _updated_chain -> false end

      {:ok, final_chain} =
        chain
        |> LLMChain.add_tools([greet])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Please greet Alice"))
        |> LLMChain.run(mode: :step, should_continue?: should_continue_fn)

      assert final_chain.last_message.role == :assistant
      assert [%ToolCall{name: "greet"}] = final_chain.last_message.tool_calls
      assert final_chain.needs_response == true

      # Should have only 1 exchanged message
      assert length(final_chain.exchanged_messages) == 1
    end

    test "mode: :step with should_continue? - handles errors correctly", %{
      chain: chain,
      fail_func: fail_func
    } do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           new_function_calls!([
             ToolCall.new!(%{call_id: "call_fail", name: "fail_func", arguments: %{}})
           ])
         ]}
      end)

      should_continue_fn = fn updated_chain ->
        updated_chain.current_failure_count == 0
      end

      {:ok, final_chain} =
        chain
        |> LLMChain.add_tools([fail_func])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Execute the failing function"))
        |> LLMChain.run(mode: :step, should_continue?: should_continue_fn)

      assert final_chain.last_message.role == :tool
      assert final_chain.current_failure_count == 1
      assert final_chain.needs_response == true

      assert length(final_chain.exchanged_messages) == 2
    end

    test "mode: :step with should_continue? - returns error when run_single_step fails", %{
      chain: chain
    } do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error, LangChainError.exception(type: "api_error", message: "API rate limit exceeded")}
      end)

      should_continue_fn = fn _updated_chain -> true end

      {:error, error_chain, reason} =
        chain
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say something"))
        |> LLMChain.run(mode: :step, should_continue?: should_continue_fn)

      # Should return the error from the LLM call
      assert reason.type == "api_error"
      assert reason.message == "API rate limit exceeded"
      assert error_chain.exchanged_messages == []
    end

    test "with_fallbacks: re-runs with next LLM after first fails" do
      # Made NOT LIVE here - handles two calls
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        # IO.puts "FAKE OpenAI ERROR RESULT RETURNED"
        {:error,
         LangChainError.exception(type: "too_many_requests", message: "Too many requests!")}
      end)

      expect(ChatAnthropic, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           Message.new_assistant!(%{content: "fallback worked!"})
         ]}
      end)

      {:ok, updated_chain} =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Why is the sky blue?"))
        |> LLMChain.run(with_fallbacks: [ChatAnthropic.new!(%{stream: false})])

      # stopped after processing a successful assistant response
      assert updated_chain.last_message.role == :assistant
      assert updated_chain.last_message.content == [ContentPart.text!("fallback worked!")]
    end

    test "with_fallbacks: runs each LLM option and returns when all failed" do
      # Made NOT LIVE here - handles two calls
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        # IO.puts "FAKE OpenAI ERROR RESULT RETURNED"
        {:error,
         LangChainError.exception(type: "too_many_requests", message: "Too many requests!")}
      end)

      expect(ChatAnthropic, :call, fn _model, _messages, _tools ->
        {:error, LangChainError.exception(type: "overloaded", message: "Overloaded")}
      end)

      {:error, _updated_chain, reason} =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Why is the sky blue?"))
        |> LLMChain.run(with_fallbacks: [ChatAnthropic.new!(%{stream: false})])

      assert %LangChainError{
               type: "all_fallbacks_failed",
               message: "Failed all attempts to generate response"
             } == reason
    end

    test "with_fallbacks: runs before_fallback function and uses the resulting chain" do
      # Made NOT LIVE here - handles two calls
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        # IO.puts "FAKE OpenAI ERROR RESULT RETURNED"
        {:error,
         LangChainError.exception(type: "too_many_requests", message: "Too many requests!")}
      end)

      expect(ChatAnthropic, :call, fn _model, _messages, _tools ->
        {:ok, Message.new_assistant!(%{content: "Claude says it's because it's not red."})}
      end)

      {:ok, updated_chain} =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_system!("OpenAI system prompt"))
        |> LLMChain.add_message(Message.new_user!("Why is the sky blue?"))
        |> LLMChain.run(
          with_fallbacks: [
            ChatAnthropic.new!(%{stream: false})
          ],
          before_fallback: fn %LLMChain{} = chain ->
            send(self(), :before_fallback_fired)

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

      assert [system_msg | _rest] = updated_chain.messages
      assert system_msg.role == :system
      assert system_msg.content == [ContentPart.text!("Anthropic system prompt")]
      assert updated_chain.last_message.role == :assistant

      assert updated_chain.last_message.content == [
               ContentPart.text!("Claude says it's because it's not red.")
             ]

      assert_received :before_fallback_fired
    end

    test "with_fallbacks: passes through {:interrupt, chain, data} without retrying" do
      # The custom mode returns {:interrupt, ...} without calling the LLM.
      # This should pass through immediately, not be treated as an error.
      # If the interrupt were incorrectly retried, the fallback LLM would be called.

      chain =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Do something"))

      interrupt_data = %{reason: "needs_approval"}

      {:interrupt, returned_chain, returned_data} =
        LLMChain.run(chain,
          mode: LangChain.Test.InterruptMode,
          with_fallbacks: [ChatAnthropic.new!(%{stream: false})]
        )

      assert %LLMChain{} = returned_chain
      assert returned_data == interrupt_data
    end

    test "with_fallbacks: passes through {:pause, chain} without retrying" do
      # The custom mode returns {:pause, ...} without calling the LLM.
      # This should pass through immediately, not be treated as an error.

      chain =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Do something"))

      {:pause, returned_chain} =
        LLMChain.run(chain,
          mode: LangChain.Test.PauseMode,
          with_fallbacks: [ChatAnthropic.new!(%{stream: false})]
        )

      assert %LLMChain{} = returned_chain
    end

    test "with_fallbacks: passes through {:ok, chain, extra} without retrying" do
      # The custom mode returns {:ok, chain, extra} (3-tuple) without calling the LLM.
      # This is used by Steps.check_until_tool when a target tool is found.

      chain =
        %{llm: ChatOpenAI.new!(%{stream: false})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Do something"))

      {:ok, returned_chain, returned_extra} =
        LLMChain.run(chain,
          mode: LangChain.Test.OkExtraMode,
          with_fallbacks: [ChatAnthropic.new!(%{stream: false})]
        )

      assert %LLMChain{} = returned_chain
      assert returned_extra == %{tool_result: "found_it"}
    end

    test "returns error when LLM produces an empty response (no messages or deltas)", %{
      chain: chain
    } do
      # Simulate what happens with thinking models during streaming:
      # all chunks produce empty parsed results, so the body becomes [[], [], ...]
      # which after filtering becomes []. This previously caused a CaseClauseError.
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, []}
      end)

      chain = LLMChain.add_message(chain, Message.new_user!("Hello"))

      assert {:error, _chain, %LangChainError{} = error} = LLMChain.run(chain)
      assert error.type == "empty_response"
      assert error.message =~ "empty response"
    end

    test "returns error when LLM produces an unexpected response format", %{chain: chain} do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, :unexpected_atom}
      end)

      chain = LLMChain.add_message(chain, Message.new_user!("Hello"))

      assert {:error, _chain, %LangChainError{} = error} = LLMChain.run(chain)
      assert error.type == "unexpected_response"
    end

    test "handles overloaded_error wrapped in :ok tuple", %{chain: chain} do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [[error: LangChainError.exception(type: "overloaded_error", message: "Overloaded")]]}
      end)

      chain = LLMChain.add_message(chain, Message.new_user!("Hi"))

      assert {:error, _chain, %LangChainError{} = reason} = LLMChain.run(chain)
      assert reason.type == "overloaded_error"
      assert reason.message == "Overloaded"
    end

    test "handles non-standard error shapes gracefully", %{chain: chain} do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error, %{status: 500, body: "Internal Server Error"}}
      end)

      chain = LLMChain.add_message(chain, Message.new_user!("Hi"))

      assert {:error, _chain, %LangChainError{} = reason} = LLMChain.run(chain)
      assert reason.type == "unknown_error"
    end

    test "does not loop infinitely when streaming tool call has malformed JSON (issue #443)" do
      # When an LLM returns truncated JSON in tool_call.arguments during streaming,
      # the chain should return an error rather than silently swallowing the failure.
      # Previously the delta was silently cleared and appeared as success; now the
      # error propagates through apply_deltas -> do_run -> run.
      # Uses max_retry_count: 1 to keep this test focused on the propagation
      # behavior — retry exhaustion has its own dedicated tests below.

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        # Return truncated/malformed JSON in tool call arguments
        {:ok,
         [
           %MessageDelta{role: :assistant, status: :incomplete, index: 0},
           %MessageDelta{
             status: :incomplete,
             index: 0,
             tool_calls: [
               ToolCall.new!(%{
                 status: :incomplete,
                 type: :function,
                 call_id: "call_bad",
                 name: "search_web",
                 arguments: nil,
                 index: 0
               })
             ]
           },
           %MessageDelta{
             status: :incomplete,
             index: 0,
             tool_calls: [
               ToolCall.new!(%{
                 status: :incomplete,
                 type: :function,
                 # Truncated JSON - missing closing brace
                 arguments: "{\"query\": \"test\",\"",
                 index: 0
               })
             ]
           },
           %MessageDelta{status: :complete, index: 0}
         ]}
      end)

      search_web =
        Function.new!(%{
          name: "search_web",
          description: "Search the web",
          parameters_schema: %{
            type: "object",
            properties: %{query: %{type: "string"}},
            required: ["query"]
          },
          function: fn _args, _ctx -> {:ok, "results"} end
        })

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: true}), max_retry_count: 1})
        |> LLMChain.add_tools(search_web)
        |> LLMChain.add_message(Message.new_user!("Search for something"))

      # The malformed delta should now propagate as an error instead of being
      # silently swallowed
      assert {:error, _chain, %LangChainError{type: "delta_conversion_failed"}} =
               LLMChain.run(chain, mode: :while_needs_response)
    end

    test "transient malformed JSON delta recovers on retry" do
      # First streaming attempt produces a tool_call with truncated JSON;
      # the chain should fire :on_llm_error, retry, and succeed when the
      # second attempt returns a valid stream.
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end,
        on_retries_exceeded: fn _chain ->
          send(self(), :retries_exceeded_callback)
        end
      }

      bad_deltas = [
        %MessageDelta{role: :assistant, status: :incomplete, index: 0},
        %MessageDelta{
          status: :incomplete,
          index: 0,
          tool_calls: [
            ToolCall.new!(%{
              status: :incomplete,
              type: :function,
              call_id: "call_bad",
              name: "search_web",
              arguments: nil,
              index: 0
            })
          ]
        },
        %MessageDelta{
          status: :incomplete,
          index: 0,
          tool_calls: [
            ToolCall.new!(%{
              status: :incomplete,
              type: :function,
              # Truncated JSON
              arguments: "{\"query\": \"test\",\"",
              index: 0
            })
          ]
        },
        %MessageDelta{status: :complete, index: 0}
      ]

      good_deltas = [
        %MessageDelta{role: :assistant, status: :incomplete, index: 0},
        %MessageDelta{
          status: :incomplete,
          index: 0,
          tool_calls: [
            ToolCall.new!(%{
              status: :incomplete,
              type: :function,
              call_id: "call_good",
              name: "search_web",
              arguments: nil,
              index: 0
            })
          ]
        },
        %MessageDelta{
          status: :incomplete,
          index: 0,
          tool_calls: [
            ToolCall.new!(%{
              status: :incomplete,
              type: :function,
              arguments: "{\"query\": \"test\"}",
              index: 0
            })
          ]
        },
        %MessageDelta{status: :complete, index: 0}
      ]

      # First call returns bad JSON, second call returns valid JSON.
      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, bad_deltas} end)
      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, good_deltas} end)

      search_web =
        Function.new!(%{
          name: "search_web",
          description: "Search the web",
          parameters_schema: %{
            type: "object",
            properties: %{query: %{type: "string"}},
            required: ["query"]
          },
          function: fn _args, _ctx -> {:ok, "results"} end
        })

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: true}),
          max_retry_count: 3,
          callbacks: [handler]
        })
        |> LLMChain.add_tools(search_web)
        |> LLMChain.add_message(Message.new_user!("Search for something"))

      assert {:ok, updated_chain} = LLMChain.run(chain)

      # The successfully parsed tool call landed on the chain
      assert %Message{role: :assistant, tool_calls: [tool_call]} = updated_chain.last_message
      assert tool_call.name == "search_web"
      assert tool_call.arguments == %{"query" => "test"}

      # :on_llm_error fired exactly once for the transient failure
      assert_received {:llm_error_callback, %LangChainError{type: "delta_conversion_failed"}}
      refute_received {:llm_error_callback, _}

      # Retries did not exhaust
      refute_received :retries_exceeded_callback

      # Failure count was reset by process_message after the successful retry
      # (reset_current_failure_count_if fires when message is not tool-related,
      # but for tool_calls it stays — what matters is that retry budget worked).
      assert updated_chain.current_failure_count == 1
    end

    test "persistent malformed JSON delta exhausts retries" do
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end,
        on_retries_exceeded: fn _chain ->
          send(self(), :retries_exceeded_callback)
        end
      }

      bad_deltas = [
        %MessageDelta{role: :assistant, status: :incomplete, index: 0},
        %MessageDelta{
          status: :incomplete,
          index: 0,
          tool_calls: [
            ToolCall.new!(%{
              status: :incomplete,
              type: :function,
              call_id: "call_bad",
              name: "search_web",
              arguments: nil,
              index: 0
            })
          ]
        },
        %MessageDelta{
          status: :incomplete,
          index: 0,
          tool_calls: [
            ToolCall.new!(%{
              status: :incomplete,
              type: :function,
              # Persistently truncated JSON
              arguments: "{\"query\": \"test\",\"",
              index: 0
            })
          ]
        },
        %MessageDelta{status: :complete, index: 0}
      ]

      # max_retry_count: 3 → expect exactly 3 LLM calls before exhausting
      expect(ChatOpenAI, :call, 3, fn _model, _messages, _tools -> {:ok, bad_deltas} end)

      search_web =
        Function.new!(%{
          name: "search_web",
          description: "Search the web",
          parameters_schema: %{
            type: "object",
            properties: %{query: %{type: "string"}},
            required: ["query"]
          },
          function: fn _args, _ctx -> {:ok, "results"} end
        })

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: true}),
          max_retry_count: 3,
          callbacks: [handler]
        })
        |> LLMChain.add_tools(search_web)
        |> LLMChain.add_message(Message.new_user!("Search for something"))

      assert {:error, _chain, %LangChainError{type: "delta_conversion_failed"}} =
               LLMChain.run(chain)

      # :on_llm_error fired once per attempt (3 total)
      assert_received {:llm_error_callback, %LangChainError{type: "delta_conversion_failed"}}
      assert_received {:llm_error_callback, %LangChainError{type: "delta_conversion_failed"}}
      assert_received {:llm_error_callback, %LangChainError{type: "delta_conversion_failed"}}
      refute_received {:llm_error_callback, _}

      # :on_retries_exceeded fired exactly once at the end
      assert_received :retries_exceeded_callback
      refute_received :retries_exceeded_callback
    end

    test "stream ending without a terminal delta exhausts retries with incomplete_stream" do
      # A stream whose deltas never reach a terminal status is a failed LLM
      # call, not a silent success. Each attempt fires :on_llm_error and
      # retries from a clean chain until max_retry_count is exhausted.
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end,
        on_retries_exceeded: fn _chain ->
          send(self(), :retries_exceeded_callback)
        end
      }

      incomplete_deltas = [
        MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete}),
        MessageDelta.new!(%{content: "Sock", status: :incomplete})
      ]

      # max_retry_count: 3 -> expect exactly 3 LLM calls before exhausting
      expect(ChatOpenAI, :call, 3, fn _model, _messages, _tools -> {:ok, incomplete_deltas} end)

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: true}),
          max_retry_count: 3,
          callbacks: [handler]
        })
        |> LLMChain.add_message(Message.new_user!("Hello"))

      assert {:error, error_chain, %LangChainError{type: "incomplete_stream"}} =
               LLMChain.run(chain)

      # the hanging delta is cleared, never carried into a later call
      assert error_chain.delta == nil

      # no message was added, so needs_response still reflects the user message
      assert error_chain.needs_response == true

      # :on_llm_error fired once per attempt (3 total)
      assert_received {:llm_error_callback, %LangChainError{type: "incomplete_stream"}}
      assert_received {:llm_error_callback, %LangChainError{type: "incomplete_stream"}}
      assert_received {:llm_error_callback, %LangChainError{type: "incomplete_stream"}}
      refute_received {:llm_error_callback, _}

      # :on_retries_exceeded fired exactly once at the end
      assert_received :retries_exceeded_callback
      refute_received :retries_exceeded_callback
    end

    test "a looping mode cannot re-invoke the model past the retry budget" do
      # An unterminated response used to add no message, leaving needs_response
      # true, so a looping mode re-invoked the model with the same transcript
      # until something eventually completed. The chain's retry budget is below
      # the mode's :max_runs, so it is the ceiling here.
      # Mimic fails the test if a call is made beyond the expected count.
      incomplete_deltas = [
        MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete}),
        MessageDelta.new!(%{content: "Sock", status: :incomplete})
      ]

      expect(ChatOpenAI, :call, 2, fn _model, _messages, _tools -> {:ok, incomplete_deltas} end)

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: true}), max_retry_count: 2})
        |> LLMChain.add_message(Message.new_user!("Hello"))

      assert {:error, error_chain, %LangChainError{type: "incomplete_stream"}} =
               LLMChain.run(chain, mode: :while_needs_response)

      assert error_chain.delta == nil
      assert [%Message{role: :user}] = error_chain.messages
    end

    test "transient incomplete stream recovers on retry without duplicating text" do
      # The retry starts from a clean chain: the first attempt's partial text
      # must not be prepended to the retry's message.
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end,
        on_retries_exceeded: fn _chain ->
          send(self(), :retries_exceeded_callback)
        end
      }

      incomplete_deltas = [
        MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete}),
        MessageDelta.new!(%{content: "Sock", status: :incomplete})
      ]

      good_deltas = [
        MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete}),
        MessageDelta.new!(%{content: "Socktastic!", status: :incomplete}),
        MessageDelta.new!(%{content: nil, status: :complete})
      ]

      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, incomplete_deltas} end)
      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, good_deltas} end)

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: true}),
          max_retry_count: 3,
          callbacks: [handler]
        })
        |> LLMChain.add_message(Message.new_user!("Hello"))

      assert {:ok, updated_chain} = LLMChain.run(chain)

      content = [ContentPart.text!("Socktastic!")]

      assert %Message{role: :assistant, content: ^content, status: :complete} =
               updated_chain.last_message

      # :on_llm_error fired exactly once for the transient failure
      assert_received {:llm_error_callback, %LangChainError{type: "incomplete_stream"}}
      refute_received {:llm_error_callback, _}
      refute_received :retries_exceeded_callback
    end

    test "leftover delta from a prior call is dropped before a new run" do
      # A chain can arrive at do_run with a delta still attached, from an
      # external caller re-running a chain after an errored stream or from a
      # host that accumulates deltas onto the chain itself. The stale delta is
      # dropped so it cannot merge with the new call's deltas.
      good_deltas = [
        MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete}),
        MessageDelta.new!(%{content: "Socktastic!", status: :incomplete}),
        MessageDelta.new!(%{content: nil, status: :complete})
      ]

      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, good_deltas} end)

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: true})})
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.merge_delta(
          MessageDelta.new!(%{role: :assistant, content: ContentPart.text!("stale text")})
        )

      assert chain.delta != nil

      {result, log} =
        ExUnit.CaptureLog.with_log(fn ->
          LLMChain.run(chain)
        end)

      assert {:ok, updated_chain} = result
      assert log =~ "leftover streaming delta"

      content = [ContentPart.text!("Socktastic!")]

      assert %Message{role: :assistant, content: ^content, status: :complete} =
               updated_chain.last_message
    end

    test "stream ending with an error terminal preserves partial text as a stream_error message" do
      # A provider failure frame (e.g. OpenAI Responses `response.failed`)
      # arrives as an error tuple in the delta stream. The partial text is
      # kept, but marked :stream_error with the provider's error in metadata,
      # and the turn ends.
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete}),
           MessageDelta.new!(%{content: "Partial answ", status: :incomplete}),
           {:error,
            LangChainError.exception(type: "stream_error", message: "The model run failed")}
         ]}
      end)

      {:ok, updated_chain} =
        %{llm: ChatOpenAI.new!(%{stream: true})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.run()

      content = [ContentPart.text!("Partial answ")]

      assert %Message{role: :assistant, content: ^content, status: :stream_error} =
               updated_chain.last_message

      assert %LangChainError{message: "The model run failed"} =
               updated_chain.last_message.metadata.streaming_error

      assert updated_chain.delta == nil
      assert updated_chain.needs_response == false
    end

    test "stream that fails before any content returns the stream error" do
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [{:error, LangChainError.exception(type: "stream_error", message: "Invalid request")}]}
      end)

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: true}), callbacks: [handler]})
        |> LLMChain.add_message(Message.new_user!("Hello"))

      assert {:error, _chain, %LangChainError{type: "stream_error", message: "Invalid request"}} =
               LLMChain.run(chain)

      assert_received {:llm_error_callback, %LangChainError{type: "stream_error"}}
    end

    test "empty streaming response succeeds in run" do
      # Return deltas that produce an empty assistant message (no content, no tool_calls).
      # This is valid -- e.g., LLM has nothing to say after processing tool results.
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete}),
           MessageDelta.new!(%{content: nil, status: :complete})
         ]}
      end)

      {:ok, chain} =
        %{llm: ChatOpenAI.new!(%{stream: true})}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.run()

      assert chain.last_message.role == :assistant
      assert chain.last_message.content == []
      assert chain.needs_response == false
    end

    test "streaming error with empty delta produces a stream_error message" do
      # A streaming error occurs while the delta has no content yet.
      # The cancel_delta path converts it to a stream_error message.
      handler = %{
        on_error: fn _chain, error ->
          send(self(), {:error_callback, error})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         [
           MessageDelta.new!(%{role: :assistant, content: nil, status: :incomplete}),
           {:error, LangChainError.exception(type: "overloaded", message: "Server overloaded")}
         ]}
      end)

      {:ok, chain} =
        %{llm: ChatOpenAI.new!(%{stream: true}), callbacks: [handler]}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.run()

      # Empty delta converts successfully to a stream_error message
      assert chain.last_message.role == :assistant
      assert chain.last_message.status == :stream_error
      assert chain.needs_response == false
    end

    test "on_llm_error fires on each LLM call failure" do
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error, LangChainError.exception(type: "rate_limit", message: "Rate limited")}
      end)

      {:error, _chain, _reason} =
        %{llm: ChatOpenAI.new!(%{stream: false}), callbacks: [handler]}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.run()

      assert_received {:llm_error_callback, %LangChainError{type: "rate_limit"}}
    end

    test "on_llm_error fires for string error reasons" do
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error, "Something went wrong"}
      end)

      {:error, _chain, _reason} =
        %{llm: ChatOpenAI.new!(%{stream: false}), callbacks: [handler]}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.run()

      assert_received {:llm_error_callback, %LangChainError{message: "Something went wrong"}}
    end

    test "on_llm_error fires for each failed model during fallbacks" do
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error,
         LangChainError.exception(type: "too_many_requests", message: "Too many requests!")}
      end)

      expect(ChatAnthropic, :call, fn _model, _messages, _tools ->
        {:error, LangChainError.exception(type: "overloaded", message: "Overloaded")}
      end)

      {:error, _chain, _reason} =
        %{llm: ChatOpenAI.new!(%{stream: false}), callbacks: [handler]}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.run(with_fallbacks: [ChatAnthropic.new!(%{stream: false})])

      # Both individual LLM failures should have fired
      assert_received {:llm_error_callback, %LangChainError{type: "too_many_requests"}}
      assert_received {:llm_error_callback, %LangChainError{type: "overloaded"}}
    end

    test "on_llm_error fires but on_error does not when fallback recovers" do
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end,
        on_error: fn _chain, error ->
          send(self(), {:error_callback, error})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error,
         LangChainError.exception(type: "too_many_requests", message: "Too many requests!")}
      end)

      expect(ChatAnthropic, :call, fn _model, _messages, _tools ->
        {:ok, [Message.new_assistant!(%{content: "Recovered!"})]}
      end)

      {:ok, _chain} =
        %{llm: ChatOpenAI.new!(%{stream: false}), callbacks: [handler]}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.run(with_fallbacks: [ChatAnthropic.new!(%{stream: false})])

      # Transient LLM error was observed
      assert_received {:llm_error_callback, %LangChainError{type: "too_many_requests"}}
      # But the chain succeeded, so on_error should NOT fire
      refute_received {:error_callback, _}
    end

    test "on_error fires once on terminal failure" do
      handler = %{
        on_error: fn _chain, error ->
          send(self(), {:error_callback, error})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error, LangChainError.exception(type: "auth_error", message: "Invalid API key")}
      end)

      {:error, _chain, _reason} =
        %{llm: ChatOpenAI.new!(%{stream: false}), callbacks: [handler]}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.run()

      assert_received {:error_callback, %LangChainError{type: "auth_error"}}
      # Should only fire once
      refute_received {:error_callback, _}
    end

    test "on_error fires once when all fallbacks fail" do
      handler = %{
        on_error: fn _chain, error ->
          send(self(), {:error_callback, error})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error,
         LangChainError.exception(type: "too_many_requests", message: "Too many requests!")}
      end)

      expect(ChatAnthropic, :call, fn _model, _messages, _tools ->
        {:error, LangChainError.exception(type: "overloaded", message: "Overloaded")}
      end)

      {:error, _chain, _reason} =
        %{llm: ChatOpenAI.new!(%{stream: false}), callbacks: [handler]}
        |> LLMChain.new!()
        |> LLMChain.add_message(Message.new_user!("Hello"))
        |> LLMChain.run(with_fallbacks: [ChatAnthropic.new!(%{stream: false})])

      # on_error fires once with the terminal "all_fallbacks_failed" error
      assert_received {:error_callback, %LangChainError{type: "all_fallbacks_failed"}}
      refute_received {:error_callback, _}
    end

    test "on_error fires when retries are exceeded" do
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end,
        on_error: fn _chain, error ->
          send(self(), {:error_callback, error})
        end
      }

      # Will be called 2 times (initial + 1 retry before exhausting max_retry_count of 2)
      fake_messages = [
        Message.new_assistant!(%{content: "Not valid JSON"})
      ]

      expect(ChatOpenAI, :call, 2, fn _model, _messages, _tools ->
        {:ok, fake_messages}
      end)

      {:error, _chain, reason} =
        %{
          llm: ChatOpenAI.new!(%{stream: false}),
          max_retry_count: 2,
          callbacks: [handler]
        }
        |> LLMChain.new!()
        |> LLMChain.message_processors([JsonProcessor.new!()])
        |> LLMChain.add_message(Message.new_user!("Give me JSON"))
        |> LLMChain.run(mode: :while_needs_response)

      assert reason.type == "exceeded_failure_count"

      # on_error fires once for the terminal failure
      assert_received {:error_callback, %LangChainError{type: "exceeded_failure_count"}}
      refute_received {:error_callback, _}

      # on_llm_error should NOT have fired -- the LLM calls themselves succeeded,
      # it was the message processor that failed
      refute_received {:llm_error_callback, _}
    end

    test "on_error fires for rescued LangChainError exceptions" do
      handler = %{
        on_error: fn _chain, error ->
          send(self(), {:error_callback, error})
        end
      }

      # Running with no messages raises a LangChainError which is rescued in run/2
      {:error, _chain, error} =
        %{llm: ChatOpenAI.new!(%{stream: false}), callbacks: [handler]}
        |> LLMChain.new!()
        |> LLMChain.run()

      assert error.message == "LLMChain cannot be run without messages"

      assert_received {:error_callback,
                       %LangChainError{message: "LLMChain cannot be run without messages"}}
    end
  end

  describe "narration" do
    setup do
      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{})})
        |> LLMChain.add_message(Message.new_user!("Check the logs."))

      %{chain: chain}
    end

    defp narration_msg(metadata \\ nil),
      do:
        Message.new_assistant!(%{
          content: [ContentPart.narration!("I'll check the logs.")],
          metadata: metadata
        })

    defp expect_responses(messages) do
      Enum.each(messages, fn message ->
        expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [message]} end)
      end)
    end

    test "add_message/2 leaves the turn open on a narration message", %{chain: chain} do
      assert LLMChain.add_message(chain, narration_msg()).needs_response
      refute LLMChain.add_message(chain, Message.new_assistant!("Done.")).needs_response
    end

    test "add_message/2 closes the turn when an answer part follows narration", %{chain: chain} do
      msg =
        Message.new_assistant!(%{
          content: [ContentPart.narration!("Checking."), ContentPart.answer!("Done.")]
        })

      refute LLMChain.add_message(chain, msg).needs_response
    end

    test ":while_needs_response calls the LLM again after narration", %{chain: chain} do
      expect_responses([narration_msg(), Message.new_assistant!("The logs are clean.")])

      assert {:ok, updated_chain} = LLMChain.run(chain, mode: :while_needs_response)

      assert [%Message{role: :user}, narration, answer] = updated_chain.messages
      assert Message.narration?(narration)
      assert ContentPart.content_to_string(answer.content) == "The logs are clean."
      assert updated_chain.last_message == answer
      refute updated_chain.needs_response
    end

    test ":while_needs_response stops at max_runs", %{chain: chain} do
      expect_responses([narration_msg(), narration_msg(), narration_msg()])

      assert {:error, error_chain, %LangChainError{type: "exceeded_max_runs"}} =
               LLMChain.run(chain, mode: :while_needs_response, max_runs: 3)

      assert length(error_chain.exchanged_messages) == 3
    end

    test ":while_needs_response gives each run a fresh max_runs budget", %{chain: chain} do
      expect_responses([
        narration_msg(),
        Message.new_assistant!("First answer."),
        narration_msg(),
        Message.new_assistant!("Second answer.")
      ])

      assert {:ok, chain} = LLMChain.run(chain, mode: :while_needs_response, max_runs: 2)

      assert {:ok, chain} =
               chain
               |> LLMChain.add_message(Message.new_user!("Again."))
               |> LLMChain.run(mode: :while_needs_response, max_runs: 2)

      assert ContentPart.content_to_string(chain.last_message.content) == "Second answer."
    end

    test ":until_success calls the LLM again after narration", %{chain: chain} do
      expect_responses([narration_msg(), Message.new_assistant!("The logs are clean.")])

      assert {:ok, updated_chain} = LLMChain.run(chain, mode: :until_success)

      assert [%Message{role: :user}, _narration, answer] = updated_chain.messages
      assert ContentPart.content_to_string(answer.content) == "The logs are clean."
    end

    test ":until_success returns on an unmarked assistant message", %{chain: chain} do
      expect_responses([Message.new_assistant!("The logs are clean.")])

      assert {:ok, updated_chain} = LLMChain.run(chain, mode: :until_success)
      assert [%Message{role: :user}, %Message{role: :assistant}] = updated_chain.messages
    end

    test ":until_success stops at max_runs", %{chain: chain} do
      expect_responses([narration_msg(), narration_msg()])

      assert {:error, _chain, %LangChainError{type: "exceeded_max_runs"}} =
               LLMChain.run(chain, mode: :until_success, max_runs: 2)
    end

    test "add_message/2 follows a reported end_turn over the content", %{chain: chain} do
      open = Message.new_assistant!(%{content: "Done.", metadata: %{end_turn: false}})
      assert LLMChain.add_message(chain, open).needs_response

      closed = narration_msg(%{end_turn: true})
      refute LLMChain.add_message(chain, closed).needs_response
    end

    test ":until_success follows a reported end_turn", %{chain: chain} do
      expect_responses([
        Message.new_assistant!(%{content: "Looking.", metadata: %{end_turn: false}}),
        narration_msg(%{end_turn: true})
      ])

      assert {:ok, updated_chain} = LLMChain.run(chain, mode: :until_success)
      assert [%Message{role: :user}, _open, closed] = updated_chain.messages
      assert Message.end_turn(closed)
    end
  end

  describe "a truncated response" do
    setup do
      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{})})
        |> LLMChain.add_message(Message.new_user!("Summarize the logs."))

      %{chain: chain}
    end

    defp respond_with(message) do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools -> {:ok, [message]} end)
    end

    test "ends the run as response_truncated, keeping the message", %{chain: chain} do
      respond_with(Message.new_assistant!(%{content: "The logs show", status: :length}))

      assert {:error, error_chain, %LangChainError{type: "response_truncated"}} =
               LLMChain.run(chain)

      assert %Message{role: :assistant, status: :length} = error_chain.last_message
    end

    test "ends a looping mode rather than continuing", %{chain: chain} do
      truncated =
        Message.new_assistant!(%{
          content: [ContentPart.narration!("I'll check the logs.")],
          status: :length
        })

      respond_with(truncated)

      assert {:error, _chain, %LangChainError{type: "response_truncated"}} =
               LLMChain.run(chain, mode: :while_needs_response)
    end

    test "a filtered response ends as content_filtered", %{chain: chain} do
      respond_with(Message.new_assistant!(%{content: "", status: :content_filtered}))

      assert {:error, _chain, %LangChainError{type: "content_filtered"}} =
               LLMChain.run(chain, mode: :until_success)
    end

    test "fires on_llm_error", %{chain: chain} do
      test_pid = self()

      chain =
        LLMChain.add_callback(chain, %{
          on_llm_error: fn _chain, reason -> send(test_pid, {:llm_error, reason.type}) end
        })

      respond_with(Message.new_assistant!(%{content: "The logs show", status: :length}))

      assert {:error, _chain, _reason} = LLMChain.run(chain)
      assert_received {:llm_error, "response_truncated"}
    end
  end

  describe "run_until_tool_used/3" do
    test "supports multiple tool calls being made and stopping when the specific tool is called",
         %{greet: greet, sync: do_thing} do
      # Made NOT LIVE here
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         new_function_calls!([
           ToolCall.new!(%{
             call_id: "call_fakeGreet",
             name: "greet",
             arguments: %{"name" => "Tim"}
           })
         ])}
      end)

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         new_function_calls!([
           ToolCall.new!(%{call_id: "call_fakeDoThing", name: "do_thing", arguments: nil})
         ])}
      end)

      {:ok, updated_chain, tool_result} =
        %{llm: ChatOpenAI.new!(%{stream: false}), verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_tools([greet, do_thing])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello and then call do_thing."))
        |> LLMChain.run_until_tool_used("do_thing")

      assert updated_chain.last_message.role == :tool

      assert %ToolResult{is_error: false} = tool_result
      assert tool_result.name == "do_thing"

      assert updated_chain.current_failure_count == 0
    end

    test "supports multiple tool calls being made and stopping when the specific tool from the tool list is called",
         %{greet: greet, sync: do_thing, hello_world: hello_world} do
      # Made NOT LIVE here
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         new_function_calls!([
           ToolCall.new!(%{
             call_id: "call_fakeGreet",
             name: "greet",
             arguments: %{"name" => "Tim"}
           })
         ])}
      end)

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         new_function_calls!([
           ToolCall.new!(%{call_id: "call_hello_world", name: "hello_world", arguments: nil})
         ])}
      end)

      {:ok, updated_chain, tool_result} =
        %{llm: ChatOpenAI.new!(%{stream: false}), verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_tools([greet, do_thing, hello_world])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello and then call hello_world."))
        |> LLMChain.run_until_tool_used(["do_thing", "hello_world"])

      assert updated_chain.last_message.role == :tool

      assert %ToolResult{is_error: false} = tool_result
      assert tool_result.name == "hello_world"

      assert updated_chain.current_failure_count == 0
    end

    test "supports stopping after max_runs attempts", %{greet: greet, sync: do_thing} do
      # Made NOT LIVE here
      expect(ChatOpenAI, :call, 3, fn _model, _messages, _tools ->
        {:ok,
         new_function_calls!([
           ToolCall.new!(%{call_id: "call_fake123", name: "greet", arguments: %{"name" => "Tim"}})
         ])}
      end)

      {:error, _updated_chain, error} =
        %{llm: ChatOpenAI.new!(%{stream: false}), verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_tools([greet, do_thing])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello and then call do_thing."))
        # will not be called. Tool call is not made.
        |> LLMChain.run_until_tool_used("do_thing", max_runs: 3)

      assert error.type == "exceeded_max_runs"

      assert error.message == "Exceeded maximum number of runs (3/3)"
    end

    # Regression: a successful tool call on the LLM call that hits the
    # max_runs ceiling must terminate with success, not be discarded.
    # Previously `check_max_runs` ran before `check_until_tool` and a
    # max_runs=1 + first-call success path errored out instead of
    # returning the tool result.
    test "succeeds when the target tool is called on the same LLM call that hits max_runs",
         %{greet: greet, sync: do_thing} do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         new_function_calls!([
           ToolCall.new!(%{call_id: "call_doThing", name: "do_thing", arguments: nil})
         ])}
      end)

      {:ok, updated_chain, tool_result} =
        %{llm: ChatOpenAI.new!(%{stream: false}), verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_tools([greet, do_thing])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Call do_thing right away."))
        |> LLMChain.run_until_tool_used("do_thing", max_runs: 1)

      assert updated_chain.last_message.role == :tool
      assert %ToolResult{is_error: false} = tool_result
      assert tool_result.name == "do_thing"
    end

    test "returns error when tool_name does not exist in available tools", %{greet: greet} do
      {:error, _updated_chain, error} =
        %{llm: ChatOpenAI.new!(%{stream: false}), verbose: false}
        |> LLMChain.new!()
        |> LLMChain.add_tools([greet])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello to Tim."))
        |> LLMChain.run_until_tool_used("non_existent_tool", max_runs: 1)

      assert error.type == "invalid_tool_name"
      assert error.message == "Tool name 'non_existent_tool' not found in available tools"
    end

    test "on_error fires on terminal failure in run_until_tool_used", %{greet: greet} do
      handler = %{
        on_llm_error: fn _chain, error ->
          send(self(), {:llm_error_callback, error})
        end,
        on_error: fn _chain, error ->
          send(self(), {:error_callback, error})
        end
      }

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:error, LangChainError.exception(type: "server_error", message: "Internal error")}
      end)

      {:error, _chain, _reason} =
        %{llm: ChatOpenAI.new!(%{stream: false}), callbacks: [handler]}
        |> LLMChain.new!()
        |> LLMChain.add_tools([greet])
        |> LLMChain.add_message(Message.new_user!("Say hello to Tim."))
        |> LLMChain.run_until_tool_used("greet")

      assert_received {:llm_error_callback, %LangChainError{type: "server_error"}}
      assert_received {:error_callback, %LangChainError{type: "server_error"}}
      refute_received {:error_callback, _}
    end
  end

  describe "increment_current_failure_count/1" do
    test "increments the current_failure_count", %{chain: chain} do
      updated_chain_1 =
        chain
        |> LLMChain.increment_current_failure_count()

      assert updated_chain_1.current_failure_count == 1

      updated_chain_2 =
        updated_chain_1
        |> LLMChain.increment_current_failure_count()

      assert updated_chain_2.current_failure_count == 2
    end
  end

  describe "reset_current_failure_count/1" do
    test "resets the current_failure_count to 0", %{chain: chain} do
      updated_chain =
        chain
        |> LLMChain.increment_current_failure_count()
        |> LLMChain.increment_current_failure_count()
        |> LLMChain.reset_current_failure_count()

      assert updated_chain.current_failure_count == 0
    end
  end

  describe "update_custom_context/3" do
    test "updates using merge by default" do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{existing: "a", count: 1}
        })

      updated_1 = LLMChain.update_custom_context(chain, %{count: 5})
      assert updated_1.custom_context == %{existing: "a", count: 5}

      updated_2 = LLMChain.update_custom_context(updated_1, %{more: true}, as: :merge)
      assert updated_2.custom_context == %{existing: "a", count: 5, more: true}
    end

    test "handles update when custom_context is nil" do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: nil
        })

      assert chain.custom_context == nil

      updated = LLMChain.update_custom_context(chain, %{some: :thing})
      assert updated.custom_context == %{some: :thing}
    end

    test "support updates using replace" do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })

      updated = LLMChain.update_custom_context(chain, %{color: "blue"}, as: :replace)
      assert updated.custom_context == %{color: "blue"}
    end
  end

  describe "execute_tool_calls/2" do
    test "returns chain unmodified if no tool calls" do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_assistant!(%{content: "What's up?"}))

      assert chain == LLMChain.execute_tool_calls(chain)
    end

    test "fires a single tool call that generates expected Tool result message", %{
      hello_world: hello_world
    } do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(hello_world)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello!"))
        |> LLMChain.add_message(new_function_call!("call_fake123", "hello_world", "{}"))

      updated_chain = LLMChain.execute_tool_calls(chain)

      assert %Message{role: :tool} = updated_chain.last_message
      # result of execution
      [%ToolResult{} = result] = updated_chain.last_message.tool_results
      assert result.content == [ContentPart.text!("Hello world!")]
      # tool response is linked to original call
      assert result.tool_call_id == "call_fake123"
    end

    test "keeps the display_data of a ToolResult the tool returns" do
      test_pid = self()
      display_data = %{candidates: [%{id: 12, title: "Chapter 3"}, %{id: 15, title: "Chapter 4"}]}

      find_tool =
        Function.new!(%{
          name: "find_conversation",
          function: fn _args, _context ->
            {:ok,
             %ToolResult{
               content: [ContentPart.text!("Found 2 matching conversations")],
               display_data: display_data
             }}
          end
        })

      handler = %{
        on_tool_execution_completed: fn _chain, _tool_call, tool_result ->
          send(test_pid, {:completed, tool_result})
        end
      }

      updated_chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: false})})
        |> LLMChain.add_tools(find_tool)
        |> LLMChain.add_callback(handler)
        |> LLMChain.add_message(Message.new_user!("Find it"))
        |> LLMChain.add_message(new_function_call!("call_find", "find_conversation", "{}"))
        |> LLMChain.execute_tool_calls()

      assert %Message{role: :tool, tool_results: [%ToolResult{display_data: ^display_data}]} =
               updated_chain.last_message

      assert_received {:completed,
                       %ToolResult{tool_call_id: "call_find", display_data: ^display_data}}
    end

    test "keeps the display_data of a ToolResult an async tool returns" do
      test_pid = self()
      display_data = %{candidates: [%{id: 12, title: "Chapter 3"}]}

      find_tool =
        Function.new!(%{
          name: "find_conversation",
          async: true,
          function: fn _args, _context ->
            {:ok,
             %ToolResult{
               content: [ContentPart.text!("Found 1 matching conversation")],
               display_data: display_data
             }}
          end
        })

      handler = %{
        on_tool_execution_completed: fn _chain, _tool_call, tool_result ->
          send(test_pid, {:completed, tool_result})
        end
      }

      updated_chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: false})})
        |> LLMChain.add_tools(find_tool)
        |> LLMChain.add_callback(handler)
        |> LLMChain.add_message(Message.new_user!("Find it"))
        |> LLMChain.add_message(new_function_call!("call_find", "find_conversation", "{}"))
        |> LLMChain.execute_tool_calls()

      assert %Message{role: :tool, tool_results: [%ToolResult{display_data: ^display_data}]} =
               updated_chain.last_message

      assert_received {:completed,
                       %ToolResult{tool_call_id: "call_find", display_data: ^display_data}}
    end

    test "supports executing multiple tool calls from a single request and returns results in a single message",
         %{
           hello_world: hello_world,
           greet: greet
         } do
      test_pid = self()

      # verifies that on_message_processed also receives tool result responses
      handler = %{
        on_message_processed: fn _chain, tool_msg ->
          send(test_pid, {:message_processed_callback_fired, tool_msg})
        end,
        on_tool_response_created: fn _chain, tool_msg ->
          send(test_pid, {:response_created_callback_fired, tool_msg})
        end
      }

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools([hello_world, greet])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello!"))
        |> LLMChain.add_message(
          new_function_calls!([
            ToolCall.new!(%{
              call_id: "call_fake123",
              name: "greet",
              arguments: %{"name" => "Tim"}
            }),
            ToolCall.new!(%{call_id: "call_fake234", name: "hello_world", arguments: nil}),
            ToolCall.new!(%{
              call_id: "call_fake345",
              name: "greet",
              arguments: %{"name" => "Jane"}
            })
          ])
        )

      # hookup callback and execute the tools
      updated_chain =
        chain
        |> LLMChain.add_callback(handler)
        |> LLMChain.execute_tool_calls()

      %Message{role: :tool} = tool_message = updated_chain.last_message

      [tool1, tool2, tool3] = tool_message.tool_results

      assert_receive {:message_processed_callback_fired, callback_message}
      assert %Message{role: :tool} = callback_message

      assert_receive {:response_created_callback_fired, callback_message}
      assert %Message{role: :tool} = callback_message
      assert [tool1, tool2, tool3] == callback_message.tool_results

      [%ToolResult{} = result1, result2, result3] = tool_message.tool_results

      assert result1.content == [ContentPart.text!("Hi Tim!")]
      assert result1.tool_call_id == "call_fake123"
      assert result1.is_error == false

      assert result2.content == [ContentPart.text!("Hello world!")]
      assert result2.tool_call_id == "call_fake234"
      assert result2.is_error == false

      assert result3.content == [ContentPart.text!("Hi Jane!")]
      assert result3.tool_call_id == "call_fake345"
      assert result3.is_error == false
    end

    test "executes tool calls to synchronous functions", %{sync: sync} do
      assert sync.async == false

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(sync)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(new_function_call!("call_fake123", "do_thing", "{}"))

      updated_chain = LLMChain.execute_tool_calls(chain)

      %Message{role: :tool} = result_message = updated_chain.last_message
      # result of execution
      [%ToolResult{} = result] = result_message.tool_results
      assert result.tool_call_id == "call_fake123"
      assert result.is_error == false
    end

    test "catches exceptions from executed function and returns Tool result with error message" do
      error_function =
        Function.new!(%{
          name: "go_time",
          description: "Raises an exception.",
          function: fn _args, _context -> raise RuntimeError, "Stuff went boom!" end
        })

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(error_function)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("It's go time!"))
        |> LLMChain.add_message(new_function_call!("call_fake123", "go_time", "{}"))

      updated_chain = LLMChain.execute_tool_calls(chain)

      assert updated_chain.last_message.role == :tool
      [%ToolResult{} = result] = updated_chain.last_message.tool_results

      assert result.content == [
               ContentPart.text!(
                 "ERROR: (RuntimeError) Stuff went boom! at test/chains/llm_chain_test.exs:#{__ENV__.line - 20}: anonymous fn/2 in LangChain.Chains.LLMChainTest.\"test execute_tool_calls/2 catches exceptions from executed function and returns Tool result with error message\"/1"
               )
             ]

      assert result.is_error == true
      assert result.name == "go_time"
    end

    test "outer rescue in execute_tool_call/2 produces a ToolResult tagged with the function name" do
      # Function.execute_call/3 has its own inner rescue, so the outer rescue in
      # execute_tool_call/2 only fires if Function.execute_call/3 itself raises.
      # Stub it to raise so we exercise that defensive branch and verify the
      # produced ToolResult carries the function's name
      tool =
        Function.new!(%{
          name: "go_time",
          description: "Tool that we'll cause to raise outside its inner rescue.",
          function: fn _args, _context -> :unreachable end
        })

      Mimic.expect(Function, :execute_call, fn _function, _args, _context ->
        raise RuntimeError, "boom outside inner rescue"
      end)

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(tool)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("It's go time!"))
        |> LLMChain.add_message(new_function_call!("call_fake123", "go_time", "{}"))

      updated_chain = LLMChain.execute_tool_calls(chain)

      assert updated_chain.last_message.role == :tool
      [%ToolResult{} = result] = updated_chain.last_message.tool_results
      assert result.tool_call_id == "call_fake123"
      assert result.name == "go_time"
      assert result.is_error == true

      assert [%ContentPart{type: :text, content: text}] = result.content
      assert text =~ "ERROR executing tool:"
      assert text =~ "boom outside inner rescue"
    end

    test "parse_args rejection produces an error ToolResult and fires response callbacks" do
      # When the optional :parse_args parser rejects the args, the function
      # body must NOT run, but the tool-call must still produce a ToolResult
      # and fire :on_tool_response_created so token usage, telemetry, and
      # trajectory consumers can see that the tool call was attempted.
      test_pid = self()
      parent = self()

      tool =
        Function.new!(%{
          name: "diagnose",
          description: "Diagnose a thing.",
          function: fn _args, _ctx ->
            send(parent, :function_body_ran)
            {:ok, "should not reach this"}
          end,
          parse_args: fn _args -> {:error, "device_task_id is required"} end
        })

      handler = %{
        on_tool_response_created: fn _chain, tool_msg ->
          send(test_pid, {:response_created_callback_fired, tool_msg})
        end
      }

      :telemetry.attach(
        "parse-args-telemetry-test",
        [:langchain, :tool, :call, :stop],
        fn _event, _measurements, metadata, _config ->
          send(test_pid, {:telemetry_fired, metadata})
        end,
        nil
      )

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(tool)
        |> LLMChain.add_callback(handler)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("diagnose this"))
        |> LLMChain.add_message(new_function_call!("call_parse_fail", "diagnose", "{}"))

      updated_chain = LLMChain.execute_tool_calls(chain)

      # Function body must not have run.
      refute_received :function_body_ran

      # The tool call still produced a tool-result message.
      assert %Message{role: :tool} = result_message = updated_chain.last_message
      assert [%ToolResult{} = result] = result_message.tool_results
      assert result.tool_call_id == "call_parse_fail"
      assert result.is_error == true
      assert result.content == [ContentPart.text!("device_task_id is required")]

      # :on_tool_response_created fired with the error result so downstream
      # observers see the attempted call.
      assert_receive {:response_created_callback_fired, %Message{role: :tool} = callback_msg}
      assert [%ToolResult{is_error: true}] = callback_msg.tool_results

      # The tool-call telemetry span still fired — observability is preserved.
      assert_receive {:telemetry_fired, %{tool_name: "diagnose", tool_call_id: "call_parse_fail"}}

      :telemetry.detach("parse-args-telemetry-test")
    end

    test "a renamed argument produces an error ToolResult naming the parameter it meant" do
      # The message the model actually reads is the ToolResult content. For
      # every provider except Anthropic, `is_error` never reaches the wire, so
      # this string is the only signal distinguishing "you used the wrong
      # argument name" from "the system broke, retry".
      parent = self()

      tool =
        Function.new!(%{
          name: "read_document",
          description: "Read a document.",
          parameters_schema: %{
            type: "object",
            properties: %{
              path: %{type: "string"},
              offset: %{type: "integer"}
            },
            required: ["path"]
          },
          function: fn _args, _ctx ->
            send(parent, :function_body_ran)
            {:ok, "should not reach this"}
          end
        })

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: false})})
        |> LLMChain.add_tools(tool)
        |> LLMChain.add_message(Message.new_user!("read the doc"))
        |> LLMChain.add_message(
          new_function_call!("call_renamed", "read_document", ~s({"file_path": "/a.md"}))
        )

      updated_chain = LLMChain.execute_tool_calls(chain)

      refute_received :function_body_ran

      assert %Message{role: :tool} = result_message = updated_chain.last_message
      assert [%ToolResult{} = result] = result_message.tool_results
      assert result.is_error == true

      assert [%ContentPart{type: :text, content: content}] = result.content
      assert content =~ "Missing parameters: path"
      assert content =~ "Unrecognized parameters: file_path (did you mean \"path\"?)"
      assert content =~ "Accepted parameters:"
    end

    test "returns error tool result when tool_call is a hallucination" do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        # NOTE: No tools added
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("It's go time!"))
        |> LLMChain.add_message(new_function_call!("call_fake123", "greet", %{"name" => "Tim"}))

      updated_chain = LLMChain.execute_tool_calls(chain)
      %Message{role: :tool} = result_message = updated_chain.last_message

      # increments current_failure_count
      assert updated_chain.current_failure_count == 1

      # result of execution
      [%ToolResult{} = result] = result_message.tool_results
      assert result.content == [ContentPart.text!("Tool call made to greet but tool not found")]
      # tool response is linked to original call
      assert result.tool_call_id == "call_fake123"
      # name is preserved from the original tool call
      assert result.name == "greet"
      assert result.is_error == true
    end

    test "on successful execution, clears resets the failure count", %{
      chain: chain,
      hello_world: hello_world
    } do
      chain =
        chain
        |> LLMChain.add_tools(hello_world)
        |> LLMChain.increment_current_failure_count()
        |> LLMChain.increment_current_failure_count()
        |> LLMChain.add_message(new_function_call!("call_fake123", "hello_world", "{}"))

      assert chain.current_failure_count == 2

      updated_chain = LLMChain.execute_tool_calls(chain)
      %Message{role: :tool} = updated_chain.last_message

      # resets the current_failure_count after processing successfully
      assert updated_chain.current_failure_count == 0
    end

    test "supports returning processed_content to ToolResult", %{chain: chain, get_date: get_date} do
      chain =
        chain
        |> LLMChain.add_tools(get_date)
        |> LLMChain.add_message(new_function_call!("call_fake123", "get_date", "{}"))

      updated_chain = LLMChain.execute_tool_calls(chain)
      # get the 1 expected tool result
      %Message{role: :tool, tool_results: [%ToolResult{} = result]} = updated_chain.last_message
      assert result.name == "get_date"
      assert result.content == [ContentPart.text!("2024-11-01")]
      assert result.processed_content == ~D[2024-11-01]
    end

    test "supports returning a ToolResult from a tool execution", %{chain: chain} do
      returns_tool_result =
        Function.new!(%{
          name: "explicit_return",
          description: "Returns a fully setup ToolResult",
          display_text: "Explicit return",
          function: fn _args, _context ->
            {:ok,
             %ToolResult{
               content: [ContentPart.text!("Hello!", cache_control: true)],
               options: [custom: 1]
             }}
          end
        })

      chain =
        chain
        |> LLMChain.add_tools(returns_tool_result)
        |> LLMChain.add_message(new_function_call!("test-call-id-192", "explicit_return", "{}"))

      updated_chain = LLMChain.execute_tool_calls(chain)
      # get the 1 expected tool result
      %Message{role: :tool, tool_results: [%ToolResult{} = result]} = updated_chain.last_message
      assert result.tool_call_id == "test-call-id-192"
      assert result.name == "explicit_return"
      assert result.display_text == "Explicit return"
      assert result.content == [ContentPart.text!("Hello!", cache_control: true)]
      assert result.processed_content == nil
      assert result.options == [custom: 1]
    end

    test "execute_tool_call handles {:interrupt, msg, data} return", %{chain: chain} do
      interrupt_data = %{type: :subagent_hitl, sub_agent_id: "agent-1"}

      interrupting_tool =
        Function.new!(%{
          name: "task",
          description: "Runs a sub-agent",
          display_text: "Run task",
          function: fn _args, _context ->
            {:interrupt, "SubAgent requires approval.", interrupt_data}
          end
        })

      chain =
        chain
        |> LLMChain.add_tools(interrupting_tool)
        |> LLMChain.add_message(new_function_call!("call_int_1", "task", "{}"))

      updated_chain = LLMChain.execute_tool_calls(chain)
      %Message{role: :tool, tool_results: [%ToolResult{} = result]} = updated_chain.last_message

      assert result.is_interrupt == true
      assert result.interrupt_data == interrupt_data
      assert result.content == [ContentPart.text!("SubAgent requires approval.")]
      assert result.name == "task"
      assert result.display_text == "Run task"
    end

    test "on_tool_interrupted fires for interrupted tools, skips completed callback", %{
      chain: chain
    } do
      test_pid = self()

      interrupting_tool =
        Function.new!(%{
          name: "task",
          description: "Runs a sub-agent",
          function: fn _args, _context ->
            {:interrupt, "Needs approval", %{type: :subagent_hitl}}
          end
        })

      normal_tool =
        Function.new!(%{
          name: "search",
          description: "Searches things",
          function: fn _args, _context -> {:ok, "found it"} end
        })

      callbacks = %{
        on_tool_interrupted: fn _chain, interrupted ->
          send(test_pid, {:interrupted, interrupted})
        end,
        on_tool_execution_completed: fn _chain, call, _result ->
          send(test_pid, {:completed, call.name})
        end,
        on_tool_execution_started: fn _chain, _call, _func -> :ok end
      }

      tool_call1 = ToolCall.new!(%{call_id: "call_1", name: "task", arguments: %{}})
      tool_call2 = ToolCall.new!(%{call_id: "call_2", name: "search", arguments: %{}})

      assistant_msg = Message.new_assistant!(%{tool_calls: [tool_call1, tool_call2]})

      chain =
        chain
        |> LLMChain.add_tools([interrupting_tool, normal_tool])
        |> LLMChain.add_callback(callbacks)
        |> LLMChain.add_message(assistant_msg)

      _updated = LLMChain.execute_tool_calls(chain)

      # Verify interrupt callback fired
      assert_receive {:interrupted, [%ToolResult{is_interrupt: true}]}

      # Verify completed callback fired for normal tool but not interrupted tool
      assert_receive {:completed, "search"}
      refute_receive {:completed, "task"}
    end
  end

  describe "replace_tool_result/3" do
    test "replaces tool result in chain messages", %{chain: chain} do
      result =
        ToolResult.new!(%{
          tool_call_id: "call_1",
          name: "task",
          content: "placeholder",
          is_interrupt: true
        })

      tool_msg = Message.new_tool_result!(%{content: nil, tool_results: [result]})
      chain = LLMChain.add_message(chain, tool_msg)

      new_result =
        ToolResult.new!(%{tool_call_id: "call_1", name: "task", content: "completed"})

      updated_chain = LLMChain.replace_tool_result(chain, "call_1", new_result)

      # Find the tool message
      tool_message = Enum.find(updated_chain.messages, &(&1.role == :tool))
      assert [replaced] = tool_message.tool_results
      assert replaced.is_interrupt == false
      assert replaced.content == [ContentPart.text!("completed")]
    end

    test "keeps exchanged_messages and last_message in agreement", %{chain: chain} do
      result =
        ToolResult.new!(%{
          tool_call_id: "call_1",
          name: "task",
          content: "placeholder",
          is_interrupt: true
        })

      tool_msg = Message.new_tool_result!(%{content: nil, tool_results: [result]})
      chain = LLMChain.add_message(chain, tool_msg)

      new_result =
        ToolResult.new!(%{tool_call_id: "call_1", name: "task", content: "completed"})

      updated_chain = LLMChain.replace_tool_result(chain, "call_1", new_result)

      assert [%{tool_results: [replaced]}] =
               Enum.filter(updated_chain.exchanged_messages, &(&1.role == :tool))

      assert replaced.content == [ContentPart.text!("completed")]
      assert updated_chain.last_message == List.last(updated_chain.messages)

      assert [%ToolResult{content: [%ContentPart{content: "completed"}]}] =
               updated_chain.last_message.tool_results
    end

    test "leaves a last_message that is not the replaced tool message alone", %{chain: chain} do
      result = ToolResult.new!(%{tool_call_id: "call_1", name: "task", content: "placeholder"})

      chain =
        chain
        |> LLMChain.add_message(Message.new_tool_result!(%{content: nil, tool_results: [result]}))
        |> LLMChain.add_message(Message.new_assistant!("all done"))

      new_result =
        ToolResult.new!(%{tool_call_id: "call_1", name: "task", content: "completed"})

      updated_chain = LLMChain.replace_tool_result(chain, "call_1", new_result)

      assert %Message{role: :assistant} = updated_chain.last_message
      assert updated_chain.last_message == chain.last_message
    end
  end

  describe "parse_tool_call_arguments/2" do
    test "parses with the context the tool body receives for that call" do
      parent = self()

      tool =
        Function.new!(%{
          name: "lookup",
          function: fn _args, _context -> raise "the tool body must not run" end,
          parse_args: fn %{"id" => id}, context ->
            send(parent, {:parser_context, context})
            {:ok, %{id: String.to_integer(id)}}
          end
        })

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: false}), custom_context: %{scope: :t1}})
        |> LLMChain.add_tools(tool)

      call = ToolCall.new!(%{call_id: "call_1", name: "lookup", arguments: %{"id" => "7"}})

      assert {:ok, %{id: 7}} = LLMChain.parse_tool_call_arguments(chain, call)
      assert_received {:parser_context, %{scope: :t1, tool_call_id: "call_1"}}
    end

    test "returns the parser's refusal" do
      tool =
        Function.new!(%{
          name: "lookup",
          function: fn _args, _context -> {:ok, "ran"} end,
          parse_args: fn _args, _context -> {:error, "No such record."} end
        })

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: false})})
        |> LLMChain.add_tools(tool)

      call = ToolCall.new!(%{call_id: "call_1", name: "lookup", arguments: %{}})

      assert {:error, "No such record."} = LLMChain.parse_tool_call_arguments(chain, call)
    end

    test "answers a call to a tool the chain does not have" do
      chain = LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: false})})
      call = ToolCall.new!(%{call_id: "call_1", name: "missing", arguments: %{}})

      assert {:error, "Tool 'missing' not found"} =
               LLMChain.parse_tool_call_arguments(chain, call)
    end
  end

  describe "execute_tool_calls_with_decisions/3" do
    test "executes single tool call with approve decision", %{hello_world: hello_world} do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(hello_world)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello!"))

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_123",
          name: "hello_world",
          arguments: %{}
        })
      ]

      decisions = [%{type: :approve}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert %Message{role: :tool} = updated_chain.last_message
      [%ToolResult{} = result] = updated_chain.last_message.tool_results

      assert result.content == [ContentPart.text!("Hello world!")]
      assert result.tool_call_id == "call_123"
      assert result.is_error == false
    end

    test "executes tool call with edit decision using modified arguments", %{greet: greet} do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(greet)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Greet someone"))

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_456",
          name: "greet",
          arguments: %{"name" => "Alice"}
        })
      ]

      # Edit decision with modified arguments
      decisions = [%{type: :edit, arguments: %{"name" => "Bob"}}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert %Message{role: :tool} = updated_chain.last_message
      [%ToolResult{} = result] = updated_chain.last_message.tool_results

      # Should greet "Bob" (edited) not "Alice" (original)
      assert result.content == [ContentPart.text!("Hi Bob!")]
      assert result.tool_call_id == "call_456"
      assert result.is_error == false
    end

    test "creates rejection result for reject decision without executing tool" do
      # Create a tool that would fail if executed
      fail_if_called =
        Function.new!(%{
          name: "fail_if_called",
          description: "This should not be called",
          function: fn _args, _context ->
            raise "This tool should not have been executed!"
          end
        })

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(fail_if_called)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Do something"))

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_789",
          name: "fail_if_called",
          arguments: %{}
        })
      ]

      decisions = [%{type: :reject}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert %Message{role: :tool} = updated_chain.last_message
      [%ToolResult{} = result] = updated_chain.last_message.tool_results

      assert result.content == [
               ContentPart.text!("Tool call 'fail_if_called' was rejected by a human reviewer.")
             ]

      assert result.tool_call_id == "call_789"
      # Critical: reject is NOT an error (to prevent retries)
      assert result.is_error == false
    end

    test "a reject decision can carry its own message and mark the result as an error" do
      parent = self()

      not_run =
        Function.new!(%{
          name: "update_record",
          function: fn _args, _context ->
            send(parent, :tool_ran)
            {:ok, "ran"}
          end
        })

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: false})})
        |> LLMChain.add_tools(not_run)
        |> LLMChain.add_message(Message.new_user!("Update it"))

      tool_calls = [ToolCall.new!(%{call_id: "call_1", name: "update_record", arguments: %{}})]
      decisions = [%{type: :reject, message: "Record 9 does not exist.", is_error: true}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert [%ToolResult{tool_call_id: "call_1", is_error: true} = result] =
               updated_chain.last_message.tool_results

      assert result.content == [ContentPart.text!("Record 9 does not exist.")]
      assert updated_chain.current_failure_count == 1
      refute_received :tool_ran
    end

    test "a reject decision with only a message is not an error" do
      tool = Function.new!(%{name: "update_record", function: fn _a, _c -> {:ok, "ran"} end})

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: false})})
        |> LLMChain.add_tools(tool)
        |> LLMChain.add_message(Message.new_user!("Update it"))

      tool_calls = [ToolCall.new!(%{call_id: "call_1", name: "update_record", arguments: %{}})]
      decisions = [%{type: :reject, message: "The $28 is not a loan."}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert [%ToolResult{is_error: false} = result] = updated_chain.last_message.tool_results
      assert result.content == [ContentPart.text!("The $28 is not a loan.")]
      assert updated_chain.current_failure_count == 0
    end

    test "handles multiple tool calls with mixed decisions", %{
      hello_world: hello_world,
      greet: greet
    } do
      fail_if_called =
        Function.new!(%{
          name: "delete_database",
          description: "Dangerous operation",
          function: fn _args, _context ->
            raise "Should not execute rejected tool!"
          end
        })

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools([hello_world, greet, fail_if_called])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Do multiple things"))

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_1",
          name: "hello_world",
          arguments: %{}
        }),
        ToolCall.new!(%{
          call_id: "call_2",
          name: "greet",
          arguments: %{"name" => "Alice"}
        }),
        ToolCall.new!(%{
          call_id: "call_3",
          name: "delete_database",
          arguments: %{}
        })
      ]

      decisions = [
        %{type: :approve},
        %{type: :edit, arguments: %{"name" => "Charlie"}},
        %{type: :reject}
      ]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert %Message{role: :tool} = updated_chain.last_message
      [result1, result2, result3] = updated_chain.last_message.tool_results

      # First tool approved and executed
      assert result1.content == [ContentPart.text!("Hello world!")]
      assert result1.is_error == false

      # Second tool edited and executed with new arguments
      assert result2.content == [ContentPart.text!("Hi Charlie!")]
      assert result2.is_error == false

      # Third tool rejected without execution
      assert result3.content == [
               ContentPart.text!("Tool call 'delete_database' was rejected by a human reviewer.")
             ]

      assert result3.is_error == false
    end

    test "returns error result when tool not found with approve decision" do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        # Note: No tools added
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Do something"))

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_404",
          name: "nonexistent_tool",
          arguments: %{}
        })
      ]

      decisions = [%{type: :approve}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert %Message{role: :tool} = updated_chain.last_message
      [%ToolResult{} = result] = updated_chain.last_message.tool_results

      assert result.content == [ContentPart.text!("Tool 'nonexistent_tool' not found")]
      assert result.is_error == true
      # Failure count should increment for actual errors
      assert updated_chain.current_failure_count == 1
    end

    test "returns error result when tool not found with edit decision" do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        # Note: No tools added
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Do something"))

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_404",
          name: "missing_tool",
          arguments: %{"original" => "value"}
        })
      ]

      decisions = [%{type: :edit, arguments: %{"edited" => "value"}}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert %Message{role: :tool} = updated_chain.last_message
      [%ToolResult{} = result] = updated_chain.last_message.tool_results

      assert result.content == [ContentPart.text!("Tool 'missing_tool' not found")]
      assert result.is_error == true
      assert updated_chain.current_failure_count == 1
    end

    test "fires callbacks for tool result message", %{hello_world: hello_world} do
      test_pid = self()

      handler = %{
        on_message_processed: fn _chain, tool_msg ->
          send(test_pid, {:message_processed_callback_fired, tool_msg})
        end,
        on_tool_response_created: fn _chain, tool_msg ->
          send(test_pid, {:response_created_callback_fired, tool_msg})
        end
      }

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(hello_world)
        |> LLMChain.add_callback(handler)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello"))

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_cb",
          name: "hello_world",
          arguments: %{}
        })
      ]

      decisions = [%{type: :approve}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      # Verify callbacks were fired
      assert_receive {:message_processed_callback_fired, callback_message}
      assert %Message{role: :tool} = callback_message

      assert_receive {:response_created_callback_fired, callback_message}
      assert %Message{role: :tool} = callback_message

      # Verify the result
      [%ToolResult{} = result] = updated_chain.last_message.tool_results
      assert result.content == [ContentPart.text!("Hello world!")]
    end

    test "resets failure count on successful execution", %{hello_world: hello_world} do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(hello_world)
        |> LLMChain.increment_current_failure_count()
        |> LLMChain.increment_current_failure_count()
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello"))

      assert chain.current_failure_count == 2

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_reset",
          name: "hello_world",
          arguments: %{}
        })
      ]

      decisions = [%{type: :approve}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      # Failure count should be reset after successful execution
      assert updated_chain.current_failure_count == 0
    end

    test "does not increment failure count for rejected tool calls", %{hello_world: hello_world} do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(hello_world)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Say hello"))

      assert chain.current_failure_count == 0

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_reject_no_error",
          name: "hello_world",
          arguments: %{}
        })
      ]

      decisions = [%{type: :reject}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      # Rejection should NOT increment failure count (that's the key fix)
      assert updated_chain.current_failure_count == 0

      [%ToolResult{} = result] = updated_chain.last_message.tool_results
      assert result.is_error == false
    end

    test "increments failure count when tool execution raises exception" do
      error_function =
        Function.new!(%{
          name: "explode",
          description: "Raises an exception",
          function: fn _args, _context -> raise RuntimeError, "Boom!" end
        })

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(error_function)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Explode"))

      assert chain.current_failure_count == 0

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_error",
          name: "explode",
          arguments: %{}
        })
      ]

      decisions = [%{type: :approve}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      # Exception should increment failure count
      assert updated_chain.current_failure_count == 1

      [%ToolResult{} = result] = updated_chain.last_message.tool_results
      assert result.is_error == true
      [content_part] = result.content
      assert content_part.content =~ "ERROR: (RuntimeError) Boom!"
    end

    test "increments failure count only for mixed results with actual errors", %{
      hello_world: hello_world,
      greet: greet
    } do
      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools([hello_world, greet])
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Do multiple things"))

      assert chain.current_failure_count == 0

      tool_calls = [
        ToolCall.new!(%{
          call_id: "call_1",
          name: "hello_world",
          arguments: %{}
        }),
        ToolCall.new!(%{
          call_id: "call_2",
          name: "greet",
          arguments: %{"name" => "Alice"}
        }),
        ToolCall.new!(%{
          call_id: "call_3",
          name: "nonexistent",
          arguments: %{}
        })
      ]

      decisions = [
        %{type: :approve},
        %{type: :reject},
        %{type: :approve}
      ]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      # Should increment because third tool has is_error: true (tool not found)
      assert updated_chain.current_failure_count == 1

      [result1, result2, result3] = updated_chain.last_message.tool_results
      assert result1.is_error == false
      assert result2.is_error == false
      assert result3.is_error == true
    end

    test "approved tool that returns {:interrupt, ...} produces interrupt ToolResult" do
      test_pid = self()

      interrupting_tool =
        Function.new!(%{
          name: "task",
          description: "Runs a sub-agent",
          function: fn _args, _context ->
            {:interrupt, "SubAgent needs approval.",
             %{type: :subagent_hitl, sub_agent_id: "sa-1"}}
          end
        })

      callbacks = %{
        on_tool_interrupted: fn _chain, interrupted ->
          send(test_pid, {:interrupted, interrupted})
        end,
        on_tool_execution_completed: fn _chain, call, _result ->
          send(test_pid, {:completed, call.name})
        end,
        on_tool_execution_started: fn _chain, _call, _func -> :ok end
      }

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools(interrupting_tool)
        |> LLMChain.add_callback(callbacks)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Run task"))

      tool_calls = [
        ToolCall.new!(%{call_id: "call_int", name: "task", arguments: %{}})
      ]

      decisions = [%{type: :approve}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert %Message{role: :tool} = updated_chain.last_message
      [%ToolResult{} = result] = updated_chain.last_message.tool_results

      assert result.is_interrupt == true
      assert result.interrupt_data == %{type: :subagent_hitl, sub_agent_id: "sa-1"}
      assert result.content == [ContentPart.text!("SubAgent needs approval.")]

      # on_tool_interrupted should fire
      assert_receive {:interrupted, [%ToolResult{is_interrupt: true}]}
      # on_tool_execution_completed should NOT fire for interrupted tool
      refute_receive {:completed, "task"}
    end

    test "mix of approved normal tool and approved interrupting tool", %{hello_world: hello_world} do
      test_pid = self()

      interrupting_tool =
        Function.new!(%{
          name: "task",
          description: "Runs a sub-agent",
          function: fn _args, _context ->
            {:interrupt, "Needs approval", %{type: :subagent_hitl}}
          end
        })

      callbacks = %{
        on_tool_interrupted: fn _chain, interrupted ->
          send(test_pid, {:interrupted, interrupted})
        end,
        on_tool_execution_completed: fn _chain, call, _result ->
          send(test_pid, {:completed, call.name})
        end,
        on_tool_execution_started: fn _chain, _call, _func -> :ok end
      }

      chain =
        LLMChain.new!(%{
          llm: ChatOpenAI.new!(%{stream: false}),
          custom_context: %{count: 1}
        })
        |> LLMChain.add_tools([hello_world, interrupting_tool])
        |> LLMChain.add_callback(callbacks)
        |> LLMChain.add_message(Message.new_system!())
        |> LLMChain.add_message(Message.new_user!("Do both"))

      tool_calls = [
        ToolCall.new!(%{call_id: "call_normal", name: "hello_world", arguments: %{}}),
        ToolCall.new!(%{call_id: "call_int", name: "task", arguments: %{}})
      ]

      decisions = [%{type: :approve}, %{type: :approve}]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      [normal_result, interrupt_result] = updated_chain.last_message.tool_results

      # Normal tool completed normally
      assert normal_result.is_interrupt == false
      assert normal_result.is_error == false
      assert normal_result.content == [ContentPart.text!("Hello world!")]

      # Interrupting tool has interrupt flag
      assert interrupt_result.is_interrupt == true
      assert interrupt_result.interrupt_data == %{type: :subagent_hitl}

      # Callbacks: completed fires for normal, interrupted fires for interrupt
      assert_receive {:completed, "hello_world"}
      refute_receive {:completed, "task"}
      assert_receive {:interrupted, [%ToolResult{is_interrupt: true}]}
    end

    # A tool that tells the test it has started, then waits to be released, so
    # a test can see which calls are running at the same moment without timing.
    defp blocking_tool(name, test_pid, opts \\ []) do
      Function.new!(%{
        name: name,
        description: "Blocks until released",
        async: Keyword.get(opts, :async, true),
        function: fn _args, _context ->
          send(test_pid, {:entered, name, self()})

          receive do
            :release -> {:ok, "#{name} done"}
          end
        end
      })
    end

    # A tool that reports it ran and returns at once.
    defp recording_tool(name, test_pid, opts \\ []) do
      Function.new!(%{
        name: name,
        description: "Records that it ran",
        async: Keyword.get(opts, :async, false),
        function: fn args, _context ->
          send(test_pid, {:ran, name, args, self()})
          {:ok, "#{name} ran"}
        end
      })
    end

    defp decided_chain(tools, callbacks \\ %{}) do
      LLMChain.new!(%{llm: ChatOpenAI.new!(%{stream: false})})
      |> LLMChain.add_tools(tools)
      |> LLMChain.add_callback(callbacks)
      |> LLMChain.add_message(Message.new_user!("Go"))
    end

    defp calls_for(names) do
      for name <- names, do: ToolCall.new!(%{call_id: "call_#{name}", name: name, arguments: %{}})
    end

    test "approved async tools run at the same time and keep call order" do
      test_pid = self()
      names = ["first", "second", "third"]
      chain = decided_chain(Enum.map(names, &blocking_tool(&1, test_pid)))
      decisions = Enum.map(names, fn _ -> %{type: :approve} end)

      runner =
        Task.async(fn ->
          LLMChain.execute_tool_calls_with_decisions(chain, calls_for(names), decisions)
        end)

      # All three are running before any is released.
      tool_pids =
        for name <- names do
          assert_receive {:entered, ^name, pid}, 1_000
          pid
        end

      # Release them in reverse, so completion order differs from call order.
      tool_pids |> Enum.reverse() |> Enum.each(&send(&1, :release))

      updated_chain = Task.await(runner)

      assert [first, second, third] = updated_chain.last_message.tool_results

      assert {first.tool_call_id, second.tool_call_id, third.tool_call_id} ==
               {"call_first", "call_second", "call_third"}

      assert first.content == [ContentPart.text!("first done")]
      assert third.content == [ContentPart.text!("third done")]
    end

    test "a mixed batch keeps call order and runs only what was approved or edited" do
      test_pid = self()

      chain =
        decided_chain([
          recording_tool("async_tool", test_pid, async: true),
          recording_tool("sync_tool", test_pid),
          recording_tool("edited_tool", test_pid, async: true),
          recording_tool("rejected_tool", test_pid, async: true)
        ])

      tool_calls =
        calls_for(["async_tool", "sync_tool", "edited_tool", "rejected_tool", "missing"])

      decisions = [
        %{type: :approve},
        %{type: :approve},
        %{type: :edit, arguments: %{"target" => "edited"}},
        %{type: :reject},
        %{type: :approve}
      ]

      updated_chain = LLMChain.execute_tool_calls_with_decisions(chain, tool_calls, decisions)

      assert [async_r, sync_r, edited_r, rejected_r, missing_r] =
               updated_chain.last_message.tool_results

      assert async_r.content == [ContentPart.text!("async_tool ran")]
      assert sync_r.content == [ContentPart.text!("sync_tool ran")]
      assert edited_r.content == [ContentPart.text!("edited_tool ran")]

      assert rejected_r.content == [
               ContentPart.text!("Tool call 'rejected_tool' was rejected by a human reviewer.")
             ]

      assert missing_r.is_error
      assert missing_r.content == [ContentPart.text!("Tool 'missing' not found")]

      assert_received {:ran, "edited_tool", %{"target" => "edited"}, _pid}
      refute_received {:ran, "rejected_tool", _args, _pid}
    end

    test "an approved async call that review refuses is never started" do
      test_pid = self()

      callbacks = %{
        on_tool_call_review: fn _chain, call, _func, %{human_decision: :approve} ->
          if call.name == "refused", do: {:deny, "Policy says no"}, else: :ok
        end,
        on_tool_execution_started: fn _chain, call, _func ->
          send(test_pid, {:started, call.name})
        end
      }

      chain =
        decided_chain(
          [
            recording_tool("allowed", test_pid, async: true),
            recording_tool("refused", test_pid, async: true)
          ],
          callbacks
        )

      decisions = [%{type: :approve}, %{type: :approve}]

      updated_chain =
        LLMChain.execute_tool_calls_with_decisions(
          chain,
          calls_for(["allowed", "refused"]),
          decisions
        )

      assert [_allowed, refused] = updated_chain.last_message.tool_results
      assert refused.content == [ContentPart.text!("Policy says no")]

      assert_received {:started, "allowed"}
      refute_received {:started, "refused"}
      refute_received {:ran, "refused", _args, _pid}
    end

    test ":on_tool_pre_execution fires in the Task for async calls and in the caller for sync" do
      test_pid = self()

      callbacks = %{
        on_tool_pre_execution: fn _chain, call, _func ->
          send(test_pid, {:pre_execution, call.name, self()})
        end
      }

      chain =
        decided_chain(
          [
            recording_tool("async_tool", test_pid, async: true),
            recording_tool("sync_tool", test_pid)
          ],
          callbacks
        )

      LLMChain.execute_tool_calls_with_decisions(
        chain,
        calls_for(["async_tool", "sync_tool"]),
        [%{type: :approve}, %{type: :approve}]
      )

      assert_received {:pre_execution, "async_tool", async_pid}
      assert_received {:ran, "async_tool", _args, ^async_pid}
      refute async_pid == test_pid

      assert_received {:pre_execution, "sync_tool", ^test_pid}
    end

    test "every call that will run is announced before any of them runs" do
      {:ok, log} = Elixir.Agent.start_link(fn -> [] end)
      record = fn entry -> Elixir.Agent.update(log, &[entry | &1]) end

      logging_tool = fn name, async ->
        Function.new!(%{
          name: name,
          description: "Logs that it ran",
          async: async,
          function: fn _args, _context ->
            record.({:ran, name})
            {:ok, "ok"}
          end
        })
      end

      callbacks = %{
        on_tool_execution_started: fn _chain, call, _func -> record.({:started, call.name}) end
      }

      chain =
        decided_chain(
          [logging_tool.("a", true), logging_tool.("b", true), logging_tool.("c", false)],
          callbacks
        )

      LLMChain.execute_tool_calls_with_decisions(
        chain,
        calls_for(["a", "b", "c"]),
        [%{type: :approve}, %{type: :approve}, %{type: :approve}]
      )

      entries = log |> Elixir.Agent.get(& &1) |> Enum.reverse()

      assert Enum.take(entries, 3) == [{:started, "a"}, {:started, "b"}, {:started, "c"}]
      assert entries |> Enum.drop(3) |> Enum.sort() == [{:ran, "a"}, {:ran, "b"}, {:ran, "c"}]
    end

    test "an approved async tool that interrupts still surfaces the interrupt" do
      test_pid = self()

      interrupting_tool =
        Function.new!(%{
          name: "task",
          description: "Runs a sub-agent",
          async: true,
          function: fn _args, _context ->
            {:interrupt, "Needs approval", %{type: :subagent_hitl}}
          end
        })

      callbacks = %{
        on_tool_interrupted: fn _chain, interrupted ->
          send(test_pid, {:interrupted, interrupted})
        end
      }

      chain = decided_chain([interrupting_tool], callbacks)

      updated_chain =
        LLMChain.execute_tool_calls_with_decisions(chain, calls_for(["task"]), [
          %{type: :approve}
        ])

      assert [%ToolResult{is_interrupt: true, interrupt_data: %{type: :subagent_hitl}}] =
               updated_chain.last_message.tool_results

      assert_received {:interrupted, [%ToolResult{is_interrupt: true}]}
    end

    test "an async call's completion callback fires when it finishes, not when the batch does" do
      test_pid = self()

      callbacks = %{
        on_tool_execution_completed: fn _chain, call, _result ->
          send(test_pid, {:completed, call.name})
        end
      }

      chain =
        decided_chain(
          [blocking_tool("slow", test_pid), recording_tool("fast", test_pid, async: true)],
          callbacks
        )

      runner =
        Task.async(fn ->
          LLMChain.execute_tool_calls_with_decisions(chain, calls_for(["slow", "fast"]), [
            %{type: :approve},
            %{type: :approve}
          ])
        end)

      assert_receive {:entered, "slow", slow_pid}, 1_000

      # The slow call is still blocked, so the fast call can only report
      # completion if its callback does not wait for the whole batch.
      assert_receive {:completed, "fast"}, 1_000
      refute_received {:completed, "slow"}

      send(slow_pid, :release)
      updated_chain = Task.await(runner)

      assert_received {:completed, "slow"}

      # Results keep call order although the calls finished in reverse.
      assert [slow, fast] = updated_chain.last_message.tool_results
      assert slow.tool_call_id == "call_slow"
      assert slow.content == [ContentPart.text!("slow done")]
      assert fast.tool_call_id == "call_fast"
      assert fast.content == [ContentPart.text!("fast ran")]
    end

    test "one async_tool_timeout deadline covers the whole async batch" do
      test_pid = self()

      sleeping_tool = fn name, ms ->
        Function.new!(%{
          name: name,
          description: "Sleeps",
          async: true,
          function: fn _args, _context ->
            Process.sleep(ms)
            {:ok, "#{name} done"}
          end
        })
      end

      callbacks = %{
        on_tool_execution_completed: fn _chain, call, _result ->
          send(test_pid, {:completed, call.name})
        end
      }

      # Each call alone finishes inside the timeout, and the second finishes
      # inside a timeout counted again from the first one's reply. Only a
      # deadline shared by the batch expires.
      chain =
        [sleeping_tool.("early", 60), sleeping_tool.("late", 140)]
        |> decided_chain(callbacks)
        |> Map.put(:async_tool_timeout, 100)

      assert {:timeout, {Task, :await_many, _}} =
               catch_exit(
                 LLMChain.execute_tool_calls_with_decisions(chain, calls_for(["early", "late"]), [
                   %{type: :approve},
                   %{type: :approve}
                 ])
               )

      assert_received {:completed, "early"}
      refute_received {:completed, "late"}
    end

    test "killing the caller stops the async tools it started" do
      test_pid = self()
      names = ["first", "second"]
      chain = decided_chain(Enum.map(names, &blocking_tool(&1, test_pid)))

      runner =
        spawn(fn ->
          LLMChain.execute_tool_calls_with_decisions(chain, calls_for(names), [
            %{type: :approve},
            %{type: :approve}
          ])
        end)

      refs =
        for name <- names do
          assert_receive {:entered, ^name, pid}, 1_000
          {Process.monitor(pid), pid}
        end

      Process.exit(runner, :kill)

      for {ref, pid} <- refs do
        assert_receive {:DOWN, ^ref, :process, ^pid, _reason}, 1_000
      end
    end
  end

  describe "add_callback/2" do
    test "appends a callback handler to the list", %{chat: chat} do
      handler1 = %{on_message_processed: fn _chain, _msg -> IO.puts("PROCESSED 1!") end}
      handler2 = %{on_message_processed: fn _chain, _msg -> IO.puts("PROCESSED 2!") end}

      chain =
        %{llm: chat}
        |> LLMChain.new!()
        |> LLMChain.add_callback(handler1)

      assert chain.callbacks == [handler1]

      updated_chain = LLMChain.add_callback(chain, handler2)
      assert updated_chain.callbacks == [handler1, handler2]
    end

    test "appends a callback handler to the chain's LLM", %{chat: chat} do
      handler1 = %{on_llm_new_message: fn %LLMChain{} = _chain, _msg -> IO.puts("MESSAGE 1!") end}
      handler2 = %{on_llm_new_message: fn %LLMChain{} = _chain, _msg -> IO.puts("MESSAGE 2!") end}

      # none to start with
      assert chat.callbacks == []

      chain =
        %{llm: chat}
        |> LLMChain.new!()
        |> LLMChain.add_callback(handler1)
        |> LLMChain.add_callback(handler2)

      assert chain.callbacks == [handler1, handler2]
    end
  end

  # TODO: Sequential chains
  # https://js.langchain.com/docs/modules/chains/sequential_chain

  # TODO: Index related chains
  # https://js.langchain.com/docs/modules/chains/index_related_chains/

  # TODO: Other Chains
  # https://js.langchain.com/docs/modules/chains/other_chains/

  describe "tool interrupts in built-in modes" do
    setup do
      ask_user =
        Function.new!(%{
          name: "ask_user",
          description: "Ask the user a question and wait for the answer",
          parameters_schema: %{
            type: "object",
            properties: %{question: %{type: "string"}},
            required: ["question"]
          },
          function: fn %{"question" => question}, _ctx ->
            {:interrupt, "Waiting for the user to answer.", %{question: question}}
          end
        })

      chain =
        LLMChain.new!(%{llm: ChatOpenAI.new!(%{})})
        |> LLMChain.add_tools(ask_user)
        |> LLMChain.add_message(Message.new_user!("Plan my trip."))

      ask_msg =
        Message.new_assistant!(%{
          tool_calls: [
            ToolCall.new!(%{
              call_id: "call_ask",
              name: "ask_user",
              arguments: %{"question" => "Where to?"}
            })
          ]
        })

      %{chain: chain, ask_msg: ask_msg}
    end

    test "returns the interrupt instead of calling the LLM again", %{
      chain: chain,
      ask_msg: ask_msg
    } do
      expect(ChatOpenAI, :call, 1, fn _model, _messages, _tools -> {:ok, [ask_msg]} end)

      assert {:interrupt, interrupted_chain, interrupt_data} =
               LLMChain.run(chain, mode: :while_needs_response)

      assert interrupt_data == %{question: "Where to?", tool_call_id: "call_ask"}

      assert [_user, _assistant, %Message{role: :tool, tool_results: [result]}] =
               interrupted_chain.messages

      assert %ToolResult{tool_call_id: "call_ask", is_interrupt: true} = result
    end

    test "a later run continues once the user has answered", %{
      chain: chain,
      ask_msg: ask_msg
    } do
      expect(ChatOpenAI, :call, 1, fn _model, _messages, _tools -> {:ok, [ask_msg]} end)

      assert {:interrupt, interrupted_chain, _data} =
               LLMChain.run(chain, mode: :while_needs_response)

      expect(ChatOpenAI, :call, 1, fn _model, _messages, _tools ->
        {:ok, [Message.new_assistant!("Lisbon it is.")]}
      end)

      assert {:ok, final_chain} =
               interrupted_chain
               |> LLMChain.add_message(Message.new_user!("Lisbon."))
               |> LLMChain.run(mode: :while_needs_response)

      assert ContentPart.content_to_string(final_chain.last_message.content) == "Lisbon it is."
    end

    test "run_until_tool_used returns the interrupt before the target tool is used", %{
      chain: chain,
      ask_msg: ask_msg
    } do
      submit =
        Function.new!(%{
          name: "submit",
          description: "Submit the plan",
          function: fn _args, _ctx -> {:ok, "submitted"} end
        })

      expect(ChatOpenAI, :call, 1, fn _model, _messages, _tools -> {:ok, [ask_msg]} end)

      assert {:interrupt, _chain, %{tool_call_id: "call_ask", question: "Where to?"}} =
               chain
               |> LLMChain.add_tools(submit)
               |> LLMChain.run_until_tool_used("submit")
    end
  end

  describe "run_until_tool_used/3 with a failing target tool" do
    setup do
      submit =
        Function.new!(%{
          name: "submit",
          description: "Submit the final plan",
          parameters_schema: %{
            type: "object",
            properties: %{valid: %{type: "boolean"}},
            required: ["valid"]
          },
          function: fn
            %{"valid" => true}, _ctx -> {:ok, "submitted"}
            _args, _ctx -> {:error, "The plan is incomplete."}
          end
        })

      chain =
        %{llm: ChatOpenAI.new!(%{stream: false}), max_retry_count: 2}
        |> LLMChain.new!()
        |> LLMChain.add_tools(submit)
        |> LLMChain.add_message(Message.new_user!("Make a plan and submit it."))

      %{chain: chain}
    end

    defp submit_call(call_id, valid) do
      new_function_calls!([
        ToolCall.new!(%{call_id: call_id, name: "submit", arguments: %{"valid" => valid}})
      ])
    end

    test "returns the error to the model and stops on the successful call", %{chain: chain} do
      test_pid = self()

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, submit_call("call_1", false)}
      end)

      expect(ChatOpenAI, :call, fn _model, messages, _tools ->
        send(test_pid, {:second_call_messages, messages})
        {:ok, submit_call("call_2", true)}
      end)

      assert {:ok, updated_chain, %ToolResult{tool_call_id: "call_2", is_error: false}} =
               LLMChain.run_until_tool_used(chain, "submit")

      assert_received {:second_call_messages, messages}

      assert %Message{role: :tool, tool_results: [%ToolResult{tool_call_id: "call_1"} = failed]} =
               List.last(messages)

      assert failed.is_error
      assert updated_chain.current_failure_count == 0
    end

    test "stops at the chain's failure limit when the target tool keeps failing", %{
      chain: chain
    } do
      expect(ChatOpenAI, :call, 2, fn _model, _messages, _tools ->
        {:ok, submit_call("call_x", false)}
      end)

      assert {:error, _chain, %LangChainError{type: "exceeded_failure_count"}} =
               LLMChain.run_until_tool_used(chain, "submit")
    end

    test "retries when parse_args rejects the arguments of an extraction tool" do
      test_pid = self()

      extract_city =
        Function.new!(%{
          name: "extract_city",
          description: "Record the city the user wants to visit",
          parameters_schema: %{
            type: "object",
            properties: %{city: %{type: "string"}},
            required: ["city"]
          },
          parse_args: fn
            %{"city" => city} when is_binary(city) and city != "" -> {:ok, %{city: city}}
            _args -> {:error, "city must be a non-empty string"}
          end,
          function: fn parsed, _ctx -> {:ok, "recorded", parsed} end
        })

      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok,
         new_function_calls!([
           ToolCall.new!(%{call_id: "call_1", name: "extract_city", arguments: %{"city" => ""}})
         ])}
      end)

      expect(ChatOpenAI, :call, fn _model, messages, _tools ->
        send(test_pid, {:second_call_messages, messages})

        {:ok,
         new_function_calls!([
           ToolCall.new!(%{
             call_id: "call_2",
             name: "extract_city",
             arguments: %{"city" => "Lisbon"}
           })
         ])}
      end)

      assert {:ok, _chain,
              %ToolResult{tool_call_id: "call_2", processed_content: %{city: "Lisbon"}}} =
               %{llm: ChatOpenAI.new!(%{stream: false})}
               |> LLMChain.new!()
               |> LLMChain.add_tools(extract_city)
               |> LLMChain.add_message(Message.new_user!("I want to go to Lisbon."))
               |> LLMChain.run_until_tool_used("extract_city")

      assert_received {:second_call_messages, messages}

      assert %Message{
               role: :tool,
               tool_results: [%ToolResult{tool_call_id: "call_1", is_refusal: true} = refused]
             } = List.last(messages)

      assert ContentPart.parts_to_string(refused.content) == "city must be a non-empty string"
    end

    test "require_tool_success: false stops on any call to the target tool", %{chain: chain} do
      expect(ChatOpenAI, :call, fn _model, _messages, _tools ->
        {:ok, submit_call("call_1", false)}
      end)

      assert {:ok, _chain, %ToolResult{tool_call_id: "call_1", is_error: true}} =
               LLMChain.run_until_tool_used(chain, "submit", require_tool_success: false)
    end
  end
end
