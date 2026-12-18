defmodule LangChain.Message.ToolResultTest do
  use ExUnit.Case
  doctest LangChain.Message.ToolResult
  alias LangChain.Message.ToolResult
  alias LangChain.LangChainError
  alias LangChain.Message.ContentPart

  describe "new/1" do
    test "works with minimal attrs" do
      assert {:ok, %ToolResult{} = msg} =
               ToolResult.new(%{tool_call_id: "call_123", content: "OK"})

      assert msg.type == :function
      assert msg.tool_call_id == "call_123"
      assert msg.content == [ContentPart.text!("OK")]
      assert msg.name == nil
      assert msg.display_text == nil
      assert msg.is_error == false
    end

    test "accepts valid input" do
      {:ok, %ToolResult{} = msg} =
        ToolResult.new(%{
          type: :function,
          tool_call_id: "call_123asdf",
          name: "hello_world",
          content: "Hello World!",
          display_text: "Ran hello_world function"
        })

      assert msg.type == :function
      assert msg.name == "hello_world"
      assert msg.content == [ContentPart.text!("Hello World!")]
      assert msg.tool_call_id == "call_123asdf"
      assert msg.display_text == "Ran hello_world function"
    end

    test "accepts display_data" do
      display_data = %{candidates: [%{id: 12, title: "Chapter 3"}, %{id: 15, title: "Chapter 4"}]}

      assert {:ok, %ToolResult{display_data: ^display_data}} =
               ToolResult.new(%{
                 tool_call_id: "call_123",
                 content: "Found 2 matches",
                 display_data: display_data
               })
    end

    test "defaults display_data to nil" do
      assert {:ok, %ToolResult{display_data: nil}} =
               ToolResult.new(%{tool_call_id: "call_123", content: "OK"})
    end

    test "accepts multiple content parts" do
      content_list = [
        ContentPart.text!("Hello World!"),
        ContentPart.text!("Hello World! 2", cache_control: true)
      ]

      {:ok, %ToolResult{} = msg} =
        ToolResult.new(%{
          type: :function,
          tool_call_id: "call_123asdf",
          name: "hello_world",
          content: content_list,
          display_text: "Ran hello_world function"
        })

      assert msg.type == :function
      assert msg.name == "hello_world"
      assert msg.content == content_list
      assert msg.tool_call_id == "call_123asdf"
      assert msg.display_text == "Ran hello_world function"
    end

    test "flags when an error" do
      {:ok, %ToolResult{} = msg} =
        ToolResult.new(%{
          type: :function,
          tool_call_id: "call_123asdf",
          name: "hello_world",
          content: "The world was destroyed before we could say hello",
          display_text: "Failed to run hello_world",
          is_error: true
        })

      assert msg.type == :function
      assert msg.name == "hello_world"

      assert msg.content == [
               ContentPart.text!("The world was destroyed before we could say hello")
             ]

      assert msg.tool_call_id == "call_123asdf"
      assert msg.display_text == "Failed to run hello_world"
      assert msg.is_error == true
    end

    test "defaults is_exception to false with no exception" do
      assert {:ok, %ToolResult{is_exception: false, exception: nil}} =
               ToolResult.new(%{tool_call_id: "call_1", content: "fine"})
    end

    test "accepts a rescued exception and its stacktrace" do
      rescued = {%RuntimeError{message: "boom"}, [{Mod, :fun, 2, [file: ~c"a.ex", line: 1]}]}

      assert {:ok, %ToolResult{} = msg} =
               ToolResult.new(%{
                 tool_call_id: "call_1",
                 content: "ERROR executing tool: boom",
                 is_error: true,
                 is_exception: true,
                 exception: rescued
               })

      assert msg.is_error == true
      assert msg.is_exception == true
      assert msg.exception == rescued
    end

    test "returns errors when invalid" do
      {:error, changeset} =
        ToolResult.new(%{tool_call_id: nil, content: nil})

      assert {"can't be blank", _} = changeset.errors[:tool_call_id]
      assert {"can't be blank", _} = changeset.errors[:content]
    end
  end

  describe "new!/1" do
    test "accepts valid input" do
      %ToolResult{} = result = ToolResult.new!(%{tool_call_id: "call_123", content: "SUCCESS"})
      assert result.tool_call_id == "call_123"
      assert result.content == [ContentPart.text!("SUCCESS")]
    end

    test "raises error when invalid" do
      assert_raise LangChainError, "tool_call_id: can't be blank; content: can't be blank", fn ->
        ToolResult.new!(%{tool_call_id: nil, content: nil})
      end
    end
  end

  describe "is_refusal" do
    test "defaults to false" do
      assert {:ok, %ToolResult{is_refusal: false}} =
               ToolResult.new(%{tool_call_id: "c1", content: "ok"})
    end

    test "a refusal is always an error" do
      assert {:ok, %ToolResult{is_refusal: true, is_error: true}} =
               ToolResult.new(%{tool_call_id: "c1", content: "no", is_refusal: true})

      assert {:ok, %ToolResult{is_refusal: true, is_error: true}} =
               ToolResult.new(%{
                 tool_call_id: "c1",
                 content: "no",
                 is_refusal: true,
                 is_error: false
               })
    end

    test "a rescued exception cannot be a refusal" do
      assert {:error, changeset} =
               ToolResult.new(%{
                 tool_call_id: "c1",
                 content: "boom",
                 is_refusal: true,
                 is_exception: true
               })

      assert {"cannot be set on a rescued exception", _opts} = changeset.errors[:is_refusal]
    end
  end

  describe "interrupt fields" do
    test "is_interrupt defaults to false" do
      {:ok, result} = ToolResult.new(%{tool_call_id: "call_1", content: "OK"})
      assert result.is_interrupt == false
      assert result.interrupt_data == nil
    end

    test "creates with is_interrupt: true and interrupt_data" do
      interrupt_data = %{type: :subagent_hitl, sub_agent_id: "agent-1"}

      result =
        ToolResult.new!(%{
          tool_call_id: "call_1",
          content: "SubAgent requires approval.",
          is_interrupt: true,
          interrupt_data: interrupt_data
        })

      assert result.is_interrupt == true
      assert result.interrupt_data == interrupt_data
      assert result.content == [ContentPart.text!("SubAgent requires approval.")]
    end

    test "interrupt fields survive round-trip" do
      data = %{reason: "approval_needed"}

      {:ok, result} =
        ToolResult.new(%{
          tool_call_id: "call_1",
          content: "paused",
          is_interrupt: true,
          interrupt_data: data
        })

      assert result.is_interrupt == true
      assert result.interrupt_data == data
    end
  end
end
