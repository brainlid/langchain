defmodule LangChain.Message.ToolResult do
  @moduledoc """
  Represents a the result of running a requested tool. The LLM's requests a tool
  use through a `ToolCall`. A `ToolResult` returns the answer or result from the
  application back to the AI.

  ## Content
  The `content` is a list of `LangChain.Message.ContentPart` structs returned to
  the LLM as the result. It can hold text, images, and other multi-modal parts.

  `new/1` and `new!/1` also accept a string or a single `ContentPart` and convert
  it to a list of content parts. Code that sets `content` directly on the struct,
  as in `%ToolResult{result | content: ...}`, skips that conversion and must
  supply the list itself, for example `[ContentPart.text!("done")]`. Some chat
  model encoders accept only content parts and raise on a string.

  ## Processed Content
  The `processed_content` field is optional. When you want to keep the results
  of the Elixir function call as a native Elixir data structure,
  `processed_content` can hold it.

  ## Display Data
  The `display_data` field is optional structured data a UI uses to show the
  result, such as the items a search tool found or the record it picked.
  `display_text` labels a result with a single string; `display_data` is for a
  result a UI shows as more than a label, such as a list of candidates to choose
  from.

  It is never sent to the LLM, and it is separate from `processed_content`,
  which holds the tool's native result for the application's own code. A tool
  sets it by returning a `%ToolResult{}` (see `LangChain.Function`). The tool
  decides its shape, so a UI matches on the tool's name to read it.

  `display_data` is virtual, so a result restored from storage has
  `display_data: nil`. An application that shows it after a reload stores it
  itself, for example from the `:on_tool_execution_completed` callback, so keep
  it to data that encodes as JSON.

  Advanced use: You can use the `options` field for LLM-specific features like
  cache control.

  ## Errors and rescued exceptions

  `is_error` marks any failed result: a tool that returned `{:error, reason}`, a
  tool call naming a tool that doesn't exist, a rejected human review, or a tool
  that raised.

  `is_exception` narrows that to results where LangChain rescued an exception, and
  `exception` holds the `{exception, stacktrace}` pair it rescued. The exception is
  never sent to the LLM — only the formatted message in `content` is — and it is
  never persisted: `exception` is a virtual field, so a result restored from
  storage carries `is_exception: true` with `exception: nil`. Code that needs the
  exception itself should read it during the run, most conveniently through the
  `:on_tool_execution_exception` callback.

  Because `content` carries LangChain's formatted exception message and source
  location, tools should not put secrets in exception messages.

  ## Refusals

  `is_refusal` narrows `is_error` to a call that was turned down before it changed
  anything, so resending a corrected call is safe. A refusal is always also an
  error, so every check of `is_error` still sees it as one. LangChain sets it for
  arguments the required-key check or a `:parse_args` parser turned down, for a
  call naming a tool that doesn't exist, and for a rejected human review reported
  as an error. A tool sets it on a `ToolResult` it returns, and should do so only
  when it has written nothing.

  A rescued exception is never a refusal: code that raised may have done part of
  its work. A refusal is also not a review denial. A call turned away by an
  `:on_tool_call_review` handler reports `is_error: false`, because it is a
  decision about the call, not a fault in it.

  ## Message expansion

  `message_expansion` holds a `LangChain.MessageExpansion`: a request to insert
  messages into the conversation before the next LLM call, and to trim what this
  result keeps once they are in. It is applied by
  `LangChain.Chains.LLMChain.Mode.Steps.expand_tool_results/2`, so it does
  nothing under a mode that does not compose that step. Like `interrupt_data` it
  is virtual: it is never sent to the LLM and does not survive storage, which is
  what keeps a restored conversation from inserting the same material twice.

  To do this, the Elixir function's result should be a `{:ok, "String response
  for LLM", native_elixir_data}`. See `LangChain.Function` for details and
  examples.
  """
  use Ecto.Schema
  import Ecto.Changeset
  alias __MODULE__
  alias LangChain.LangChainError
  alias LangChain.Utils

  @primary_key false
  embedded_schema do
    field :type, Ecto.Enum, values: [:function], default: :function
    # When a unique ID is given for a ToolCall, the same ID is used in the
    # return to the a response to a specific request.
    field :tool_call_id, :string
    # the name of the tool that was run.
    field :name, :string
    # the content returned to the LLM/AI: a list of ContentParts. `new/1` converts
    # a given string; a direct struct update must supply the list itself.
    field :content, :any, virtual: true
    # optional stored results of tool result
    field :processed_content, :any, virtual: true
    # Text to display in a UI for the result. Optional.
    field :display_text, :string
    # Structured data for a UI to display the result with. Not sent to the LLM,
    # virtual only.
    field :display_data, :any, virtual: true
    # flag if the result is an error
    field :is_error, :boolean, default: false
    # flag if the result came from an exception LangChain rescued
    field :is_exception, :boolean, default: false
    # flag if the call was turned down before it changed anything. Always also
    # an error.
    field :is_refusal, :boolean, default: false
    # the rescued `{exception, stacktrace}`. Not sent to the LLM, virtual only, and
    # absent from a result restored from storage even when `is_exception` is true.
    field :exception, :any, virtual: true
    # flag indicating this tool result represents a paused/interrupted tool
    field :is_interrupt, :boolean, default: false
    # opaque interrupt data (not sent to LLM, virtual only)
    field :interrupt_data, :any, virtual: true
    # a `LangChain.MessageExpansion` this result asks to have applied to the
    # conversation before the next LLM call. Not sent to the LLM, virtual only.
    field :message_expansion, :any, virtual: true
    # options potentially LLM specific (i.e. cache control for Anthropic)
    field :options, :any, virtual: true
  end

  @type t :: %ToolResult{}

  @update_fields [
    :type,
    :tool_call_id,
    :name,
    :content,
    :processed_content,
    :display_text,
    :display_data,
    :is_error,
    :is_exception,
    :is_refusal,
    :exception,
    :is_interrupt,
    :interrupt_data,
    :message_expansion,
    :options
  ]
  @create_fields @update_fields
  @required_fields [:type, :tool_call_id, :content]

  @doc """
  Build a new ToolResult and return an `:ok`/`:error` tuple with the result.
  """
  @spec new(attrs :: map()) :: {:ok, t()} | {:error, Ecto.Changeset.t()}
  def new(attrs \\ %{}) do
    %ToolResult{}
    |> cast(attrs, @create_fields)
    |> Utils.migrate_to_content_parts()
    |> common_validations()
    |> apply_action(:insert)
  end

  @doc """
  Build a new ToolResult and return it or raise an error if invalid.
  """
  @spec new!(attrs :: map()) :: t() | no_return()
  def new!(attrs \\ %{}) do
    case new(attrs) do
      {:ok, message} ->
        message

      {:error, changeset} ->
        raise LangChainError, changeset
    end
  end

  defp common_validations(changeset) do
    changeset
    |> validate_required(@required_fields)
    |> validate_refusal()
  end

  defp validate_refusal(changeset) do
    cond do
      get_field(changeset, :is_refusal) != true ->
        changeset

      get_field(changeset, :is_exception) == true ->
        add_error(changeset, :is_refusal, "cannot be set on a rescued exception")

      true ->
        put_change(changeset, :is_error, true)
    end
  end
end
