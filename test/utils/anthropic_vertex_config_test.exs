defmodule LangChain.Utils.AnthropicVertexConfigTest do
  use ExUnit.Case, async: true

  alias Ecto.Changeset
  alias LangChain.LangChainError
  alias LangChain.Utils.AnthropicVertexConfig

  defp vertex_config(attrs) do
    %AnthropicVertexConfig{}
    |> AnthropicVertexConfig.changeset(attrs)
    |> Changeset.apply_action(:insert)
  end

  describe "changeset/2" do
    test "defaults to the global region and the Vertex anthropic_version" do
      assert {:ok,
              %AnthropicVertexConfig{region: "global", anthropic_version: "vertex-2023-10-16"}} =
               vertex_config(%{project_id: "my-project", access_token: fn -> "token" end})
    end

    test "requires project_id and access_token" do
      assert {:error, changeset} = vertex_config(%{})
      assert {"can't be blank", _} = changeset.errors[:project_id]
      assert {"can't be blank", _} = changeset.errors[:access_token]
    end

    test "rejects an access_token that is not a function without arguments" do
      for invalid <- ["token", fn _ -> "token" end] do
        assert {:error, changeset} =
                 vertex_config(%{project_id: "my-project", access_token: invalid})

        assert {"must be a function that takes no arguments and returns the token", _} =
                 changeset.errors[:access_token]
      end
    end
  end

  describe "url/2" do
    setup do
      {:ok, vertex} =
        vertex_config(%{project_id: "my-project", access_token: fn -> "token" end})

      %{vertex: vertex}
    end

    test "uses the global host and rawPredict", %{vertex: vertex} do
      assert AnthropicVertexConfig.url(vertex, model: "claude-haiku-5-5", stream: false) ==
               "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/publishers/anthropic/models/claude-haiku-5-5:rawPredict"
    end

    test "uses streamRawPredict when streaming", %{vertex: vertex} do
      assert AnthropicVertexConfig.url(vertex, model: "claude-haiku-5-5", stream: true) ==
               "https://aiplatform.googleapis.com/v1/projects/my-project/locations/global/publishers/anthropic/models/claude-haiku-5-5:streamRawPredict"
    end

    test "uses the multi-region host for us and eu", %{vertex: vertex} do
      us_vertex = %{vertex | region: "us"}
      eu_vertex = %{vertex | region: "eu"}

      assert AnthropicVertexConfig.url(us_vertex, model: "claude-haiku-5-5", stream: false) ==
               "https://aiplatform.us.rep.googleapis.com/v1/projects/my-project/locations/us/publishers/anthropic/models/claude-haiku-5-5:rawPredict"

      assert AnthropicVertexConfig.url(eu_vertex, model: "claude-haiku-5-5", stream: true) ==
               "https://aiplatform.eu.rep.googleapis.com/v1/projects/my-project/locations/eu/publishers/anthropic/models/claude-haiku-5-5:streamRawPredict"
    end

    test "puts a regional location in the host", %{vertex: vertex} do
      vertex = %{vertex | region: "us-east5"}

      assert AnthropicVertexConfig.url(vertex, model: "claude-haiku-5-5", stream: false) ==
               "https://us-east5-aiplatform.googleapis.com/v1/projects/my-project/locations/us-east5/publishers/anthropic/models/claude-haiku-5-5:rawPredict"
    end
  end

  test "authorization/1 asks the access_token function for a token on every call" do
    counter = :counters.new(1, [])

    {:ok, vertex} =
      vertex_config(%{
        project_id: "my-project",
        access_token: fn ->
          :counters.add(counter, 1, 1)
          "token-#{:counters.get(counter, 1)}"
        end
      })

    assert AnthropicVertexConfig.authorization(vertex) == "Bearer token-1"
    assert AnthropicVertexConfig.authorization(vertex) == "Bearer token-2"
  end

  test "authorization/1 raises an authentication error when the access_token function raises" do
    {:ok, vertex} =
      vertex_config(%{project_id: "my-project", access_token: fn -> raise "no credentials" end})

    error = assert_raise LangChainError, fn -> AnthropicVertexConfig.authorization(vertex) end
    assert error.type == "authentication_error"
    assert error.message == "Failed to get the Vertex AI access token: no credentials"
  end

  test "authorization/1 raises an authentication error without the value when it is not a string" do
    {:ok, vertex} =
      vertex_config(%{project_id: "my-project", access_token: fn -> {:ok, "secret-token"} end})

    error = assert_raise LangChainError, fn -> AnthropicVertexConfig.authorization(vertex) end
    assert error.type == "authentication_error"
    refute error.message =~ "secret-token"
  end

  test "authorization/1 raises an authentication error when the access_token function returns an empty string" do
    {:ok, vertex} =
      vertex_config(%{project_id: "my-project", access_token: fn -> "" end})

    error = assert_raise LangChainError, fn -> AnthropicVertexConfig.authorization(vertex) end
    assert error.type == "authentication_error"
  end
end
