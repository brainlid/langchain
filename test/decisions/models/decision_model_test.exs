defmodule LangChain.Decisions.Models.DecisionModelTest do
  use ExUnit.Case, async: true
  use Mimic
  alias LangChain.Decisions.Answer
  alias LangChain.Decisions.Models.DecisionModel
  alias LangChain.Decisions.DecisionResult
  alias LangChain.Decisions.Models.DecisionCloudflare
  alias LangChain.Decisions.Models.DecisionGoogleAI
  alias LangChain.Decisions.Models.DecisionJev
  alias LangChain.Decisions.Question
  alias LangChain.LangChainError
  alias LangChain.Message.ContentPart
  alias LangChain.TokenUsage

  describe "decide/3" do
    test "dispatches to the model's module" do
      stub(Req, :post, fn _req ->
        {:ok,
         %Req.Response{
           status: 200,
           body: %{
             "model" => "jev-1.14.0",
             "answers" => %{"urgent" => %{"type" => "noul", "noul" => 0.9}},
             "usage" => %{"input_tokens" => 10, "output_tokens" => 1}
           }
         }}
      end)

      model = DecisionJev.new!(%{api_key: "key"})

      assert {:ok, %DecisionResult{answers: %{urgent: %Answer{noul: 0.9}}}} =
               DecisionModel.decide(model, "Checkout is down", %{
                 urgent: Question.noul!("Is it urgent?")
               })
    end
  end

  describe "provider/1" do
    test "returns each model's provider" do
      assert DecisionModel.provider(DecisionJev.new!(%{})) == "typesafe"
      assert DecisionModel.provider(DecisionCloudflare.new!(%{})) == "cloudflare"
      assert DecisionModel.provider(DecisionGoogleAI.new!(%{})) == "google"
    end
  end

  describe "telemetry" do
    setup do
      test_pid = self()
      handler_id = "decision-telemetry-test-#{System.unique_integer([:positive])}"

      :telemetry.attach_many(
        handler_id,
        [
          [:langchain, :decision, :call, :start],
          [:langchain, :decision, :call, :stop]
        ],
        fn event, _measurements, metadata, _config ->
          # Telemetry handlers run in the calling process, so this skips events
          # from tests running concurrently.
          if self() == test_pid, do: send(test_pid, {:telemetry, event, metadata})
        end,
        nil
      )

      on_exit(fn -> :telemetry.detach(handler_id) end)
      :ok
    end

    test "wraps a call in start and stop events" do
      stub(Req, :post, fn _req ->
        {:ok,
         %Req.Response{
           status: 200,
           body: %{
             "model" => "jev-1.14.0",
             "answers" => %{"urgent" => %{"type" => "noul", "noul" => 0.9}},
             "usage" => %{"input_tokens" => 10, "output_tokens" => 1}
           }
         }}
      end)

      model = DecisionJev.new!(%{api_key: "key"})

      {:ok, _result} =
        DecisionModel.decide(model, "Checkout is down", %{
          urgent: Question.noul!("Is it urgent?"),
          team: Question.choice!("Which team?", %{"a" => "A", "b" => "B"})
        })

      assert_received {:telemetry, [:langchain, :decision, :call, :start], start}
      assert start.model == "jev-latest"
      assert start.provider == "typesafe"
      assert start.question_count == 2
      assert start.endpoint == "https://api.typesafe.ai/v1/systemone"
      assert is_binary(start.call_id)

      assert_received {:telemetry, [:langchain, :decision, :call, :stop], stop}
      assert stop.call_id == start.call_id
      assert stop.response_model == "jev-1.14.0"
      assert %TokenUsage{input: 10, output: 1} = stop.token_usage
      assert {:ok, %DecisionResult{}} = stop.result
    end

    test "emits a stop event for a failed call" do
      stub(Req, :post, fn _req -> {:ok, %Req.Response{status: 429, body: ""}} end)
      model = DecisionGoogleAI.new!(%{api_key: "key"})

      {:error, _error} =
        DecisionModel.decide(model, "text", %{urgent: Question.noul!("Is it urgent?")})

      assert_received {:telemetry, [:langchain, :decision, :call, :start], %{provider: "google"}}

      assert_received {:telemetry, [:langchain, :decision, :call, :stop],
                       %{token_usage: nil, result: {:error, %LangChainError{}}}}
    end

    test "reports the Cloudflare URL as the endpoint" do
      stub(Req, :post, fn _req -> {:ok, %Req.Response{status: 500, body: ""}} end)
      model = DecisionCloudflare.new!(%{account_id: "acct", api_key: "token"})

      {:error, _error} =
        DecisionModel.decide(model, "text", %{urgent: Question.noul!("Is it urgent?")})

      assert_received {:telemetry, [:langchain, :decision, :call, :start],
                       %{
                         model: "clef",
                         endpoint:
                           "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef"
                       }}
    end
  end

  describe "prepare_questions/1" do
    test "returns the questions keyed by their wire names" do
      urgent = Question.noul!("Is it urgent?")
      team = Question.choice!("Which team?", %{"a" => "A", "b" => "B"})

      assert {:ok, prepared} =
               DecisionModel.prepare_questions(%{:urgent => urgent, "team" => team})

      assert prepared == %{"urgent" => {:urgent, urgent}, "team" => {"team", team}}
    end

    test "builds questions given as attribute maps" do
      assert {:ok, %{"urgent" => {:urgent, %Question{type: :noul}}}} =
               DecisionModel.prepare_questions(%{
                 urgent: %{type: :noul, instructions: "Is it urgent?"}
               })
    end

    test "returns an error for an invalid question" do
      assert {:error, %LangChainError{type: "invalid_question", message: message}} =
               DecisionModel.prepare_questions(%{urgent: %{type: :noul}})

      assert message =~ "urgent"
    end

    test "returns an error when no questions are given" do
      assert {:error, %LangChainError{type: "invalid_question"}} =
               DecisionModel.prepare_questions(%{})
    end

    test "returns an error when two keys have the same name" do
      question = Question.noul!("Is it urgent?")

      assert {:error, %LangChainError{type: "invalid_question", message: message}} =
               DecisionModel.prepare_questions(%{:urgent => question, "urgent" => question})

      assert message =~ "urgent"
    end
  end

  describe "parse_answers/2" do
    test "keys the answers by the caller's question keys" do
      {:ok, prepared} =
        DecisionModel.prepare_questions(%{
          :urgent => Question.noul!("Is it urgent?"),
          "team" => Question.choice!("Which team?", %{"a" => "A", "b" => "B"})
        })

      api_answers = %{
        "urgent" => %{"type" => "noul", "noul" => 0.7},
        "team" => %{
          "type" => "choice",
          "choice" => "a",
          "probabilities" => %{"a" => 0.6, "b" => 0.4},
          "confidence" => 0.6
        }
      }

      assert {:ok, %{:urgent => %Answer{noul: 0.7}, "team" => %Answer{choice: "a"}}} =
               DecisionModel.parse_answers(api_answers, prepared)
    end

    test "returns an error when an answer can't be parsed" do
      {:ok, prepared} = DecisionModel.prepare_questions(%{urgent: Question.noul!("Is it?")})

      assert {:error, %LangChainError{type: "unexpected_response"}} =
               DecisionModel.parse_answers(%{"urgent" => %{"type" => "other"}}, prepared)
    end
  end

  describe "content_parts?/1" do
    test "is true only for a non-empty list of content parts" do
      assert DecisionModel.content_parts?([ContentPart.text!("hi")])
      refute DecisionModel.content_parts?([])
      refute DecisionModel.content_parts?(["hi"])
      refute DecisionModel.content_parts?("hi")
      refute DecisionModel.content_parts?(%{"ticket" => "hi"})
    end
  end

  describe "mime_type/1" do
    test "returns the MIME type from the part's :media option" do
      assert DecisionModel.mime_type(ContentPart.image!("data", media: :png)) == "image/png"
      assert DecisionModel.mime_type(ContentPart.image!("data", media: :jpg)) == "image/jpeg"
      assert DecisionModel.mime_type(ContentPart.image!("data", media: :jpeg)) == "image/jpeg"
      assert DecisionModel.mime_type(ContentPart.image!("data", media: :webp)) == "image/webp"
      assert DecisionModel.mime_type(ContentPart.file!("data", media: :pdf)) == "application/pdf"

      assert DecisionModel.mime_type(ContentPart.image!("data", media: "image/png")) ==
               "image/png"
    end

    test "returns nil when the media type is missing or unknown" do
      assert DecisionModel.mime_type(ContentPart.image!("data")) == nil
      assert DecisionModel.mime_type(ContentPart.image!("data", media: :bmp)) == nil
    end
  end

  describe "error_type/1" do
    test "types errors by HTTP status" do
      assert DecisionModel.error_type(400) == "bad_request"
      assert DecisionModel.error_type(401) == "authentication_error"
      assert DecisionModel.error_type(403) == "authentication_error"
      assert DecisionModel.error_type(413) == "bad_request"
      assert DecisionModel.error_type(422) == "bad_request"
      assert DecisionModel.error_type(429) == "rate_limited"
      assert DecisionModel.error_type(529) == "overloaded"
      assert DecisionModel.error_type(503) == "server_error"
    end
  end

  describe "post/2" do
    test "returns the response" do
      stub(Req, :post, fn _req -> {:ok, %Req.Response{status: 200, body: %{}}} end)

      assert {:ok, %Req.Response{status: 200}} =
               DecisionModel.post(Req.new(url: "https://example.com"), 2)
    end

    test "returns a timeout error" do
      stub(Req, :post, fn _req -> {:error, %Req.TransportError{reason: :timeout}} end)

      assert {:error, %LangChainError{type: "timeout"}} =
               DecisionModel.post(Req.new(url: "https://example.com"), 2)
    end

    test "retries a closed connection, then gives up" do
      test_pid = self()

      stub(Req, :post, fn _req ->
        send(test_pid, :attempt)
        {:error, %Req.TransportError{reason: :closed}}
      end)

      assert {:error, %LangChainError{type: "retries_exceeded"}} =
               DecisionModel.post(Req.new(url: "https://example.com"), 2)

      assert_received :attempt
      assert_received :attempt
      assert_received :attempt
      refute_received :attempt
    end
  end
end
