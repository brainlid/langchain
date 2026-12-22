defmodule LangChain.DecisionModels.DecisionGoogleAITest do
  use ExUnit.Case, async: true
  use Mimic
  alias LangChain.DecisionModels.DecisionGoogleAI
  alias LangChain.DecisionModels.DecisionModel
  alias LangChain.Decisions.Answer
  alias LangChain.Decisions.DecisionResult
  alias LangChain.Decisions.Question
  alias LangChain.LangChainError
  alias LangChain.Message.ContentPart
  alias LangChain.TokenUsage

  @success_body %{
    "answers" => %{
      "is_damaged" => %{"type" => "noul", "noul" => 0.99, "confidence" => 0.99},
      "team" => %{
        "type" => "choice",
        "choice" => "shipping",
        "probabilities" => %{"billing" => 0.1, "shipping" => 0.9},
        "confidence" => 0.9
      }
    },
    "usage" => %{
      "total_input_tokens" => 100,
      "input_tokens_by_modality" => [%{"modality" => "text", "tokens" => 100}],
      "total_output_tokens" => 0,
      "total_tokens" => 100
    }
  }

  defp questions do
    %{
      is_damaged: Question.noul!("Did the item arrive damaged?"),
      team: Question.choice!("Which team?", %{"billing" => "Payments", "shipping" => "Delivery"})
    }
  end

  defp prepared(questions \\ questions()) do
    {:ok, prepared} = DecisionModel.prepare_questions(questions)
    prepared
  end

  describe "new/1" do
    test "has defaults for the Gemini API" do
      assert {:ok, %DecisionGoogleAI{} = model} = DecisionGoogleAI.new(%{})
      assert model.endpoint == "https://generativelanguage.googleapis.com/v1beta/decisions"
      assert model.model == "gemini-decision-1"
    end
  end

  describe "for_api/3" do
    test "sends a text input and the questions" do
      model = DecisionGoogleAI.new!(%{})

      assert {:ok, body} = DecisionGoogleAI.for_api(model, "The mug arrived cracked.", prepared())

      assert body == %{
               "model" => "gemini-decision-1",
               "input" => "The mug arrived cracked.",
               "questions" => %{
                 "is_damaged" => %{
                   "type" => "noul",
                   "instructions" => "Did the item arrive damaged?"
                 },
                 "team" => %{
                   "type" => "choice",
                   "instructions" => "Which team?",
                   "criteria" => %{"billing" => "Payments", "shipping" => "Delivery"}
                 }
               }
             }
    end

    test "sends yes/no descriptions as true_description and false_description" do
      model = DecisionGoogleAI.new!(%{})

      questions = %{
        is_damaged: Question.noul!("Damaged?", true: "Broken or cracked", false: "Intact")
      }

      assert {:ok, %{"questions" => %{"is_damaged" => question}}} =
               DecisionGoogleAI.for_api(model, "text", prepared(questions))

      assert question["criteria"] == %{
               "true_description" => "Broken or cracked",
               "false_description" => "Intact"
             }
    end

    test "sends a map input as JSON text" do
      model = DecisionGoogleAI.new!(%{})

      assert {:ok, %{"input" => input}} =
               DecisionGoogleAI.for_api(model, %{"ticket" => "Cracked mug"}, prepared())

      assert Jason.decode!(input) == %{"ticket" => "Cracked mug"}
    end

    test "sends content parts as content blocks" do
      model = DecisionGoogleAI.new!(%{})

      input = [
        ContentPart.text!("Customer photo:\n"),
        ContentPart.image!("aW1hZ2U=", media: :jpeg),
        ContentPart.image_url!("https://example.com/box.png", media: :png),
        ContentPart.file!("cGRm", media: :pdf),
        ContentPart.file!("YXVkaW8=", media: "audio/mp3"),
        ContentPart.file_url!("https://www.youtube.com/watch?v=abc", media: "video/mp4")
      ]

      assert {:ok, %{"input" => blocks}} = DecisionGoogleAI.for_api(model, input, prepared())

      assert blocks == [
               %{"type" => "text", "text" => "Customer photo:\n"},
               %{"type" => "image", "data" => "aW1hZ2U=", "mime_type" => "image/jpeg"},
               %{
                 "type" => "image",
                 "uri" => "https://example.com/box.png",
                 "mime_type" => "image/png"
               },
               %{"type" => "document", "data" => "cGRm", "mime_type" => "application/pdf"},
               %{"type" => "audio", "data" => "YXVkaW8=", "mime_type" => "audio/mp3"},
               %{
                 "type" => "video",
                 "uri" => "https://www.youtube.com/watch?v=abc",
                 "mime_type" => "video/mp4"
               }
             ]
    end

    test "returns an error for a file without a supported media type" do
      model = DecisionGoogleAI.new!(%{})

      assert {:error, %LangChainError{type: "unsupported_input"}} =
               DecisionGoogleAI.for_api(model, [ContentPart.file!("data")], prepared())

      assert {:error, %LangChainError{type: "unsupported_input"}} =
               DecisionGoogleAI.for_api(
                 model,
                 [ContentPart.file!("data", media: "text/csv")],
                 prepared()
               )
    end

    test "returns an error for an image without a media type" do
      model = DecisionGoogleAI.new!(%{})

      assert {:error, %LangChainError{type: "unsupported_input"}} =
               DecisionGoogleAI.for_api(model, [ContentPart.image!("data")], prepared())
    end
  end

  describe "decide/3" do
    test "returns the answers and usage" do
      expect(Req, :post, fn req ->
        assert req.url ==
                 URI.parse("https://generativelanguage.googleapis.com/v1beta/decisions")

        assert Req.Request.get_header(req, "x-goog-api-key") == ["key"]
        assert %{"model" => "gemini-decision-1"} = req.options[:json]
        {:ok, %Req.Response{status: 200, body: @success_body}}
      end)

      model = DecisionGoogleAI.new!(%{api_key: "key"})

      assert {:ok, %DecisionResult{} = result} =
               DecisionGoogleAI.decide(model, "The mug arrived cracked.", questions())

      assert %{is_damaged: %Answer{type: :noul, noul: 0.99, confidence: 0.99}} = result.answers
      assert %{team: %Answer{type: :choice, choice: "shipping"}} = result.answers

      assert %TokenUsage{input: 100, output: 0, raw: %{"total_tokens" => 100}} = result.usage
    end

    test "returns the API's error message" do
      stub(Req, :post, fn _req ->
        {:ok,
         %Req.Response{
           status: 400,
           body: %{
             "error" => %{
               "code" => 400,
               "message" => "Too many questions",
               "status" => "INVALID_ARGUMENT"
             }
           }
         }}
      end)

      model = DecisionGoogleAI.new!(%{api_key: "key"})

      assert {:error, %LangChainError{type: "bad_request", message: message}} =
               DecisionGoogleAI.decide(model, "text", questions())

      assert message =~ "Too many questions"
    end

    test "returns a rate limit error" do
      stub(Req, :post, fn _req ->
        {:ok,
         %Req.Response{
           status: 429,
           body: %{"error" => %{"code" => 429, "message" => "Quota exceeded"}}
         }}
      end)

      model = DecisionGoogleAI.new!(%{api_key: "key"})

      assert {:error, %LangChainError{type: "rate_limited"}} =
               DecisionGoogleAI.decide(model, "text", questions())
    end

    test "merges req_config into the request" do
      expect(Req, :post, fn req ->
        assert req.options[:connect_options] == [timeout: 1_234]
        assert Req.Request.get_header(req, "x-goog-api-key") == ["key"]
        {:ok, %Req.Response{status: 429, body: %{"error" => %{"message" => "Quota exceeded"}}}}
      end)

      model =
        DecisionGoogleAI.new!(%{api_key: "key", req_config: %{connect_options: [timeout: 1_234]}})

      assert {:error, %LangChainError{type: "rate_limited"}} =
               DecisionGoogleAI.decide(model, "text", questions())
    end

    test "returns an error for input that can't be encoded as JSON" do
      reject(Req, :post, 1)
      model = DecisionGoogleAI.new!(%{api_key: "key"})

      assert {:error, %LangChainError{type: "unsupported_input", message: message}} =
               DecisionGoogleAI.decide(model, %{caller: self()}, questions())

      assert message =~ "JSON"
    end

    test "rejects box questions without calling the API" do
      reject(Req, :post, 1)
      model = DecisionGoogleAI.new!(%{api_key: "key"})

      assert {:error, %LangChainError{type: "invalid_question"}} =
               DecisionGoogleAI.decide(model, "text", %{logo: Question.box!("Where?")})
    end
  end

  describe "live calls" do
    @describetag live_call: true, live_google_ai: true

    test "answers each question type" do
      model = DecisionGoogleAI.new!(%{})

      assert {:ok, %DecisionResult{answers: answers, usage: %TokenUsage{}}} =
               DecisionGoogleAI.decide(
                 model,
                 "Checkout has been failing for every customer for the last hour.",
                 %{
                   urgent: Question.noul!("Is this support request urgent?"),
                   team:
                     Question.choice!("Which team should handle this?", %{
                       "billing" => "Payment or subscription issues",
                       "technical" => "Bugs or integration problems"
                     }),
                   severity: Question.score!("How severe is it?", ["Minor", "Major", "Critical"])
                 }
               )

      assert %{urgent: %Answer{type: :noul, noul: noul}} = answers
      assert noul > 0.5
      assert %{team: %Answer{type: :choice, choice: "technical"}} = answers
      assert %{severity: %Answer{type: :score}} = answers
    end
  end
end
