defmodule LangChain.DecisionModels.DecisionCloudflareTest do
  use ExUnit.Case, async: true
  use Mimic
  alias LangChain.DecisionModels.DecisionCloudflare
  alias LangChain.DecisionModels.DecisionModel
  alias LangChain.Decisions.Answer
  alias LangChain.Decisions.DecisionResult
  alias LangChain.Decisions.Question
  alias LangChain.LangChainError
  alias LangChain.Message.ContentPart
  alias LangChain.TokenUsage

  @decision %{
    "model" => "clef",
    "answers" => %{
      "urgent" => %{"type" => "noul", "noul" => 0.93},
      "severity" => %{
        "type" => "score",
        "score" => 1.7,
        "legend" => %{"0" => "Minor", "1" => "Major", "2" => "Critical"},
        "probabilities" => %{"0" => 0.05, "1" => 0.2, "2" => 0.75},
        "confidence" => 0.75
      }
    },
    "usage" => %{"input_tokens" => 120, "output_tokens" => 0}
  }

  defp questions do
    %{
      urgent: Question.noul!("Is it urgent?"),
      severity: Question.score!("How severe?", ["Minor", "Major", "Critical"])
    }
  end

  defp prepared do
    {:ok, prepared} = DecisionModel.prepare_questions(questions())
    prepared
  end

  describe "new/1" do
    test "defaults to the Clef model" do
      assert {:ok, %DecisionCloudflare{model: "clef"}} = DecisionCloudflare.new(%{})
    end

    test "accepts clef-flash" do
      assert {:ok, %DecisionCloudflare{model: "clef-flash"}} =
               DecisionCloudflare.new(%{model: "clef-flash"})
    end

    test "rejects other models" do
      assert {:error, changeset} = DecisionCloudflare.new(%{model: "llama"})
      assert {_, _} = changeset.errors[:model]
    end
  end

  describe "url/1" do
    test "builds the Workers AI URL from the account and model" do
      model = DecisionCloudflare.new!(%{account_id: "acct", model: "clef-flash"})

      assert DecisionCloudflare.url(model) ==
               {:ok,
                "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef-flash"}
    end

    test "uses the endpoint when set" do
      model = DecisionCloudflare.new!(%{endpoint: "https://gateway.example.com/run"})
      assert DecisionCloudflare.url(model) == {:ok, "https://gateway.example.com/run"}
    end

    test "returns an error when there is no account" do
      stub(LangChain.Config, :resolve, fn :cloudflare_account_id, nil -> nil end)
      model = DecisionCloudflare.new!(%{})

      assert {:error, %LangChainError{type: "invalid_config", message: message}} =
               DecisionCloudflare.url(model)

      assert message =~ "account_id"
    end
  end

  describe "for_api/3" do
    test "sends the input as the state" do
      model = DecisionCloudflare.new!(%{account_id: "acct"})

      assert {:ok, body} = DecisionCloudflare.for_api(model, "Checkout is down", prepared())

      assert body == %{
               "model" => "clef",
               "state" => "Checkout is down",
               "questions" => %{
                 "urgent" => %{"type" => "noul", "instructions" => "Is it urgent?"},
                 "severity" => %{
                   "type" => "score",
                   "instructions" => "How severe?",
                   "criteria" => ["Minor", "Major", "Critical"]
                 }
               }
             }
    end

    test "sends images separately from the text state" do
      model = DecisionCloudflare.new!(%{account_id: "acct"})

      input = [
        ContentPart.text!("Is the package damaged?"),
        ContentPart.image!("cG5n", media: :png),
        ContentPart.text!("Delivered on Monday."),
        ContentPart.image!("d2VicA==", media: :webp)
      ]

      assert {:ok, %{"state" => state, "images" => images}} =
               DecisionCloudflare.for_api(model, input, prepared())

      assert state == "Is the package damaged?\n\nDelivered on Monday."

      assert images == [
               %{"content_type" => "image/png", "base64" => "cG5n"},
               %{"content_type" => "image/webp", "base64" => "d2VicA=="}
             ]
    end

    test "returns an error for unsupported content" do
      model = DecisionCloudflare.new!(%{account_id: "acct"})

      for part <- [
            ContentPart.image_url!("https://example.com/a.png"),
            ContentPart.image!("data", media: :gif),
            ContentPart.file!("data", media: :pdf)
          ] do
        assert {:error, %LangChainError{type: "unsupported_input"}} =
                 DecisionCloudflare.for_api(model, [part], prepared())
      end
    end
  end

  describe "decide/3" do
    test "returns the answers from the Workers AI result envelope" do
      expect(Req, :post, fn req ->
        assert req.url ==
                 URI.parse(
                   "https://api.cloudflare.com/client/v4/accounts/acct/ai/run/@cf/cloudflare/clef"
                 )

        assert req.options[:auth] == {:bearer, "token"}
        assert %{"model" => "clef", "state" => "Checkout is down"} = req.options[:json]

        {:ok,
         %Req.Response{
           status: 200,
           body: %{"result" => @decision, "success" => true, "errors" => [], "messages" => []}
         }}
      end)

      model = DecisionCloudflare.new!(%{account_id: "acct", api_key: "token"})

      assert {:ok, %DecisionResult{} = result} =
               DecisionCloudflare.decide(model, "Checkout is down", questions())

      assert result.model == "clef"
      assert %{urgent: %Answer{type: :noul, noul: 0.93, confidence: nil}} = result.answers
      assert %{severity: %Answer{type: :score, score: 1.7}} = result.answers
      assert %TokenUsage{input: 120, output: 0} = result.usage
    end

    test "skips auth when there is no API token" do
      expect(LangChain.Config, :resolve, fn :cloudflare_api_key, nil -> nil end)

      expect(Req, :post, fn req ->
        assert req.options[:auth] == nil
        {:ok, %Req.Response{status: 200, body: @decision}}
      end)

      model = DecisionCloudflare.new!(%{endpoint: "http://localhost:30000/v1/systemone"})
      assert {:ok, _} = DecisionCloudflare.decide(model, "text", questions())
    end

    test "merges req_config into the request" do
      expect(Req, :post, fn req ->
        assert Req.Request.get_header(req, "cf-aig-authorization") == ["Bearer gateway"]
        assert req.options[:auth] == {:bearer, "token"}
        {:ok, %Req.Response{status: 200, body: @decision}}
      end)

      model =
        DecisionCloudflare.new!(%{
          account_id: "acct",
          api_key: "token",
          req_config: %{headers: [{"cf-aig-authorization", "Bearer gateway"}]}
        })

      assert {:ok, _} = DecisionCloudflare.decide(model, "text", questions())
    end

    test "accepts an unwrapped response" do
      stub(Req, :post, fn _req -> {:ok, %Req.Response{status: 200, body: @decision}} end)
      model = DecisionCloudflare.new!(%{account_id: "acct", api_key: "token"})

      assert {:ok, %DecisionResult{model: "clef"}} =
               DecisionCloudflare.decide(model, "Checkout is down", questions())
    end

    test "returns the error messages from the envelope" do
      stub(Req, :post, fn _req ->
        {:ok,
         %Req.Response{
           status: 400,
           body: %{
             "success" => false,
             "errors" => [%{"code" => 5006, "message" => "questions: too many properties"}],
             "result" => nil
           }
         }}
      end)

      model = DecisionCloudflare.new!(%{account_id: "acct", api_key: "token"})

      assert {:error, %LangChainError{type: "bad_request", message: message}} =
               DecisionCloudflare.decide(model, "Checkout is down", questions())

      assert message =~ "5006: questions: too many properties"
    end

    test "returns an error for a failed envelope with a 200 status" do
      stub(Req, :post, fn _req ->
        {:ok,
         %Req.Response{
           status: 200,
           body: %{"success" => false, "errors" => [%{"code" => 3040, "message" => "Capacity"}]}
         }}
      end)

      model = DecisionCloudflare.new!(%{account_id: "acct", api_key: "token"})

      assert {:error, %LangChainError{type: "api_error", message: message}} =
               DecisionCloudflare.decide(model, "Checkout is down", questions())

      assert message =~ "3040: Capacity"
    end

    test "rejects box questions without calling the API" do
      reject(Req, :post, 1)
      model = DecisionCloudflare.new!(%{account_id: "acct", api_key: "token"})

      assert {:error, %LangChainError{type: "invalid_question", message: message}} =
               DecisionCloudflare.decide(model, "text", %{logo: Question.box!("Where?")})

      assert message =~ ":box"
    end
  end

  describe "live calls" do
    @describetag live_call: true, live_cloudflare: true

    test "answers each question type" do
      model =
        DecisionCloudflare.new!(%{
          account_id: System.fetch_env!("CLOUDFLARE_ACCOUNT_ID"),
          api_key: System.fetch_env!("CLOUDFLARE_AI_API_TOKEN"),
          model: "clef-flash"
        })

      assert {:ok, %DecisionResult{answers: answers, usage: %TokenUsage{}}} =
               DecisionCloudflare.decide(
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
