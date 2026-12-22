defmodule LangChain.DecisionModels.DecisionJevTest do
  use ExUnit.Case, async: true
  use Mimic
  alias LangChain.DecisionModels.DecisionJev
  alias LangChain.Decisions.Answer
  alias LangChain.Decisions.DecisionResult
  alias LangChain.Decisions.Question
  alias LangChain.LangChainError
  alias LangChain.Message.ContentPart
  alias LangChain.TokenUsage

  @success_body %{
    "model" => "jev-1.14.0",
    "answers" => %{
      "urgent" => %{"type" => "noul", "noul" => 0.99},
      "team" => %{
        "type" => "choice",
        "choice" => "technical",
        "confidence" => 1.0,
        "probabilities" => %{"billing" => 0.0, "technical" => 1.0}
      }
    },
    "usage" => %{"input_tokens" => 428, "output_tokens" => 73}
  }

  defp questions do
    %{
      urgent: Question.noul!("Is it urgent?"),
      team: Question.choice!("Which team?", %{"billing" => "Payments", "technical" => "Bugs"})
    }
  end

  describe "new/1" do
    test "has defaults for the TypeSafe API" do
      assert {:ok, %DecisionJev{} = model} = DecisionJev.new(%{})
      assert model.endpoint == "https://api.typesafe.ai/v1/systemone"
      assert model.model == "jev-latest"
      assert model.long_context == false
    end

    test "accepts settings" do
      assert {:ok, model} =
               DecisionJev.new(%{
                 endpoint: "http://localhost:30000/v1/systemone",
                 model: "Cloudflare/clef",
                 api_key: "key",
                 long_context: true,
                 receive_timeout: 1_000,
                 retry_count: 0
               })

      assert model.endpoint == "http://localhost:30000/v1/systemone"
      assert model.model == "Cloudflare/clef"
      assert model.api_key == "key"
      assert model.long_context == true
      assert model.receive_timeout == 1_000
      assert model.retry_count == 0
    end
  end

  describe "for_api/3" do
    test "sends a text input as the state" do
      model = DecisionJev.new!(%{})
      {:ok, prepared} = LangChain.DecisionModels.DecisionModel.prepare_questions(questions())

      assert {:ok, body} = DecisionJev.for_api(model, "Checkout is down", prepared)

      assert body == %{
               "model" => "jev-latest",
               "state" => "Checkout is down",
               "questions" => %{
                 "urgent" => %{"type" => "noul", "instructions" => "Is it urgent?"},
                 "team" => %{
                   "type" => "choice",
                   "instructions" => "Which team?",
                   "criteria" => %{"billing" => "Payments", "technical" => "Bugs"}
                 }
               }
             }
    end

    test "sends a map input as JSON state" do
      model = DecisionJev.new!(%{})
      {:ok, prepared} = LangChain.DecisionModels.DecisionModel.prepare_questions(questions())

      assert {:ok, %{"state" => %{"ticket" => "Checkout is down"}}} =
               DecisionJev.for_api(model, %{"ticket" => "Checkout is down"}, prepared)
    end

    test "sends images as assets referenced from the state" do
      model = DecisionJev.new!(%{})
      {:ok, prepared} = LangChain.DecisionModels.DecisionModel.prepare_questions(questions())

      input = [
        ContentPart.text!("The photo the customer sent:"),
        ContentPart.image!("cG5nZGF0YQ==", media: :png),
        ContentPart.image!("anBlZ2RhdGE=", media: "image/jpeg")
      ]

      assert {:ok, %{"state" => state, "assets" => assets}} =
               DecisionJev.for_api(model, input, prepared)

      assert [png_ref, jpeg_ref] =
               Enum.map(["cG5nZGF0YQ==", "anBlZ2RhdGE="], fn data ->
                 Enum.find_value(assets, fn {ref, asset} ->
                   if asset["data_base64"] == data, do: ref
                 end)
               end)

      assert assets[png_ref] == %{
               "type" => "image",
               "data_base64" => "cG5nZGF0YQ==",
               "format" => "png"
             }

      assert assets[jpeg_ref]["format"] == "jpeg"
      assert state == "The photo the customer sent:\n\n#{png_ref}\n\n#{jpeg_ref}"
    end

    test "returns an error for an image type Jev doesn't support" do
      model = DecisionJev.new!(%{})
      {:ok, prepared} = LangChain.DecisionModels.DecisionModel.prepare_questions(questions())

      assert {:error, %LangChainError{type: "unsupported_input", message: message}} =
               DecisionJev.for_api(model, [ContentPart.image!("data", media: :webp)], prepared)

      assert message =~ "image/webp"
    end

    test "returns an error for image URLs and files" do
      model = DecisionJev.new!(%{})
      {:ok, prepared} = LangChain.DecisionModels.DecisionModel.prepare_questions(questions())

      assert {:error, %LangChainError{type: "unsupported_input"}} =
               DecisionJev.for_api(
                 model,
                 [ContentPart.image_url!("https://example.com/a.png")],
                 prepared
               )

      assert {:error, %LangChainError{type: "unsupported_input"}} =
               DecisionJev.for_api(model, [ContentPart.file!("data", media: :pdf)], prepared)
    end
  end

  describe "decide/3" do
    test "returns the answers, model and usage" do
      expect(Req, :post, fn req ->
        assert req.url == URI.parse("https://api.typesafe.ai/v1/systemone")
        assert req.options[:auth] == {:bearer, "key"}
        assert %{"state" => "Checkout is down"} = req.options[:json]
        {:ok, %Req.Response{status: 200, body: @success_body}}
      end)

      model = DecisionJev.new!(%{api_key: "key"})

      assert {:ok, %DecisionResult{} = result} =
               DecisionJev.decide(model, "Checkout is down", questions())

      assert result.model == "jev-1.14.0"
      assert %{urgent: %Answer{type: :noul, noul: 0.99}} = result.answers
      assert %{team: %Answer{type: :choice, choice: "technical"}} = result.answers

      assert %TokenUsage{input: 428, output: 73, raw: %{"input_tokens" => 428}} = result.usage
    end

    test "parses a box answer" do
      stub(Req, :post, fn _req ->
        {:ok,
         %Req.Response{
           status: 200,
           body: %{
             "model" => "jev-1.14.0",
             "answers" => %{
               "logo" => %{
                 "type" => "box",
                 "box" => %{"top" => 0.1, "bottom" => 0.2, "left" => 0.3, "right" => 0.4},
                 "confidence" => 0.8
               }
             },
             "usage" => %{"input_tokens" => 1, "output_tokens" => 0}
           }
         }}
      end)

      model = DecisionJev.new!(%{api_key: "key"})
      input = [ContentPart.image!("data", media: :png)]

      assert {:ok, %DecisionResult{answers: %{logo: %Answer{type: :box, box: box}}}} =
               DecisionJev.decide(model, input, %{logo: Question.box!("Where is the logo?")})

      assert box == %{top: 0.1, bottom: 0.2, left: 0.3, right: 0.4}
    end

    test "sends the images header only when the input has images" do
      test_pid = self()

      stub(Req, :post, fn req ->
        send(
          test_pid,
          {:images_header, Req.Request.get_header(req, "typesafe-danger-zone-images")}
        )

        {:ok, %Req.Response{status: 200, body: @success_body}}
      end)

      model = DecisionJev.new!(%{api_key: "key"})

      {:ok, _} = DecisionJev.decide(model, "text", questions())
      assert_received {:images_header, []}

      {:ok, _} = DecisionJev.decide(model, [ContentPart.image!("d", media: :png)], questions())
      assert_received {:images_header, ["true"]}
    end

    test "sends the long context header when enabled" do
      expect(Req, :post, fn req ->
        assert Req.Request.get_header(req, "typesafe-danger-zone-long-context") == ["true"]
        {:ok, %Req.Response{status: 200, body: @success_body}}
      end)

      model = DecisionJev.new!(%{api_key: "key", long_context: true})
      assert {:ok, _} = DecisionJev.decide(model, "text", questions())
    end

    test "skips auth when there is no API key, for self-hosted servers" do
      expect(LangChain.Config, :resolve, fn :typesafe_api_key, nil -> nil end)

      expect(Req, :post, fn req ->
        assert req.options[:auth] == nil
        {:ok, %Req.Response{status: 200, body: @success_body}}
      end)

      model = DecisionJev.new!(%{endpoint: "http://localhost:30000/v1/systemone"})
      assert {:ok, _} = DecisionJev.decide(model, "text", questions())
    end

    test "merges req_config into the request" do
      expect(Req, :post, fn req ->
        assert req.options[:connect_options] == [timeout: 1_234]
        assert req.options[:auth] == {:bearer, "key"}
        {:ok, %Req.Response{status: 200, body: @success_body}}
      end)

      model =
        DecisionJev.new!(%{api_key: "key", req_config: %{connect_options: [timeout: 1_234]}})

      assert {:ok, _} = DecisionJev.decide(model, "text", questions())
    end

    test "returns a bad request error with the detail message" do
      stub(Req, :post, fn _req ->
        {:ok, %Req.Response{status: 400, body: %{"detail" => "max_tokens_exceeded"}}}
      end)

      model = DecisionJev.new!(%{api_key: "key"})

      assert {:error, %LangChainError{type: "bad_request", message: message}} =
               DecisionJev.decide(model, "text", questions())

      assert message =~ "max_tokens_exceeded"
    end

    test "returns a validation error with the failing fields" do
      stub(Req, :post, fn _req ->
        {:ok,
         %Req.Response{
           status: 422,
           body: %{
             "detail" => [
               %{
                 "loc" => ["body", "questions", "team", "choice", "criteria"],
                 "msg" => "Field required",
                 "type" => "missing"
               }
             ]
           }
         }}
      end)

      model = DecisionJev.new!(%{api_key: "key"})

      assert {:error, %LangChainError{type: "bad_request", message: message}} =
               DecisionJev.decide(model, "text", questions())

      assert message =~ "body.questions.team.choice.criteria"
      assert message =~ "Field required"
    end

    test "returns typed errors for auth and rate limit failures" do
      model = DecisionJev.new!(%{api_key: "key"})

      expect(Req, :post, fn _req -> {:ok, %Req.Response{status: 401, body: ""}} end)

      assert {:error, %LangChainError{type: "authentication_error"}} =
               DecisionJev.decide(model, "text", questions())

      expect(Req, :post, fn _req -> {:ok, %Req.Response{status: 429, body: ""}} end)

      assert {:error, %LangChainError{type: "rate_limited"}} =
               DecisionJev.decide(model, "text", questions())
    end

    test "returns an error for invalid questions without calling the API" do
      reject(Req, :post, 1)
      model = DecisionJev.new!(%{api_key: "key"})

      assert {:error, %LangChainError{type: "invalid_question"}} =
               DecisionJev.decide(model, "text", %{})
    end
  end

  describe "live calls" do
    @describetag live_call: true, live_jev: true

    test "answers each question type" do
      model = DecisionJev.new!(%{})

      assert {:ok, %DecisionResult{answers: answers, usage: %TokenUsage{}}} =
               DecisionJev.decide(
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
