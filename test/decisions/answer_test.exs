defmodule LangChain.Decisions.AnswerTest do
  use ExUnit.Case, async: true
  alias LangChain.Decisions.Answer

  describe "from_api/1" do
    test "parses a yes/no answer without confidence" do
      assert {:ok, %Answer{type: :noul, noul: 0.99, confidence: nil}} =
               Answer.from_api(%{"type" => "noul", "noul" => 0.99})
    end

    test "keeps the confidence a provider returns for a yes/no answer" do
      assert {:ok, %Answer{type: :noul, noul: 0.2, confidence: 0.8}} =
               Answer.from_api(%{"type" => "noul", "noul" => 0.2, "confidence" => 0.8})
    end

    test "parses a choice answer" do
      assert {:ok, answer} =
               Answer.from_api(%{
                 "type" => "choice",
                 "choice" => "technical",
                 "confidence" => 0.9,
                 "probabilities" => %{"billing" => 0.1, "technical" => 0.9}
               })

      assert answer.type == :choice
      assert answer.choice == "technical"
      assert answer.confidence == 0.9
      assert answer.probabilities == %{"billing" => 0.1, "technical" => 0.9}
    end

    test "parses a score answer" do
      assert {:ok, answer} =
               Answer.from_api(%{
                 "type" => "score",
                 "score" => 0.59,
                 "confidence" => 0.38,
                 "legend" => %{"0" => "Calm", "1" => "Annoyed", "2" => "Furious"},
                 "probabilities" => %{"0" => 0.41, "1" => 0.59, "2" => 0.0}
               })

      assert answer.type == :score
      assert answer.score == 0.59
      assert answer.confidence == 0.38
      assert answer.legend == %{"0" => "Calm", "1" => "Annoyed", "2" => "Furious"}
      assert answer.probabilities == %{"0" => 0.41, "1" => 0.59, "2" => 0.0}
    end

    test "parses a box answer, which may have no confidence" do
      assert {:ok, answer} =
               Answer.from_api(%{
                 "type" => "box",
                 "box" => %{"top" => 0.1, "bottom" => 0.5, "left" => 0.2, "right" => 0.6},
                 "confidence" => nil
               })

      assert answer.type == :box
      assert answer.box == %{top: 0.1, bottom: 0.5, left: 0.2, right: 0.6}
      assert answer.confidence == nil
    end

    test "accepts integer probabilities" do
      assert {:ok, %Answer{noul: 1}} = Answer.from_api(%{"type" => "noul", "noul" => 1})
    end

    test "returns an error for an unknown answer type" do
      assert {:error, message} = Answer.from_api(%{"type" => "ranking"})
      assert message =~ "ranking"
    end
  end
end
