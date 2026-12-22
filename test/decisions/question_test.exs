defmodule LangChain.Decisions.QuestionTest do
  use ExUnit.Case, async: true
  alias LangChain.Decisions.Question
  alias LangChain.LangChainError

  describe "noul!/2" do
    test "builds a yes/no question" do
      assert %Question{type: :noul, instructions: "Is it urgent?", criteria: nil} =
               Question.noul!("Is it urgent?")
    end

    test "accepts descriptions of what yes and no mean" do
      question = Question.noul!("Is it urgent?", true: "Needs action today", false: "Can wait")

      assert question.criteria == %{"true" => "Needs action today", "false" => "Can wait"}
    end

    test "accepts only one of the descriptions" do
      question = Question.noul!("Is it urgent?", true: "Needs action today")
      assert question.criteria == %{"true" => "Needs action today"}
    end
  end

  describe "choice!/2" do
    test "builds a choice question from option names and descriptions" do
      question =
        Question.choice!("Which team handles this?", %{
          "billing" => "Payment issues",
          "technical" => "Bugs"
        })

      assert %Question{type: :choice, instructions: "Which team handles this?"} = question
      assert question.criteria == %{"billing" => "Payment issues", "technical" => "Bugs"}
    end

    test "turns atom option names into strings" do
      question = Question.choice!("Which team?", %{billing: "Payment issues", technical: nil})
      assert question.criteria == %{"billing" => "Payment issues", "technical" => nil}
    end

    test "requires at least two options" do
      assert_raise LangChainError, ~r/criteria/, fn ->
        Question.choice!("Which team?", %{"billing" => "Payment issues"})
      end
    end
  end

  describe "score!/2" do
    test "builds a score question from levels, lowest first" do
      question = Question.score!("How urgent?", ["Can wait", "This week", "Today"])

      assert %Question{type: :score, criteria: ["Can wait", "This week", "Today"]} = question
    end

    test "requires at least two levels" do
      assert_raise LangChainError, ~r/criteria/, fn ->
        Question.score!("How urgent?", ["Today"])
      end
    end
  end

  describe "box!/1" do
    test "builds a bounding box question" do
      assert %Question{type: :box, instructions: "Where is the logo?", criteria: nil} =
               Question.box!("Where is the logo?")
    end
  end

  describe "new/1" do
    test "requires a type and instructions" do
      assert {:error, changeset} = Question.new(%{})
      assert {_, _} = changeset.errors[:type]
      assert {_, _} = changeset.errors[:instructions]
    end

    test "accepts structured instructions" do
      assert {:ok, %Question{instructions: %{"question" => "Is it urgent?"}}} =
               Question.new(%{type: :noul, instructions: %{"question" => "Is it urgent?"}})
    end

    test "rejects choice criteria that is not a map" do
      assert {:error, changeset} =
               Question.new(%{type: :choice, instructions: "Which?", criteria: ["a", "b"]})

      assert {_, _} = changeset.errors[:criteria]
    end

    test "rejects score criteria that is not a list" do
      assert {:error, changeset} =
               Question.new(%{type: :score, instructions: "How?", criteria: %{"a" => "b"}})

      assert {_, _} = changeset.errors[:criteria]
    end

    test "rejects criteria on a box question" do
      assert {:error, changeset} =
               Question.new(%{type: :box, instructions: "Where?", criteria: %{"a" => "b"}})

      assert {_, _} = changeset.errors[:criteria]
    end
  end

  describe "for_api/1" do
    test "formats a yes/no question in the System One shape" do
      assert Question.for_api(Question.noul!("Is it urgent?")) == %{
               "type" => "noul",
               "instructions" => "Is it urgent?"
             }

      assert Question.for_api(Question.noul!("Is it urgent?", true: "Now", false: "Later")) == %{
               "type" => "noul",
               "instructions" => "Is it urgent?",
               "criteria" => %{"true" => "Now", "false" => "Later"}
             }
    end

    test "formats choice and score questions" do
      assert Question.for_api(Question.choice!("Which?", %{"a" => "A", "b" => nil})) == %{
               "type" => "choice",
               "instructions" => "Which?",
               "criteria" => %{"a" => "A", "b" => nil}
             }

      assert Question.for_api(Question.score!("How?", ["low", "high"])) == %{
               "type" => "score",
               "instructions" => "How?",
               "criteria" => ["low", "high"]
             }
    end
  end
end
