defmodule LangChain.Images.ImagineArtImageTest do
  use ExUnit.Case
  alias LangChain.Images.GeneratedImage
  alias LangChain.Images.ImagineArtImage
  alias LangChain.LangChainError

  describe "new/1" do
    test "creates valid model with minimal setup" do
      prompt = "A cozy cabin in the woods at dusk."
      {:ok, %ImagineArtImage{} = img} = ImagineArtImage.new(%{prompt: prompt})
      assert img.prompt == prompt
      assert img.model == "imagineart-2.0"
      assert img.endpoint == "https://api.imagine.art/v1"
    end

    test "supports all valid settings" do
      {:ok, img} =
        ImagineArtImage.new(%{
          endpoint: "https://example.com/v1",
          api_key: "test-key",
          receive_timeout: 30_000,
          model: "imagineart-2.0-edit",
          prompt: "Make the sky a deep orange",
          aspect_ratio: "16:9",
          resolution: "2K",
          style: "vivid",
          image_urls: ["https://example.com/source.png"],
          poll_interval_ms: 500
        })

      assert img.endpoint == "https://example.com/v1"
      assert img.api_key == "test-key"
      assert img.receive_timeout == 30_000
      assert img.model == "imagineart-2.0-edit"
      assert img.prompt == "Make the sky a deep orange"
      assert img.aspect_ratio == "16:9"
      assert img.resolution == "2K"
      assert img.style == "vivid"
      assert img.image_urls == ["https://example.com/source.png"]
      assert img.poll_interval_ms == 500
    end

    test "returns error when prompt is missing" do
      {:error, changeset} = ImagineArtImage.new(%{model: "imagineart-2.0"})
      assert {"can't be blank", _} = changeset.errors[:prompt]
    end

    test "validates aspect_ratio values" do
      {:error, changeset} = ImagineArtImage.new(%{prompt: "test", aspect_ratio: "7:5"})
      assert changeset.errors[:aspect_ratio] != nil
    end

    test "validates resolution values" do
      {:error, changeset} = ImagineArtImage.new(%{prompt: "test", resolution: "8K"})
      assert changeset.errors[:resolution] != nil
    end

    test "validates prompt length" do
      {:error, changeset} = ImagineArtImage.new(%{prompt: String.duplicate("a", 2_001)})

      assert changeset.errors[:prompt] != nil
    end
  end

  describe "new!/1" do
    test "returns struct when valid" do
      %ImagineArtImage{} = img = ImagineArtImage.new!(%{prompt: "A cat sitting on a couch."})
      assert img.prompt == "A cat sitting on a couch."
    end

    test "raises LangChainError when invalid" do
      assert_raise LangChainError, fn ->
        ImagineArtImage.new!(%{})
      end
    end
  end

  describe "for_api/1" do
    test "includes model and prompt, and keeps the api key out of the body" do
      {:ok, img} = ImagineArtImage.new(%{prompt: "test prompt", api_key: "my-key"})
      params = ImagineArtImage.for_api(img)

      assert params == %{"model" => "imagineart-2.0", "input" => %{"prompt" => "test prompt"}}
    end

    test "omits nil optional fields" do
      {:ok, img} = ImagineArtImage.new(%{prompt: "test", api_key: "key"})
      params = ImagineArtImage.for_api(img)

      refute Map.has_key?(params["input"], "aspect_ratio")
      refute Map.has_key?(params["input"], "resolution")
      refute Map.has_key?(params["input"], "style")
      refute Map.has_key?(params["input"], "image_urls")
    end

    test "includes optional fields when set" do
      {:ok, img} =
        ImagineArtImage.new(%{
          prompt: "test",
          api_key: "key",
          model: "nano-banana-3",
          aspect_ratio: "9:16",
          resolution: "2K",
          image_urls: ["https://example.com/a.png"]
        })

      params = ImagineArtImage.for_api(img)
      assert params["model"] == "nano-banana-3"
      assert params["input"]["aspect_ratio"] == "9:16"
      assert params["input"]["resolution"] == "2K"
      assert params["input"]["image_urls"] == ["https://example.com/a.png"]
    end
  end

  describe "do_process_response/2" do
    test "handles completed response with signed URL output" do
      {:ok, img} = ImagineArtImage.new(%{prompt: "A test image", api_key: "key"})

      response = %{
        "status" => "success",
        "data" => %{
          "id" => "gen-123",
          "status" => "completed",
          "images" => [%{"url" => "https://cdn.example.com/abc123.png?sig=xyz"}]
        }
      }

      {:ok, [%GeneratedImage{} = generated]} = ImagineArtImage.do_process_response(response, img)

      assert generated.type == :url
      assert generated.content == "https://cdn.example.com/abc123.png?sig=xyz"
      assert generated.image_type == :png
      assert generated.prompt == "A test image"
      assert generated.metadata["provider"] == "imagineart"
      assert generated.metadata["model"] == "imagineart-2.0"
      assert generated.metadata["generation_id"] == "gen-123"
    end

    test "detects jpg and webp outputs from the URL path" do
      {:ok, img} = ImagineArtImage.new(%{prompt: "test", api_key: "key"})

      response = %{
        "status" => "success",
        "data" => %{
          "id" => "gen-124",
          "status" => "completed",
          "images" => [
            %{"url" => "https://cdn.example.com/a.jpg?sig=xyz"},
            %{"url" => "https://cdn.example.com/b.webp?sig=xyz"}
          ]
        }
      }

      {:ok, [jpg, webp]} = ImagineArtImage.do_process_response(response, img)
      assert jpg.image_type == :jpg
      assert webp.image_type == :webp
    end

    test "handles failed generation" do
      {:ok, img} = ImagineArtImage.new(%{prompt: "test", api_key: "key"})

      response = %{
        "status" => "success",
        "data" => %{"id" => "gen-125", "status" => "failed", "message" => "Prompt rejected"}
      }

      {:error, reason} = ImagineArtImage.do_process_response(response, img)
      assert reason == "Prompt rejected"
    end

    test "handles error response" do
      {:ok, img} = ImagineArtImage.new(%{prompt: "test", api_key: "key"})
      response = %{"status" => "error", "code" => 1000, "message" => "Invalid API key"}
      {:error, reason} = ImagineArtImage.do_process_response(response, img)
      assert reason == "Invalid API key"
    end

    test "handles pending response" do
      {:ok, img} = ImagineArtImage.new(%{prompt: "test", api_key: "key"})

      response = %{
        "status" => "success",
        "data" => %{"id" => "gen-126", "status" => "pending"}
      }

      {:error, reason} = ImagineArtImage.do_process_response(response, img)
      assert String.contains?(reason, "pending")
      assert String.contains?(reason, "gen-126")
    end
  end
end
