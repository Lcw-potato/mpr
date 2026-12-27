"""Compare cached continuation scores with direct teacher forcing."""

import pytest

from mpr.scoring import direct_logp, pair_prompt, score_menu, score_video


def test_longest_eligible_prefix_and_candidate_order():
    def predict(prompt, options, video, has_context):
        turns = prompt[1].count("Viewer: ")
        assert has_context == bool(turns)
        return {name: (100 if video else 0) + turns * 10 + int(name) for name in options}

    def row(n, candidates):
        return dict(sample_id=str(n), language="en", instruction="Agree", video_key="v",
                    discussion=[dict(speaker="Viewer", text=str(i)) for i in range(n)],
                    candidates=candidates)

    rows = [row(1, ["1", "2", "3"]), row(2, ["1", "2"]), row(3, ["3", "1"])]
    first, second, third = score_video(rows, predict)
    assert first["prefix_len"] == 0 and first["prefix_text"] is None
    assert second["prefix_len"] == 1
    assert third["prefix_len"] == 1
    assert third["video"] == [133, 131]
    assert third["empty_video"] == [103, 101]
    assert third["prefix_video"] == [113, 111]
    assert third["prefix_text"] == [13, 11]
    prompt = pair_prompt(rows[-1], rows[-1]["candidates"])
    assert prompt == pair_prompt(dict(rows[-1], answer_position=1), rows[-1]["candidates"])


def test_multimodal_cached_scores():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    class Tokenizer:
        eos_token_id = 2
        all_special_ids = [0, 1, 2]

        def convert_tokens_to_ids(self, token):
            assert token == "<|im_end|>"
            return self.eos_token_id

        def encode(self, text, add_special_tokens=False):
            return [ord(c) - ord("a") + 3 for c in text]

    config = Qwen3VLConfig(
        text_config=dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=2,
                         num_key_value_heads=1, head_dim=16),
        vision_config=dict(depth=1, hidden_size=32, out_hidden_size=32,
                           intermediate_size=64, num_heads=2, patch_size=4,
                           deepstack_visual_indexes=[], num_position_embeddings=16),
        image_token_id=60, video_token_id=61, vision_start_token_id=62, vision_end_token_id=63,
    )
    tokenizer = Tokenizer()
    with torch.random.fork_rng(devices=[]), torch.inference_mode():
        torch.manual_seed(7)
        model = Qwen3VLForConditionalGeneration(config).eval()
        ids = torch.tensor([[1, 62, 61, 61, 61, 61, 63, 5]])
        batch = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                     mm_token_type_ids=(ids == 61).long() * 2,
                     video_grid_thw=torch.tensor([[1, 4, 4]]),
                     pixel_values_videos=torch.randn(16, 3 * 2 * 4 * 4))
        replies = ["one", "a", "four"]
        results = score_menu(model, tokenizer, batch, replies, 2, check=True)
        for reply in replies:
            tokens = tokenizer.encode(reply) + [tokenizer.eos_token_id]
            expected = direct_logp(model, batch, tokens).mean().item()
            assert results[reply] == pytest.approx(expected, abs=1e-5)
