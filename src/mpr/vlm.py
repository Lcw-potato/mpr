"""Qwen3-VL input construction shared by both tasks."""


def load_model(model_path, device):
    import torch
    from transformers import AutoModelForImageTextToText, AutoProcessor

    processor = AutoProcessor.from_pretrained(model_path, local_files_only=True)
    processor.tokenizer.padding_side = "right"
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa"
    )
    if model.config.model_type != "qwen3_vl":
        raise ValueError("Expected a Qwen3-VL checkpoint")
    model.requires_grad_(False).eval().to(device)
    model.gradient_checkpointing_disable()
    return model, processor


def encode(processor, images, prompt, device, *, system, generate=True):
    """Build either a generation prefix or an EOS-terminated discussion embedding input."""
    import numpy as np
    import torch

    content, vision = [], {}
    if images:
        if len(images) != 8 or any(im.size != (384, 384) for im in images):
            raise ValueError("Expected one eight-frame 384 x 384 video")
        content.append({"type": "video", "video": "frames"})
        # The input packet has its own time base, independent of the source timestamps.
        video = torch.from_numpy(np.stack([np.asarray(im) for im in images])).permute(0, 3, 1, 2)
        vision = dict(
            videos=[video.contiguous()],
            video_metadata=[{"fps": 1.0, "total_num_frames": 8, "frames_indices": list(range(8))}],
            do_resize=False, do_sample_frames=False,
        )
    content.append({"type": "text", "text": prompt})
    template_options = {}
    if "enable_thinking" in str(processor.chat_template):
        template_options["enable_thinking"] = False
    text = processor.apply_chat_template(
        [{"role": "system", "content": system}, {"role": "user", "content": content}],
        tokenize=False, add_generation_prompt=generate, **template_options,
    )
    if not generate:
        text = text.rstrip()
        if not text.endswith(processor.tokenizer.eos_token):
            text += processor.tokenizer.eos_token
    batch = processor(text=text, return_tensors="pt", padding=False, truncation=False, **vision)
    if images and batch["video_grid_thw"][:, 0].tolist() != [4]:
        raise ValueError("The processor must preserve the four temporal patches")
    if not generate and batch["input_ids"][0, -1].item() != processor.tokenizer.eos_token_id:
        raise ValueError("Discussion embedding must end at EOS")
    return {key: value.to(device) for key, value in batch.items()}


def reset_positions(model):
    """Do not carry a previous video's rotary position offset into a new prompt."""
    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    base.model.rope_deltas = None
