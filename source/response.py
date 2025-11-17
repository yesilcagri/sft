def get_vllm_response(model_path, test_prompts, lora_path=None):
    from vllm import LLM, SamplingParams

    # Use LoRA mode only if lora_path is provided
    if lora_path is not None:
        from vllm.lora.request import LoRARequest
        llm = LLM(
            model=model_path,
            enable_lora=True,
            max_model_len=5000,
            max_lora_rank=32
        )
        lora_request = LoRARequest("evaluate", 1, lora_path)
    else:
        llm = LLM(model=model_path, max_model_len=5000)
        lora_request = None

    sampling_params = SamplingParams(
        temperature=0.1,
        max_tokens=512,
    )

    outputs = llm.chat(
        test_prompts,
        sampling_params=sampling_params,
        lora_request=lora_request,
        use_tqdm=True if lora_request is None else False  # LoRA currently doesn't support tqdm
    )

    predictions = [output.outputs[0].text for output in outputs]
    return predictions