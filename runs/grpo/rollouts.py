"""Sample GPT-OSS completions and confirm that their chat serialization preserves tokens."""

FINAL = "<|channel|>final<|message|>"
ANALYSIS = "<|channel|>analysis<|message|>"
BOUNDARY = "<|end|><|start|>assistant"
RETURN = "<|return|>"


def generate_batch(engine, tasks, samples_per_task, lora_request=None, *, max_prompt_tokens=1024):
    from jinja2.exceptions import TemplateError
    from vllm import SamplingParams

    tokenizer = engine.get_tokenizer()
    inputs, params, order = [], [], []
    for task in tasks:
        prompt = [{"role": "user", "content": task["prompt"]}]
        ids = list(tokenizer.apply_chat_template(prompt, tokenize=True, add_generation_prompt=True))
        if len(ids) > max_prompt_tokens:
            raise ValueError(f"Prompt exceeds {max_prompt_tokens:,} tokens: {task['id']}")
        for seed in range(101, 101 + samples_per_task):
            order.append((task["id"], seed, prompt, ids))
            inputs.append({"prompt_token_ids": ids})
            params.append(SamplingParams(seed=seed, temperature=0.8, top_p=0.95,
                                         max_tokens=2048, skip_special_tokens=False))
    responses = engine.generate(inputs, params, lora_request=lora_request)
    for (task_id, seed, prompt, ids), response in zip(order, responses, strict=True):
        choice = response.outputs[0]
        tokens = list(choice.token_ids)
        decoded = tokenizer.decode(tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        prefix, marker, final = decoded.removesuffix(RETURN).partition(FINAL)
        message = {"role": "assistant", "content": final}
        if prefix.startswith(ANALYSIS) and prefix.endswith(BOUNDARY):
            message["thinking"] = prefix.removeprefix(ANALYSIS).removesuffix(BOUNDARY)
        exact = False
        serialization_error = None
        if marker and choice.finish_reason == "stop":
            try:
                rendered = list(tokenizer.apply_chat_template(
                    prompt + [message], tokenize=True, add_generation_prompt=False
                ))
            except TemplateError:
                serialization_error = "invalid_chat_message"
            else:
                exact = rendered == ids + tokens
        row = {"id": task_id, "seed": seed, "message": message, "exact": exact, "output_tokens": len(tokens)}
        if serialization_error:
            row["serialization_error"] = serialization_error
        yield row
