"""Supervise Harmony assistant calls while preserving Halo's final-answer masking."""


class ToolCallLabels:
    def __init__(self, collator, tokenizer):
        self.collator = collator
        self.start, self.assistant = tokenizer.encode("<|start|>assistant", add_special_tokens=False)
        self.call = tokenizer.convert_tokens_to_ids("<|call|>")

    def __call__(self, examples):
        batch = self.collator(examples)
        for tokens, labels in zip(batch["input_ids"], batch["labels"], strict=True):
            opener = None
            ids = tokens.tolist()
            for index, token in enumerate(ids):
                if token == self.start:
                    opener = index + 2 if ids[index + 1:index + 2] == [self.assistant] else None
                elif token == self.call and opener is not None:
                    labels[opener:index + 1] = tokens[opener:index + 1]
                    opener = None
        return batch


def enable_tool_call_labels(sft):
    original = sft.DistributedSFTTrainer

    class ToolCallTrainer(original):
        def __init__(self, *args, data_collator, processing_class, **kwargs):
            super().__init__(*args, data_collator=ToolCallLabels(data_collator, processing_class),
                             processing_class=processing_class, **kwargs)

    sft.DistributedSFTTrainer = ToolCallTrainer
