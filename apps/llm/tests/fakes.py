"""Small stand-ins for the LLMs, so tests need no GPU and no model downloads."""


class FakeGenerator:
    """Stands in for QwenGenerator: returns canned text and counts calls."""

    def __init__(self, reply):
        self.reply, self.calls = reply, 0

    def generate(self, prompts):
        self.calls += len(prompts)
        return [self.reply for _ in prompts]


class FakeReranker:
    """Score = 1 if the paragraph contains the word 'answer', else 0.1."""

    def score(self, pairs):
        return [1.0 if "answer" in d else 0.1 for _, d in pairs]
