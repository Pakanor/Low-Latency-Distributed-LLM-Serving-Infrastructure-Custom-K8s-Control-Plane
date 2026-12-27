from typing import List


class IncrementalDetokenizer:
    """Turn a token stream into text without splitting multi-byte characters.

    One character can span several tokens. Text is held back while it ends in
    the replacement character, which marks an incomplete UTF-8 sequence.
    """

    def __init__(self, tokenizer) -> None:
        self._tokenizer = tokenizer
        self._pending: List[int] = []

    def add(self, token_id: int) -> str:
        self._pending.append(token_id)
        text = self._decode()
        if text.endswith("\ufffd"):
            return ""
        self._pending.clear()
        return text

    def flush(self) -> str:
        """Whatever is still held back, for the end of the stream."""
        text = self._decode() if self._pending else ""
        self._pending.clear()
        return text

    def _decode(self) -> str:
        return self._tokenizer.decode(self._pending, skip_special_tokens=True)
