import os
import pytest

# Groq validates the API key at client construction time, so unit tests that
# build the graph (without invoking models) need a non-empty placeholder.
os.environ.setdefault("GROQ_API_KEY", "test-key-placeholder")
