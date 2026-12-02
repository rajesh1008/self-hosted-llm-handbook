"""Chat templates rendered with Jinja2, the template language Hugging Face chat templates use.

Two formats are modelled. CHATML is the <|im_start|>role ... <|im_end|> style used by several open families.
HARMONY_LIKE follows the message structure in OpenAI's harmony README (<|start|>role<|message|>...<|end|>,
with a channel for assistant messages); it is a teaching copy, not the official renderer.
"""
from jinja2 import Environment

CHATML = (
    "{{ bos_token }}{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)

HARMONY_LIKE = (
    "{% for m in messages %}<|start|>{{ m.role }}<|message|>{{ m.content }}<|end|>{% endfor %}"
    "{% if add_generation_prompt %}<|start|>assistant<|channel|>final<|message|>{% endif %}"
)

CHATML_SPECIALS = ("<|bos|>", "<|im_start|>", "<|im_end|>")
HARMONY_SPECIALS = ("<|start|>", "<|message|>", "<|end|>", "<|channel|>", "<|return|>")

_env = Environment(autoescape=False, keep_trailing_newline=True)


def render(template, messages, add_generation_prompt=True, bos_token=""):
    return _env.from_string(template).render(messages=messages, add_generation_prompt=add_generation_prompt,
                                              bos_token=bos_token)
