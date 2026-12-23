"""Record tiny random models and chat texts of the original Transformers for the Hugging Face tests.

Usage: python3 tools/hugging_face_reference.py test/fixtures/hugging_face

Needs: pip install trl==1.20.0. Nothing is downloaded.
"""
import json
import shutil
import sys
from datetime import date
from pathlib import Path

import torch
import transformers
from jinja2.exceptions import TemplateError
from transformers import (LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM, Qwen3Config, Qwen3ForCausalLM,
                          Qwen3ForSequenceClassification)
from transformers.utils.chat_template_utils import render_jinja_template

SIZES = dict(vocab_size=40, hidden_size=16, intermediate_size=20, num_hidden_layers=2, num_attention_heads=4,
             num_key_value_heads=2, max_position_embeddings=256, pad_token_id=0, eos_token_id=1, bos_token_id=None)
LLAMA3 = {"rope_type": "llama3", "rope_theta": 10000.0, "factor": 8.0, "low_freq_factor": 1.0, "high_freq_factor": 4.0,
          "original_max_position_embeddings": 64}
YARN = {"rope_type": "yarn", "rope_theta": 1000000.0, "factor": 4.0, "original_max_position_embeddings": 64}
MODELS = {
    "llama3": (LlamaForCausalLM, LlamaConfig(**SIZES, rope_parameters=LLAMA3, rms_norm_eps=1e-5), {}),
    "llama_bias_linear": (LlamaForCausalLM, LlamaConfig(
        **SIZES, attention_bias=True, mlp_bias=True, tie_word_embeddings=True,
        rope_parameters={"rope_type": "linear", "rope_theta": 5000.0, "factor": 2.0}), {}),
    "llama_float16": (LlamaForCausalLM, LlamaConfig(**SIZES, head_dim=6), {"dtype": torch.float16}),
    "qwen2_sharded": (Qwen2ForCausalLM, Qwen2Config(**SIZES), {"max_shard_size": 5000}),
    "qwen2_yarn": (Qwen2ForCausalLM, Qwen2Config(**SIZES, rope_parameters=YARN), {}),
    "qwen3": (Qwen3ForCausalLM, Qwen3Config(**SIZES, head_dim=8, tie_word_embeddings=True), {}),
    "qwen3_bfloat16": (Qwen3ForCausalLM, Qwen3Config(**SIZES, head_dim=8, attention_bias=True),
                       {"dtype": torch.bfloat16}),
    "qwen3_reward": (Qwen3ForSequenceClassification, Qwen3Config(**SIZES, head_dim=8, num_labels=1), {}),
}


def build(cls, config, seed, dtype):
    torch.manual_seed(seed)
    model = cls(config).eval()
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.normal_(1.0 if parameter.dim() == 1 else 0.0, 0.15)
    return model.to(dtype)


# Jinja source => rendered with VARIABLES by Transformers.
VARIABLES = {"a": 7, "x": 2.5, "s": " Zażółć 'gęślą' \n", "l": [3, 1, 2], "d": {"b": 1, "A": [None, True, 1e-7, "ż"]},
             "empty": "", "none": None, "rows": [{"n": "x", "v": {"w": 2}}, {"n": "Y", "v": {"w": 1}}, {"n": "z"}]}
SNIPPETS = [
    "{{ a + 1 * 2 ** 3 - 4 }} {{ a / 2 }} {{ a // 2 }} {{ -a // 2 }} {{ -a % 4 }} {{ 1.0 * a }} {{ 7.5 // 2 }} {{ -2 ** 2 }}",
    "{{ -1|abs }} {{ (a - 9)|abs }} {{ a ~ x ~ none ~ true }} {{ 'ab' * 2 }} {{ [1] + [2, 'c'] }} {{ (1, 2) | list }}",
    "{{ 1 < 2 < 3 }} {{ 1 < 2 > 5 }} {{ 'a' in 'cat' }} {{ 4 not in l }} {{ 'b' in d }} {{ not a }} {{ not none }}",
    "{{ none or 'x' }} {{ a and empty }}| {{ 'y' if a > 9 else 'n' }} {{ 'y' if a > 9 }}| {{ missing }}| {{ d.missing }}|",
    "{{ l[0] }} {{ l[-1] }} {{ l[1:] }} {{ l[:-1] }} {{ l[::-1] }} {{ l[::2] }} {{ s[1:4] }} {{ s[-3:3:-1] }} {{ l[9] }}|",
    "{{ d }} {{ d|tojson }} {{ d|tojson(indent=2) }} {% for k, v in d.items() %}{{ k }}{{ v }}{% endfor %} {{ d.get('zz', 5) }} {{ d['b'] }} {{ d.keys()|list }}",
    "{{ s|trim }}|{{ s.strip() }}|{{ s.lstrip(' Z') }}|{{ s.rstrip() }}|{{ '--a-'.strip('-') }}|{{ ']^[a'.strip('[]^') }}|{{ ''.strip() }}|",
    "{{ 'a,b,,c'.split(',') }} {{ ' a  b '.split() }} {{ 'a,b,c'.split(',', 1) }} {{ 'a,b,c'.rsplit(',', 1) }} {{ ''.split(',') }}",
    "{{ s|upper }} {{ s.lower() }} {{ 'ala MA'|title }} {{ 'ala MA'.title() }} {{ 'ala MA'|capitalize }} {{ 'aXbX'.replace('X', '-', 1) }}",
    "{{ 'aXbX'|replace('X', '-') }} {{ 'abc'.startswith('ab') }} {{ 'abc'.endswith('x') }} {{ 'abcb'.find('b') }} {{ 'abcb'.rfind('z') }}",
    "{{ l|length }} {{ l|first }} {{ l|last }} {{ l|sort }} {{ l|sort(reverse=true) }} {{ l|join('-') }} {{ l|sum }} {{ l|max }} {{ l|reverse|list }}",
    "{{ d|dictsort|map('first')|list }} {{ d|dictsort(reverse=true)|map('last')|list }} {{ d|items|map('first')|list }} {{ rows|map(attribute='n')|join(',') }} {{ ['a','B']|map('upper')|list }}",
    "{{ rows|selectattr('v')|list|length }} {{ rows|selectattr('n', 'equalto', 'x')|list }} {{ rows|rejectattr('v', 'defined')|list }}",
    "{{ l|select('gt', 1)|list }} {{ l|reject('odd')|list }} {{ [1,1,2]|unique|list }} {{ rows|sort(attribute='n')|map(attribute='n')|list }}",
    "{{ missing|default('z') }} {{ empty|default('z') }}| {{ empty|default('z', true) }} {{ none|d('q') }} {{ '3'|int + 1 }} {{ 'x'|int }} {{ '2.5'|float }}",
    "{{ a is defined }} {{ missing is not defined }} {{ none is none }} {{ s is string }} {{ d is mapping }} {{ s is iterable }} {{ a is iterable }}",
    "{{ l is sequence }} {{ a is number }} {{ a is odd }} {{ a is divisibleby 7 }} {{ true is boolean }} {{ a is integer }} {{ x is float }} {{ none is sameas none }}",
    "{{ '<a & \"b\">'|e }} {{ 'a\nb\n\nc'|indent(2) }} {{ 'a\nb'|indent(2, true) }} {{ 2.567|round(1) }} {{ 2.5|round }} {{ l|string }} {{ 1e20 }} {{ 1.5e-9 }}",
    "{% for i in l if i > 1 %}{{ loop.index }}/{{ loop.length }}:{{ i }}{{ ', ' if not loop.last }}{% endfor %}",
    "{% for i in [] %}x{% else %}none{% endfor %} {% for k, v in d.items() %}{{ k }}={{ v }};{% endfor %} {% for c in 'ab' %}{{ loop.cycle('1', '2') }}{{ c }}{% endfor %}",
    "{% for i in range(9) %}{% if i == 2 %}{% continue %}{% elif i == 5 %}{% break %}{% endif %}{{ i }}{% endfor %} {{ range(8, 1, -3)|list }}",
    "{% for i in l %}{{ loop.previtem }}<{{ i }}>{{ loop.nextitem }} {{ loop.revindex0 }}{% endfor %}",
    "{% set y = 1 %}{% for i in l %}{% set y = i %}{{ y }}{% endfor %}{{ y }}{% if true %}{% set y = 5 %}{% endif %}{{ y }}",
    "{% set ns = namespace(n=0) %}{% for i in l %}{% set ns.n = ns.n + i %}{% endfor %}{{ ns.n }}",
    "{% set p, q = 1, 2 %}{{ p }}{{ q }}{% set b %} x{{ a }} {% endset %}[{{ b }}]{% set c | trim | upper %} y {% endset %}[{{ c }}]",
    "{% macro m(p, r, q='Q') %}<{{ p }}{{ q }}{{ r }}>{% endmacro %}{{ m(1) }}{{ m(1, r=3) }}{{ m(*[1, 2]) }}{{ m(**{'p': 5, 'q': 6}) }}",
    "{% macro f(n) -%}{{ n }}{% if n > 0 %}{{ f(n - 1) }}{% endif %}{%- endmacro %}{{ f(3) }}",
    "a\n  {% if a %}\n  b\n  {% endif %}\nc {%- if a %} d {%+ endif +%}\n e {{- a -}} \n f {# x #}\n  {#- y -#}  g\n",
    "  {% if a %}x{% endif %}  {% if a %}\n\ny{% endif %} \n\t{# c #}\n z\n\n",
    "a{% generation %} b{{ a }}{% set a = 1 %} {% endgeneration %}{{ a }}{% for i in l %}{% generation %}{{ i }}{% endgeneration %}.{% endfor %}",
    "{{ {'a': {'b': 1}}['a']['b'] }}{{ {'q': 1,}.q }}{{ '%}' }}{{ \"it's\" }}{{ ['it\\'s', '\"', \"'\"] }}{{ 'a' 'b' }}{{ '\\u017c\\t|' }}",
    "{{ {'z': 1, 'b': [1, {'c': []}]}|tojson(sort_keys=true, separators=(',', ':')) }} {{ 'ż\"\\\\/'|tojson(ensure_ascii=true) }}",
]
TOOL = {"type": "function", "function": {"name": "add", "description": "Adds <b>", "parameters": {
    "type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "number", "enum": [1, 2.5]}}}}}
CALL = {"type": "function", "function": {"name": "add", "arguments": {"a": 2, "b": 3.5, "c": ["ż", None]}}}
CHATS = {
    "plain": {"messages": [{"role": "user", "content": " Hej "}, {"role": "assistant", "content": "Cześć\n"},
                           {"role": "user", "content": "2?"}, {"role": "assistant", "content": "4"}]},
    "thinking": {"messages": [{"role": "system", "content": "Bądź miły."}, {"role": "user", "content": "a"},
                              {"role": "assistant", "content": "<think>\nhm\n</think>\n\nodp"},
                              {"role": "user", "content": "c"},
                              {"role": "assistant", "content": "d", "reasoning_content": "myślę"}]},
    "tools": {"messages": [{"role": "user", "content": "dodaj"},
                           {"role": "assistant", "content": "", "tool_calls": [CALL]},
                           {"role": "tool", "name": "add", "content": "5.5"}],
              "tools": [TOOL], "add_generation_prompt": True},
}


def render(template, messages, tools=None, add_generation_prompt=False, **variables):
    texts, spans = render_jinja_template([messages], tools=tools, chat_template=template, return_assistant_tokens_mask=True,
                                         add_generation_prompt=add_generation_prompt, **variables)
    return {"text": texts[0], "spans": spans[0]}


def record_templates(out):
    """The gem ships a copy of some TRL templates; every one is rendered with every chat."""
    shipped = Path(__file__).parent.parent / "lib/rbtransformersrl_ai/chat_templates"
    templates = {}
    for path in sorted(shipped.glob("*.jinja")):
        templates[path.stem] = {}
        for name, chat in CHATS.items():
            try:
                templates[path.stem][name] = render(path.read_text(encoding="utf-8"), **chat, bos_token="<s>", eos_token="</s>")
            except TemplateError as error:
                templates[path.stem][name] = {"error": str(error)}
    result = {"date": date.today().isoformat(), "variables": VARIABLES,
              "snippets": [{"source": source, **render(source, [], **VARIABLES)}
                           for source in SNIPPETS], "chats": CHATS, "templates": templates}
    (out / "templates.json").write_text(json.dumps(result, ensure_ascii=False, indent=0) + "\n", encoding="utf-8")


def main():
    out = Path(sys.argv[1])
    shutil.rmtree(out, ignore_errors=True)
    out.mkdir(parents=True)
    generator = torch.Generator().manual_seed(0)
    input_ids = torch.randint(2, 40, (2, 48), generator=generator)
    attention_mask = torch.ones_like(input_ids)
    input_ids[1, 40:] = 0
    attention_mask[1, 40:] = 0
    result = {"versions": {"transformers": transformers.__version__, "torch": torch.__version__},
              "input_ids": input_ids.tolist(), "attention_mask": attention_mask.tolist(), "models": {}}
    for seed, (name, (cls, config, options)) in enumerate(MODELS.items()):
        model = build(cls, config, seed, options.get("dtype", torch.float32))
        model.save_pretrained(out / name, max_shard_size=options.get("max_shard_size", "1GB"))
        with torch.no_grad():
            logits = model(input_ids=input_ids, attention_mask=attention_mask).logits.float()
        # The last visible positions are enough and keep the file small.
        kept = logits if logits.dim() == 2 else torch.stack([logits[0, -4:], logits[1, 36:40]])
        result["models"][name] = [[round(value, 6) for value in row] for row in kept.reshape(-1, kept.shape[-1]).tolist()]
    record_templates(out)
    (out / "reference.json").write_text(json.dumps(result) + "\n")


if __name__ == "__main__":
    main()
