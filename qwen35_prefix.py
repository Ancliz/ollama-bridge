"""Renders the start of a qwen3.5 prompt exactly as Ollama's qwen3.5 renderer does (v0.40.13).

Only the system turn: tools, the tool postamble and the system message, up to and including
"<|im_end|>\n". Everything a chat request adds after that (user turns, the generation prompt) is
what changes between requests.
"""
import json

POSTAMBLE = """
</tools>

If you choose to call a function ONLY reply in the following format with NO suffix:

<tool_call>
<function=example_function_name>
<parameter=example_parameter_1>
value_1
</parameter>
<parameter=example_parameter_2>
This is the value for the second parameter
that can span
multiple lines
</parameter>
</function>
</tool_call>

<IMPORTANT>
Reminder:
- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags
- Required parameters MUST be specified
- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after
- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls
</IMPORTANT>"""


def _go_string(s):
    # Go's json.Marshal escapes HTML characters and the two JS line separators.
    out = json.dumps(s, ensure_ascii=False)
    return (out.replace("<", "\\u003c").replace(">", "\\u003e").replace("&", "\\u0026")
            .replace("\u2028", "\\u2028").replace("\u2029", "\\u2029"))


def _go_any(v):
    """An `any` field: Go marshals maps with sorted keys."""
    if isinstance(v, dict):
        return "{" + ",".join(f"{_go_string(k)}:{_go_any(v[k])}" for k in sorted(v)) + "}"
    if isinstance(v, list):
        return "[" + ",".join(_go_any(x) for x in v) + "]"
    if isinstance(v, str):
        return _go_string(v)
    if isinstance(v, bool) or v is None:
        return json.dumps(v)
    if isinstance(v, float) and v.is_integer():
        return str(int(v))
    return json.dumps(v)


def _fields(pairs):
    return "{" + ",".join(f"{_go_string(k)}:{v}" for k, v in pairs) + "}"


def _property(p):
    """api.ToolProperty: anyOf, type, items, description, enum, properties, required (all omitempty)."""
    pairs = []
    if p.get("anyOf"):
        pairs.append(("anyOf", "[" + ",".join(_property(x) for x in p["anyOf"]) + "]"))
    t = p.get("type")
    if t:
        t = [t] if isinstance(t, str) else t
        pairs.append(("type", _go_string(t[0]) if len(t) == 1 else _go_any(t)))
    if p.get("items") is not None:
        pairs.append(("items", _go_any(p["items"])))
    if p.get("description"):
        pairs.append(("description", _go_string(p["description"])))
    if p.get("enum"):
        pairs.append(("enum", _go_any(p["enum"])))
    if p.get("properties") is not None:  # a pointer: only a missing or null map is left out
        pairs.append(("properties", _properties(p["properties"])))
    if p.get("required"):
        pairs.append(("required", _go_any(p["required"])))
    return _fields(pairs)


def _properties(props):
    # An ordered map, so properties keep the order they arrived in.
    return "{" + ",".join(f"{_go_string(k)}:{_property(v)}" for k, v in props.items()) + "}"


def _tool(tool):
    """api.Tool: type, items (omitempty), function{name, description (omitempty), parameters}."""
    f = tool.get("function", {})
    params = f.get("parameters") or {}
    ppairs = [("type", _go_string(params.get("type", "")))]
    if params.get("$defs") is not None:
        ppairs.append(("$defs", _go_any(params["$defs"])))
    if params.get("items") is not None:
        ppairs.append(("items", _go_any(params["items"])))
    if params.get("required"):
        ppairs.append(("required", _go_any(params["required"])))
    ppairs.append(("properties", _properties(params["properties"]) if params.get("properties") is not None else "null"))
    fpairs = [("name", _go_string(f.get("name", "")))]
    if f.get("description"):
        fpairs.append(("description", _go_string(f["description"])))
    fpairs.append(("parameters", _fields(ppairs)))
    pairs = [("type", _go_string(tool.get("type", "")))]
    if tool.get("items") is not None:
        pairs.append(("items", _go_any(tool["items"])))
    pairs.append(("function", _fields(fpairs)))
    return _fields(pairs)


def _add_spaces(compact):
    """Ollama's AddJSONSpaces: a space after every ':' and ',' outside strings."""
    out, in_str, esc = [], False, False
    for c in compact:
        if in_str:
            out.append(c)
            if esc:
                esc = False
            elif c == "\\":
                esc = True
            elif c == '"':
                in_str = False
        elif c == '"':
            in_str = True
            out.append(c)
        elif c in ":,":
            out.append(c + " ")
        else:
            out.append(c)
    return "".join(out)


def system_prefix(messages, tools):
    """The system turn a qwen3.5 chat request with these messages and tools starts with, or None."""
    system = messages[0]["content"].strip() if messages and messages[0].get("role") == "system" else ""
    if tools:
        s = "<|im_start|>system\n# Tools\n\nYou have access to the following functions:\n\n<tools>"
        for t in tools:
            s += "\n" + _add_spaces(_tool(t))
        s += POSTAMBLE
        if system:
            s += "\n\n" + system
        return s + "<|im_end|>\n"
    if system:
        return "<|im_start|>system\n" + system + "<|im_end|>\n"
    return None
