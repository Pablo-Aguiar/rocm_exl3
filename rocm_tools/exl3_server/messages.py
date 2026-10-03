"""
Request messages -> chat template messages.

OpenAI message content may be a string or a list of typed parts. Text-only content is
flattened to a string (what every chat template handles). When a message carries images, its
content stays a list of parts in the HF multimodal form ({"type": "text", "text": ...} and
{"type": "image"}), so the model's template renders its own image placeholder, and the image
bytes are returned separately, in document order, for the vision tower.

Only data: URLs are accepted (the llama.cpp WebUI sends base64 data URLs); fetching remote URLs
from the server is out of scope. Fields the template reads for tool use pass through
(tool_call_id, name), and assistant tool_calls get their JSON-string arguments parsed into the
mapping templates iterate.
"""

import base64
import binascii
import json
from typing import Any

from fastapi import HTTPException

from reasoning import split_reasoning

# Keys copied verbatim from the request message to the template message
PASSTHROUGH_KEYS = ("tool_call_id", "name")


def _image_url(part: dict) -> str | None:
    """The URL of an image part ({"type": "image_url", "image_url": {"url": ...}} or the bare
    string form some clients send), or None when the part is not an image."""
    if part.get("type") != "image_url" and "image_url" not in part:
        return None
    iu = part.get("image_url")
    url = iu.get("url") if isinstance(iu, dict) else iu
    if not isinstance(url, str) or not url:
        raise HTTPException(400, "image_url part without a url")
    return url


def decode_data_url(url: str) -> bytes:
    """Bytes of a base64 data: URL (data:image/png;base64,...)."""
    if not url.startswith("data:"):
        raise HTTPException(400, "Only base64 data: URLs are supported for images, not remote URLs")
    header, sep, payload = url.partition(",")
    if not sep or not header.endswith(";base64"):
        raise HTTPException(400, "Image data URL must be base64-encoded (data:<mime>;base64,...)")
    try:
        data = base64.b64decode(payload, validate = True)
    except (binascii.Error, ValueError):
        raise HTTPException(400, "Image data URL has invalid base64")
    if not data:
        raise HTTPException(400, "Image data URL is empty")
    return data


def _content(content: Any, role: str, images: list[bytes]) -> str | list[dict]:
    """Template content for one message, appending its images' bytes to images."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return str(content)
    parts: list[dict] = []
    has_image = False
    for part in content:
        if isinstance(part, str):
            parts.append({"type": "text", "text": part})
            continue
        if not isinstance(part, dict):
            continue
        ptype = part.get("type")
        if ptype == "text":
            parts.append({"type": "text", "text": part.get("text", "")})
            continue
        if ptype in ("video", "video_url", "input_audio", "audio"):
            raise HTTPException(400, f"Content part type {ptype!r} is not supported")
        url = _image_url(part)
        if url is None:
            continue
        if role == "system":
            raise HTTPException(400, "System messages cannot contain images")
        images.append(decode_data_url(url))
        parts.append({"type": "image"})
        has_image = True
    if not has_image:
        return "".join(p["text"] for p in parts)
    return parts


def text_of(content: str | list[dict]) -> str:
    if isinstance(content, str):
        return content
    return "".join(p.get("text", "") for p in content if p.get("type") == "text")


def template_message(m: dict, images: list[bytes]) -> dict:
    """One request message as the chat template sees it. Assistant reasoning goes to the
    reasoning_content field templates read (Qwen3.x renders it inside <think>); clients that
    store the raw output send it inline, so a </think> in the content is split out the same way."""
    role = m.get("role", "user")
    msg = {"role": role, "content": _content(m.get("content"), role, images)}
    if role == "assistant":
        msg["content"] = text_of(msg["content"])
        reasoning = m.get("reasoning_content")
        if not isinstance(reasoning, str):
            reasoning, msg["content"] = split_reasoning(msg["content"])
        if reasoning:
            msg["reasoning_content"] = reasoning
    for key in PASSTHROUGH_KEYS:
        if key in m:
            msg[key] = m[key]
    if m.get("tool_calls"):
        msg["tool_calls"] = template_tool_calls(m["tool_calls"])
    return msg


def template_tool_calls(calls: Any) -> list[dict]:
    """Assistant tool_calls as templates read them. OpenAI clients send function.arguments as a
    JSON string; the templates iterate it as a mapping (Qwen: tool_call.arguments|items)."""
    if not isinstance(calls, list):
        raise HTTPException(400, "tool_calls must be a list")
    out = []
    for call in calls:
        if not isinstance(call, dict) or not isinstance(call.get("function"), dict):
            raise HTTPException(400, "Each tool call needs a function object")
        fn = dict(call["function"])
        args = fn.get("arguments")
        if isinstance(args, str):
            try:
                args = json.loads(args) if args.strip() else {}
            except json.JSONDecodeError:
                raise HTTPException(400, f"tool call {fn.get('name')!r}: arguments is not valid JSON")
        if args is None:
            args = {}
        if not isinstance(args, dict):
            raise HTTPException(400, f"tool call {fn.get('name')!r}: arguments must be a JSON object")
        fn["arguments"] = args
        out.append({**call, "function": fn})
    return out


def normalize_messages(raw: list[dict]) -> tuple[list[dict], list[bytes]]:
    """(template messages, image bytes in document order)."""
    images: list[bytes] = []
    messages = [template_message(m, images) for m in raw]
    return messages, images


def substitute_placeholders(rendered: str, placeholder: str, aliases: list[str]) -> str:
    """Replace each occurrence of the template's image placeholder, in order, with the
    corresponding embedding alias. The counts must match."""
    count = rendered.count(placeholder)
    if count != len(aliases):
        raise HTTPException(
            400,
            f"The chat template rendered {count} image placeholder(s) for {len(aliases)} image(s)"
        )
    pieces = rendered.split(placeholder)
    out = [pieces[0]]
    for alias, piece in zip(aliases, pieces[1:]):
        out += [alias, piece]
    return "".join(out)
