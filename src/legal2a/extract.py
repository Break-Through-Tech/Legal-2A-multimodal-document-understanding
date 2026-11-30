"""Read a page's fields with a vision language model and check the answer against the class schema.

The model is any OpenAI-compatible service (Groq by default); set LLM_API_KEY in .env.
"""

import argparse
import base64
import io
import json
import math
import re
import time
from typing import Any

from jsonschema import Draft7Validator
from PIL import Image

from legal2a import config
from legal2a.data import load_schema
from legal2a.review import review_reasons
from legal2a.scoring import filled_ratio

SYSTEM = (
    "You extract data from a document image into JSON. Return ONLY one JSON object that follows the given schema. "
    "Use only fields in the schema. If a field is not visible in the document, use null. Never invent values."
)

# (keep descriptions?, longest image side). Start at the first level; move down only on "request too large".
LEVELS = [(True, 1600), (False, 1400), (False, 1000), (False, 700)]


def make_client(**options: Any):
    from openai import OpenAI

    if not config.LLM_API_KEY:
        raise config.SetupError("No API key found. Copy .env.example to .env and set LLM_API_KEY.")
    return OpenAI(api_key=config.LLM_API_KEY, base_url=config.LLM_BASE_URL, **options)


def image_to_data_url(image: Image.Image, max_side: int = 2000) -> str:
    """JPEG data URL, shrunk so the longest side is at most max_side."""
    image = image.convert("RGB")
    if max(image.size) > max_side:
        ratio = max_side / max(image.size)
        image = image.resize((int(image.width * ratio), int(image.height * ratio)))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=90)
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode()


def parse_json(text: str) -> Any:
    """Parse the model's answer, tolerating a code fence or words around the object. Raises if there is no JSON."""
    text = text.strip()
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    if fenced:
        text = fenced.group(1).strip()
    try:
        return json.loads(text)
    except Exception:
        return json.loads(text[text.find("{") : text.rfind("}") + 1])


def compact_schema(node: Any, keep_descriptions: bool = True) -> Any:
    """Smaller copy of the schema for the prompt only (validation still uses the full schema)."""
    if isinstance(node, list):
        return [compact_schema(x, keep_descriptions) for x in node]
    if not isinstance(node, dict):
        return node
    out = {}
    for k, v in node.items():
        if k in ("$schema", "additionalProperties") or (k == "required" and not v):
            continue
        if k == "description":
            if keep_descriptions:
                out[k] = str(v)[:80]
        elif k == "type":
            types = [t for t in ([v] if isinstance(v, str) else v) if t != "null"]
            out[k] = types[0] if len(types) == 1 else types
        elif k == "enum":
            out[k] = [x for x in v if x is not None]
        elif k == "properties":
            out[k] = {name: compact_schema(s, keep_descriptions) for name, s in v.items()}
        elif k in ("items", "anyOf"):
            out[k] = compact_schema(v, keep_descriptions)
        else:
            out[k] = v
    return out


# --- errors from the model service ---
def is_rate_limit(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if status is not None:
        return status == 429
    return "429" in str(error) or "RateLimit" in type(error).__name__


def too_large(error: Exception) -> bool:
    status = getattr(error, "status_code", None)
    if status is not None:
        return status == 413
    text = str(error).lower()  # a rate-limit message can contain the digits 413 in its token counts
    return not is_rate_limit(error) and ("413" in text or "request too large" in text)


def retry_after(error: Exception) -> float | None:
    """Seconds the service asks us to wait ('try again in 1h2m3.5s'), or None."""
    found = re.search(r"try again in ((?:[\d.]+\s*(?:ms|h|m|s))+)", str(error))
    if not found:
        return None
    seconds = {"ms": 0.001, "s": 1, "m": 60, "h": 3600}
    return sum(float(n) * seconds[unit] for n, unit in re.findall(r"([\d.]+)\s*(ms|h|m|s)", found.group(1)))


def short_error(error: Exception) -> str:
    """One plain sentence about a failed extraction, for people (no traceback)."""
    if isinstance(error, config.SetupError):
        return str(error)
    if too_large(error) or "request is still too large" in str(error).lower():
        return "This page is too large for the model's request limit (413)."
    if is_rate_limit(error) or "rate limit" in str(error).lower():
        wait = retry_after(error)
        if wait is None:
            return "Rate limit reached, try again in a few minutes."
        minutes = max(1, math.ceil(wait / 60))
        return f"Rate limit reached, try again in about {minutes} minute{'s' if minutes > 1 else ''}."
    return f"The extraction call failed ({type(error).__name__})."


def call_llm(client, deadline: float | None = None, **request: Any):
    """Chat call that waits and retries on a rate limit. A wait that would pass the deadline raises at once."""
    for attempt in range(6):
        try:
            return client.chat.completions.create(**request)
        except Exception as error:
            if not is_rate_limit(error):
                raise
            asked = retry_after(error)
            wait = asked + 1 if asked is not None else 20 * (attempt + 1)
            if deadline is not None and time.monotonic() + wait > deadline:
                raise
            print(f"  rate limited, waiting {min(wait, 90):.0f}s (attempt {attempt + 1}/6)")
            time.sleep(min(wait, 90))
    raise RuntimeError("still rate limited after 6 tries")


def _result(data: Any, errors: list[str], raw: str, truncated: bool, unreadable: bool) -> dict:
    return dict(
        data=data,
        valid=not errors,
        errors=errors,
        raw=raw,
        filled=filled_ratio(data) if data is not None else 0.0,
        truncated=truncated,  # the service stopped at the token limit
        unreadable=unreadable,  # no usable JSON object in the answer
    )


def extract(
    image: Image.Image,
    schema: dict,
    client=None,
    model: str | None = None,
    retries: int = 1,
    max_wait: float | None = None,
) -> dict:
    """Ask the model for the schema's fields; ask once more if the answer does not fit the schema.

    max_wait: for interactive use, the most seconds to spend waiting on rate limits (None = keep retrying).
    """
    deadline = None if max_wait is None else time.monotonic() + max_wait
    if client is None:
        # with a limit, switch off the library's own silent retries and cap each request too
        client = make_client(**({} if max_wait is None else dict(max_retries=0, timeout=max_wait)))
    model = model or config.LLM_MODEL
    validator = Draft7Validator(schema)
    level = 0

    def messages() -> list[dict]:
        keep_descriptions, side = LEVELS[level]
        layouts = (
            "The schema lists alternative layouts under anyOf. Pick the ONE layout that matches this document, "
            "use only that layout's field names, and do not mix fields from different layouts. "
            if "anyOf" in schema
            else ""
        )
        text = (
            layouts
            + "Every field may be null if it is not visible. Schema:\n"
            + json.dumps(compact_schema(schema, keep_descriptions), separators=(",", ":"))
        )
        picture = {"url": image_to_data_url(image, side), "detail": "high"}
        user = [{"type": "text", "text": text}, {"type": "image_url", "image_url": picture}]
        return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]

    prompt, history = messages(), []
    data, errors, raw, hit_limit = None, [], "", False
    for _ in range(retries + 1):
        while True:
            try:
                response = call_llm(
                    client,
                    deadline,
                    model=model,
                    messages=prompt + history,
                    temperature=0,
                    response_format={"type": "json_object"},
                    max_tokens=config.LLM_MAX_TOKENS,
                )
                break
            except Exception as error:
                if too_large(error):
                    if level == len(LEVELS) - 1:
                        raise RuntimeError(
                            "Request is still too large at the smallest size. Use a smaller class schema "
                            "(python -m legal2a build-schemas --max-fields 40) or upgrade the service tier."
                        ) from error
                    level += 1
                    prompt = messages()
                    keep_descriptions, side = LEVELS[level]
                    print(
                        f"  request too large -> shrinking (schema descriptions off={not keep_descriptions}, "
                        f"image max side {side}px)"
                    )
                    continue
                text = str(error)
                if "json_validate_failed" in text or "max completion tokens" in text.lower():  # JSON mode rejected it
                    return _result(None, ["model answer was rejected as invalid JSON"], "", False, True)
                raise
        raw = response.choices[0].message.content or ""
        hit_limit = hit_limit or getattr(response.choices[0], "finish_reason", None) == "length"
        try:
            data = parse_json(raw)
        except Exception as error:
            data, errors = None, [f"not valid JSON: {error}"]
        else:
            try:
                errors = [
                    f"{'/'.join(map(str, e.path)) or '<root>'}: {e.message}" for e in validator.iter_errors(data)
                ]
            except Exception as error:  # the SCHEMA is broken, not the answer: asking again cannot help
                return _result(data, [f"SCHEMA PROBLEM: {str(error)[:200]}"], raw, hit_limit, False)
        if not errors:
            break
        history += [
            {"role": "assistant", "content": raw},
            {
                "role": "user",
                "content": "That failed validation:\n" + "\n".join(errors[:10]) + "\nReturn corrected JSON only.",
            },
        ]
    # text after the last brace means part of the answer was thrown away to parse it
    unreadable = not isinstance(data, dict) or not raw.rstrip().endswith(("}", "```"))
    return _result(data, errors, raw, hit_limit, unreadable)


def main(argv: list[str] | None = None) -> None:
    """Classify one page image, extract its fields and print the result as JSON."""
    parser = argparse.ArgumentParser(prog="python -m legal2a extract", description=main.__doc__)
    parser.add_argument("image", help="path to a page image")
    path = parser.parse_args(argv).image

    from legal2a.pipeline import predict  # loads torch, so only when needed

    image = Image.open(path)
    prediction = predict(image)
    extraction, failure = None, []
    if prediction["type"] != "Unknown":
        try:
            extraction = extract(image, load_schema(prediction["type"]), max_wait=config.APP_MAX_WAIT)
        except config.SetupError:
            raise
        except Exception as error:
            failure = [short_error(error)]
    reasons = review_reasons(prediction, extraction) + failure
    summary = dict(
        type=prediction["type"],
        confidence=round(prediction["confidence"], 3),
        status="NEEDS REVIEW" if reasons else "AUTO",
        reasons=reasons,
        data=extraction and extraction["data"],
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
