"""Stream a fresh Qwen3-8B answer for the verified Coreutils filter prompt."""

import json
import re

if __package__:
    from .qwen_capture import TRACE, iter_batch, load_engine, local_weights, verified_jobs
else:
    from qwen_capture import TRACE, iter_batch, load_engine, local_weights, verified_jobs


def stream_qwen():
    """Run the original four-request batch and emit the featured answer's deltas."""
    yield {"type": "phase", "phase": "loading"}
    artifact = json.loads(TRACE.read_bytes())
    jobs = verified_jobs(artifact)
    engine = load_engine(local_weights(artifact))
    yield {"type": "phase", "phase": "generating"}

    featured = str(artifact["job_index"])
    chunks = []
    input_tokens = None
    output_tokens = 0
    finished = False
    for reply in iter_batch(engine, jobs):
        if reply.request_id != featured:
            continue
        if reply.prompt_token_ids is not None:
            input_tokens = len(reply.prompt_token_ids)
        output = reply.outputs[0]
        output_tokens += len(output.token_ids)
        if output.text:
            chunks.append(output.text)
            yield {"type": "delta", "text": output.text}
        if reply.finished:
            if output.finish_reason != "stop":
                raise RuntimeError(f"Unexpected Qwen finish reason: {output.finish_reason}")
            finished = True

    if not finished or input_tokens != artifact["archived"]["usage"]["input_tokens"]:
        raise RuntimeError("Qwen did not finish the verified prompt with its expected input token count")
    answer = json.loads("".join(chunks))
    properties = artifact["schema"]["properties"]
    if not isinstance(answer, dict) or answer.keys() != properties.keys() or any(
        not isinstance(answer[alias], str) or not re.fullmatch(rule["pattern"], answer[alias])
        for alias, rule in properties.items()
    ):
        raise ValueError("Qwen's response does not contain a valid grade for every candidate and test group")
    yield {"type": "usage", "input_tokens": input_tokens, "output_tokens": output_tokens}
