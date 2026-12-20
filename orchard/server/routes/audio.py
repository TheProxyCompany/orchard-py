import base64
import json
import struct
from contextlib import aclosing
from typing import Literal

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import Response, StreamingResponse
from huggingface_hub.utils import HFValidationError, validate_repo_id
from pydantic import BaseModel, ConfigDict, Field

from orchard.app.model_registry import ModelLoadState
from orchard.app.model_resolver import MODEL_ALIASES
from orchard.server.dependencies import ModelRegistryDep
from orchard.server.exceptions import InferenceError
from orchard.server.routes._common import _ModelNotReadyError, resolve_model

audio_router = APIRouter()


class SpeechRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    model: str
    input: str = Field(min_length=1, max_length=8192)
    voice: str | None = None
    tone: str | None = None
    seed: int | None = Field(None, ge=0, le=2**32 - 1)
    response_format: Literal["wav", "pcm"] = "wav"
    speed: Literal[1.0] = 1.0
    stream: bool = False


def pcm_payload(data: bytes) -> tuple[bytes, int]:
    if len(data) <= 44 or len(data) % 2:
        raise InferenceError("Orchard returned empty or incomplete PCM.")
    (
        riff,
        riff_size,
        wave,
        fmt,
        fmt_size,
        audio_fmt,
        channels,
        sample_rate,
        byte_rate,
        block_align,
        bits,
        data_tag,
        data_size,
    ) = struct.unpack_from("<4sI4s4sIHHIIHH4sI", data)
    if (
        riff != b"RIFF"
        or riff_size != len(data) - 8
        or wave != b"WAVE"
        or fmt != b"fmt "
        or fmt_size != 16
        or audio_fmt != 1
        or channels != 1
        or sample_rate <= 0
        or byte_rate != sample_rate * 2
        or block_align != 2
        or bits != 16
        or data_tag != b"data"
        or data_size != len(data) - 44
    ):
        raise InferenceError("Expected mono PCM16 WAV from Orchard.")
    return data[44:], sample_rate


async def audio_chunks(deltas, wav: bool, expected_rate: int):
    samples = index = 0
    completed = False
    async with aclosing(deltas):
        async for delta in deltas:
            if delta.error_message or delta.finish_reason == "error":
                raise InferenceError(delta.error_message or "Audio generation failed.")
            if not delta.modal_bytes_b64:
                continue
            data = base64.b64decode(delta.modal_bytes_b64, validate=True)
            pcm, sample_rate = pcm_payload(data)
            if sample_rate != expected_rate:
                raise InferenceError(
                    "Inconsistent sample rate in Orchard speech stream."
                )
            meta = json.loads(delta.modal_metadata_json or "{}")
            if (
                completed
                or delta.modal_type != "audio"
                or delta.modal_mime_type != "audio/wav"
                or delta.modal_event not in ("chunk", "completed")
                or meta.get("streaming") is not True
                or meta.get("chunk_index") != index
                or meta.get("sample_offset") != samples
            ):
                raise InferenceError("Out-of-order Orchard speech stream.")
            samples += len(pcm) // 2
            completed = delta.modal_event == "completed"
            if completed and meta.get("total_samples") != samples:
                raise InferenceError("Incorrect terminal speech sample count.")
            if wav and index == 0:
                pcm = data[:4] + b"\xff" * 4 + data[8:40] + b"\xff" * 4 + pcm
            index += 1
            yield pcm
    if not completed:
        raise InferenceError("Orchard speech stream ended before completion.")


@audio_router.post("/audio/speech", response_class=Response)
async def speech(body: SpeechRequest, request: Request, registry: ModelRegistryDep):
    identifier = body.model.removeprefix("orchard/")
    identifier = MODEL_ALIASES.get(identifier, identifier)
    try:
        validate_repo_id(identifier)
    except HFValidationError as exc:
        raise HTTPException(422, "Invalid speech model identifier.") from exc
    if (
        identifier not in MODEL_ALIASES.values()
        and registry.get_status(identifier)[0] == ModelLoadState.IDLE
    ):
        raise HTTPException(422, "Unknown or unconfigured speech model.")
    try:
        model_id, info = await resolve_model(registry, identifier)
    except _ModelNotReadyError as exc:
        return exc.response
    generation = (
        info.formatter.capabilities.get("audio_generation", {})
        if info.formatter
        else {}
    )
    if not generation.get("native") or "text_to_speech" not in generation.get(
        "tasks", []
    ):
        raise HTTPException(422, "Model does not support speech synthesis.")
    if body.stream and (info.capabilities or {}).get("text_to_speech_streaming") != [1]:
        raise HTTPException(422, "Model does not support streaming speech.")
    speaker = generation.get("voice_aliases", {}).get(body.voice, body.voice)
    if (
        speaker is not None
        and generation.get("voices")
        and speaker not in generation["voices"]
    ):
        raise HTTPException(422, "Unknown speech voice.")
    if body.tone is not None and body.tone not in generation.get("tones", []):
        raise HTTPException(422, "Unknown speech tone.")
    rate = generation["output"]["sample_rate"]
    options = {
        key: value
        for key, value in {"tone": body.tone, "seed": body.seed}.items()
        if value is not None
    }
    result = await request.app.state.client.audio.agenerate(
        model_id,
        body.input,
        speaker=speaker,
        stream=body.stream,
        sample_rate=rate,
        **options,
    )
    wav = body.response_format == "wav"
    mime = "audio/wav" if wav else "application/octet-stream"
    if not body.stream:
        if len(result) != 1 or result[0].event != "completed":
            raise InferenceError("Expected one completed audio artifact.")
        data = result[0].data
        pcm, sample_rate = pcm_payload(data)
        if sample_rate != rate:
            raise InferenceError("Speech sample rate does not match the model profile.")
        return Response(data if wav else pcm, media_type=mime)

    chunks = audio_chunks(result, wav, rate)
    try:
        first = await anext(chunks)
    except InferenceError as exc:
        raise HTTPException(502, str(exc)) from exc

    async def deliver():
        async with aclosing(chunks):
            yield first
            async for chunk in chunks:
                yield chunk

    return StreamingResponse(deliver(), media_type=mime)
