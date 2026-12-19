from __future__ import annotations

import asyncio
from dataclasses import dataclass
import io
import logging
from pathlib import Path
import tempfile
import threading
import time
from typing import Any
from typing import Awaitable
from typing import Callable
import wave

from app.config import ModelSettings
from app.config import NanoVLLMWarmupCase
from app.schemas import EngineResult
from app.schemas import ResponseRequest

from .common import decode_reference_audio
from .streaming import RuntimeStreamResult
from .streaming import SynthesisCancelled
from .streaming import SynthesisHandle
from .voxcpm2 import _copy_wav_tail
from .voxcpm2 import _prompt_text_for_request
from .voxcpm2 import _ultimate_use_reference_for_request
from .voxcpm2 import _voxcpm2_text
from .voxcpm2 import _wav_duration_ms
from .voxcpm2 import _write_warmup_reference_wav


LOGGER = logging.getLogger("tts_pool.engine.nanovllm_voxcpm")
# A reference with prompt_text is never clipped, since its transcript must match it. Its VAE
# encode runs outside the engine's warmup and the CUDA allocator keeps the peak: about 0.4 GB
# for 10 s and 1.2 GB for 20 s, and 82 s ran out of GPU memory (measured 2026-12-19).
PROMPT_REFERENCE_MAX_DURATION_S = 15.0
DEFAULT_WARMUP_CASES = (
    NanoVLLMWarmupCase(
        name="short_no_ref",
        text="Let's see if this works.",
        reference_audio=False,
        temperature=0.01,
        max_generate_length=64,
    ),
    NanoVLLMWarmupCase(
        name="short_ref_voice",
        text="Let's see if this works.",
        reference_audio=True,
        reference_duration_s=2.0,
        temperature=0.01,
        max_generate_length=64,
    ),
)


@dataclass(frozen=True)
class _PreparedSynthesis:
    started_at: float
    text: str
    control: str
    reference_wav: bytes | None
    reference_metadata: dict[str, Any]
    reference_prepare_ms: float
    sample_rate_hz: int


class NanoVLLMVoxCPMTTSRuntime:
    max_stream_chunk_bytes = 64 * 1024

    def __init__(self, *, model_name: str, model_settings: ModelSettings) -> None:
        self.model_name = model_name
        self.model_settings = model_settings
        self._server: Any | None = None
        self._model_info: dict[str, Any] = {}
        self._loop: asyncio.AbstractEventLoop | None = None
        self._loop_thread: threading.Thread | None = None
        self._loop_lock = threading.Lock()

    @property
    def runtime_capability(self) -> int:
        return max(1, int(self.model_settings.nanovllm_max_num_seqs))

    def load(self) -> None:
        self._start_loop()
        try:
            self._run_on_loop(self._load_async())
        except Exception:
            self.close()
            raise

    def close(self) -> None:
        server = self._server
        if server is not None and self._loop is not None:
            try:
                self._run_on_loop(server.stop())
            except Exception:
                LOGGER.exception("NanoVLLM VoxCPM stop failed model=%s", self.model_name)
        self._server = None
        self._model_info = {}
        self._stop_loop()

    def synthesize(self, request: ResponseRequest) -> EngineResult:
        if self._server is None:
            raise RuntimeError("NanoVLLM VoxCPM model is not loaded")
        prepared = self._prepare_synthesis(request)
        pcm_chunks: list[bytes] = []

        async def started_sink(_: int) -> None:
            return

        async def chunk_sink(_: int, __: int, pcm: bytes) -> None:
            pcm_chunks.append(pcm)

        result = self._run_on_loop(
            self._generate_pcm_async(
                request=request,
                prepared=prepared,
                started_sink=started_sink,
                chunk_sink=chunk_sink,
                cancelled=lambda: False,
            )
        )
        encode_started = time.perf_counter()
        audio = _pcm_wav_bytes(b"".join(pcm_chunks), sample_rate_hz=prepared.sample_rate_hz)
        metrics = dict(result.metrics)
        metrics["nanovllm_wav_encode_ms"] = (time.perf_counter() - encode_started) * 1000.0
        metrics["nanovllm_total_wall_ms"] = (time.perf_counter() - prepared.started_at) * 1000.0
        audio_seconds = result.total_sample_count / float(prepared.sample_rate_hz)
        metrics["realtime_factor"] = (
            (float(metrics["nanovllm_total_wall_ms"]) / 1000.0) / audio_seconds
            if audio_seconds > 0
            else 0.0
        )
        return EngineResult(
            audio=audio,
            mime_type="audio/wav",
            sample_rate_hz=prepared.sample_rate_hz,
            duration_ms=result.duration_ms,
            metrics=metrics,
            metadata=result.metadata,
        )

    def synthesize_stream(self, request: ResponseRequest, handle: SynthesisHandle) -> RuntimeStreamResult:
        if self._server is None:
            raise RuntimeError("NanoVLLM VoxCPM model is not loaded")
        prepared = self._prepare_synthesis(request)
        if handle.cancelled:
            raise SynthesisCancelled("synthesis was cancelled before reference encoding")

        async def started_sink(sample_rate_hz: int) -> None:
            handle.emit_started(sample_rate_hz=sample_rate_hz)

        async def chunk_sink(sequence_number: int, first_sample: int, pcm: bytes) -> None:
            await asyncio.to_thread(
                handle.emit_audio,
                sequence_number=sequence_number,
                first_sample=first_sample,
                pcm=pcm,
            )

        return self._run_on_loop(
            self._generate_pcm_async(
                request=request,
                prepared=prepared,
                started_sink=started_sink,
                chunk_sink=chunk_sink,
                cancelled=lambda: handle.cancelled,
            )
        )

    def _prepare_synthesis(
        self,
        request: ResponseRequest,
    ) -> _PreparedSynthesis:
        started_at = time.perf_counter()
        control = self._control_for_request(request)
        if _prompt_text_for_request(request):
            control = ""
        text = _voxcpm2_text(request.input, control)
        reference_started_at = time.perf_counter()
        reference_wav, reference_metadata = self._reference_wav(request)
        reference_prepare_ms = (time.perf_counter() - reference_started_at) * 1000.0
        sample_rate_hz = int(self._model_info.get("sample_rate") or 0)
        if sample_rate_hz <= 0:
            raise ValueError("NanoVLLM VoxCPM model did not expose a valid sample rate")
        return _PreparedSynthesis(
            started_at=started_at,
            text=text,
            control=control,
            reference_wav=reference_wav,
            reference_metadata=reference_metadata,
            reference_prepare_ms=reference_prepare_ms,
            sample_rate_hz=sample_rate_hz,
        )

    async def _load_async(self) -> None:
        try:
            from nanovllm_voxcpm import VoxCPM
        except ImportError as exc:
            raise RuntimeError("Install nano-vllm-voxcpm to use backend=nanovllm_voxcpm") from exc

        self._server = VoxCPM.from_pretrained(
            model=self.model_settings.nanovllm_model_id,
            devices=list(self.model_settings.nanovllm_devices),
            inference_timesteps=self.model_settings.nanovllm_inference_timesteps,
            max_num_batched_tokens=self.model_settings.nanovllm_max_num_batched_tokens,
            max_num_seqs=self.model_settings.nanovllm_max_num_seqs,
            max_model_len=self.model_settings.nanovllm_max_model_len,
            gpu_memory_utilization=self.model_settings.nanovllm_gpu_memory_utilization,
        )
        await self._server.wait_for_ready()
        self._model_info = _model_info_dict(await self._server.get_model_info())
        await self._warmup_async()

    async def _generate_pcm_async(
        self,
        *,
        request: ResponseRequest,
        prepared: _PreparedSynthesis,
        started_sink: Callable[[int], Awaitable[None]],
        chunk_sink: Callable[[int, int, bytes], Awaitable[None]],
        cancelled: Callable[[], bool],
    ) -> RuntimeStreamResult:
        server = self._server
        if server is None:
            raise RuntimeError("NanoVLLM VoxCPM model is not loaded")

        if cancelled():
            raise SynthesisCancelled("synthesis was cancelled before generation")
        await started_sink(prepared.sample_rate_hz)

        reference_latents: bytes | None = None
        reference_encode_ms = 0.0
        if prepared.reference_wav is not None:
            encode_started = time.perf_counter()
            reference_latents = await server.encode_latents(prepared.reference_wav, "wav")
            reference_encode_ms = (time.perf_counter() - encode_started) * 1000.0
        if cancelled():
            raise SynthesisCancelled("synthesis was cancelled after reference encoding")

        generation = request.generation.nanovllm_voxcpm
        cfg_value = (
            self.model_settings.nanovllm_cfg_value
            if generation.cfg_value is None
            else float(generation.cfg_value)
        )
        temperature = (
            self.model_settings.nanovllm_temperature
            if generation.temperature is None
            else float(generation.temperature)
        )
        max_generate_length = (
            self.model_settings.nanovllm_max_generate_length
            if generation.max_generate_length is None
            else int(generation.max_generate_length)
        )

        import numpy as np

        # Ultimate-cloning when the request pairs the reference WAV
        # with a transcript. Two sub-modes (see voxcpm2.py comment):
        #   UC2 (default): same latents passed as both ref and prompt.
        #   UC1: prompt-only; drop ref_audio_latents.
        prompt_text = _prompt_text_for_request(request)
        ultimate_use_reference = (
            prompt_text is not None and _ultimate_use_reference_for_request(request)
        )
        prepared.reference_metadata["ultimate_cloning"] = bool(prompt_text)
        prepared.reference_metadata["ultimate_cloning_with_reference"] = bool(ultimate_use_reference)
        include_ref_latents = reference_latents is not None and (
            not prompt_text or ultimate_use_reference
        )
        generate_kwargs: dict[str, Any] = {
            "target_text": prepared.text,
            "max_generate_length": max_generate_length,
            "temperature": temperature,
            "cfg_value": cfg_value,
        }
        if include_ref_latents:
            generate_kwargs["ref_audio_latents"] = reference_latents
        if prompt_text:
            generate_kwargs["prompt_latents"] = reference_latents
            generate_kwargs["prompt_text"] = prompt_text

        first_chunk_ms: float | None = None
        chunk_count = 0
        total_sample_count = 0
        generate_started = time.perf_counter()
        chunks = server.generate(**generate_kwargs)
        try:
            async for chunk in chunks:
                if cancelled():
                    raise SynthesisCancelled("synthesis was cancelled during generation")
                if first_chunk_ms is None:
                    first_chunk_ms = (time.perf_counter() - generate_started) * 1000.0
                samples = np.asarray(chunk, dtype=np.float32).reshape(-1)
                samples = np.clip(samples, -1.0, 1.0)
                pcm = (samples * 32767.0).astype("<i2", copy=False).tobytes()
                await chunk_sink(chunk_count, total_sample_count, pcm)
                chunk_count += 1
                total_sample_count += len(samples)
        finally:
            close = getattr(chunks, "aclose", None)
            if callable(close):
                await close()
        generate_wall_ms = (time.perf_counter() - generate_started) * 1000.0
        if chunk_count == 0:
            raise ValueError("NanoVLLM VoxCPM returned no audio chunks")

        audio_seconds = total_sample_count / float(prepared.sample_rate_hz)
        duration_ms = int(audio_seconds * 1000.0)
        total_wall_ms = (time.perf_counter() - prepared.started_at) * 1000.0
        metadata = {
            "engine": "nanovllm_voxcpm",
            "native_streaming": True,
            "model_id": self.model_settings.nanovllm_model_id,
            "language": request.language,
            "devices": list(self.model_settings.nanovllm_devices),
            "cfg_value": cfg_value,
            "temperature": temperature,
            "inference_timesteps": self.model_settings.nanovllm_inference_timesteps,
            "max_generate_length": max_generate_length,
            "control": prepared.control,
            **prepared.reference_metadata,
        }
        return RuntimeStreamResult(
            total_sample_count=total_sample_count,
            duration_ms=duration_ms,
            chunk_count=chunk_count,
            metrics={
                "nanovllm_total_wall_ms": total_wall_ms,
                "nanovllm_reference_prepare_wall_ms": prepared.reference_prepare_ms,
                "nanovllm_reference_encode_wall_ms": reference_encode_ms,
                "nanovllm_generate_wall_ms": generate_wall_ms,
                "nanovllm_first_chunk_wall_ms": first_chunk_ms,
                "nanovllm_chunks": chunk_count,
                "input_chars": len(request.input),
                "output_audio_seconds": audio_seconds,
                "realtime_factor": (total_wall_ms / 1000.0) / audio_seconds if audio_seconds > 0 else 0.0,
            },
            metadata=metadata,
        )

    def _control_for_request(self, request: ResponseRequest) -> str:
        preset = str(request.voice.preset or "").strip()
        if preset:
            raise ValueError("voice.preset is unsupported for nanovllm_voxcpm; send voice.instructions")
        return str(request.voice.instructions or "").strip()

    def _reference_wav(self, request: ResponseRequest) -> tuple[bytes | None, dict[str, Any]]:
        reference_audio = request.voice.reference_audio
        if reference_audio is None:
            return None, {"reference_audio": False}
        with tempfile.TemporaryDirectory(prefix="tts-pool-nanovllm-voxcpm-ref-") as tmpdir_name:
            tmpdir = Path(tmpdir_name)
            source_path = tmpdir / "source.wav"
            source_path.write_bytes(decode_reference_audio(reference_audio))
            original_duration_ms = _wav_duration_ms(source_path)
            max_duration_s = (
                self.model_settings.nanovllm_reference_max_duration_s
                if reference_audio.max_duration_s is None
                else max(1.0, min(60.0, float(reference_audio.max_duration_s)))
            )
            metadata: dict[str, Any] = {
                "reference_audio": True,
                "reference_mime_type": reference_audio.mime_type,
                "reference_max_duration_s": max_duration_s,
                "reference_source_duration_ms": original_duration_ms,
            }
            prompt_text = _prompt_text_for_request(request)
            if prompt_text and original_duration_ms > int(PROMPT_REFERENCE_MAX_DURATION_S * 1000):
                raise ValueError(
                    "voice.reference_audio with prompt_text may last at most "
                    f"{PROMPT_REFERENCE_MAX_DURATION_S:g} s; got {original_duration_ms / 1000:.1f} s"
                )
            skipped_clip_for_prompt_text = bool(prompt_text) and original_duration_ms > int(max_duration_s * 1000)
            if original_duration_ms <= int(max_duration_s * 1000) or prompt_text:
                metadata["reference_clipped"] = False
                metadata["reference_duration_ms"] = original_duration_ms
                metadata["reference_clip_skipped_for_prompt_text"] = skipped_clip_for_prompt_text
                return source_path.read_bytes(), metadata
            clipped_path = tmpdir / "reference.wav"
            clipped_duration_ms = _copy_wav_tail(source_path, clipped_path, max_duration_s=max_duration_s)
            metadata["reference_clipped"] = True
            metadata["reference_duration_ms"] = clipped_duration_ms
            metadata["reference_clip_skipped_for_prompt_text"] = False
            return clipped_path.read_bytes(), metadata

    async def _warmup_async(self) -> None:
        if not self.model_settings.nanovllm_warmup_enabled:
            return
        server = self._server
        if server is None:
            raise RuntimeError("NanoVLLM VoxCPM model is not loaded")

        cases = self.model_settings.nanovllm_warmup_cases or DEFAULT_WARMUP_CASES
        LOGGER.info("NanoVLLM VoxCPM warmup started model=%s cases=%s", self.model_name, len(cases))
        started = time.perf_counter()
        with tempfile.TemporaryDirectory(prefix="tts-pool-nanovllm-warmup-") as tmpdir_name:
            tmpdir = Path(tmpdir_name)
            reference_wavs: dict[float, bytes] = {}
            for index, case in enumerate(cases, start=1):
                reference_latents = None
                reference_encode_ms = 0.0
                if case.reference_audio:
                    reference_wav = reference_wavs.get(case.reference_duration_s)
                    if reference_wav is None:
                        reference_path = tmpdir / f"reference-{len(reference_wavs) + 1}.wav"
                        _write_warmup_reference_wav(reference_path, duration_s=case.reference_duration_s)
                        reference_wav = reference_path.read_bytes()
                        reference_wavs[case.reference_duration_s] = reference_wav
                    encode_started = time.perf_counter()
                    reference_latents = await server.encode_latents(reference_wav, "wav")
                    reference_encode_ms = (time.perf_counter() - encode_started) * 1000.0

                cfg_value = (
                    self.model_settings.nanovllm_cfg_value if case.cfg_value is None else float(case.cfg_value)
                )
                temperature = (
                    self.model_settings.nanovllm_temperature if case.temperature is None else float(case.temperature)
                )
                max_generate_length = (
                    self.model_settings.nanovllm_max_generate_length
                    if case.max_generate_length is None
                    else int(case.max_generate_length)
                )
                generate_started = time.perf_counter()
                chunks = 0
                async for _chunk in server.generate(
                    target_text=_voxcpm2_text(case.text, ""),
                    max_generate_length=max_generate_length,
                    temperature=temperature,
                    cfg_value=cfg_value,
                    ref_audio_latents=reference_latents,
                ):
                    chunks += 1
                generate_ms = (time.perf_counter() - generate_started) * 1000.0
                LOGGER.info(
                    "NanoVLLM VoxCPM warmup case completed model=%s index=%s/%s name=%s "
                    "reference_audio=%s temperature=%.3f "
                    "max_generate_length=%s reference_encode_ms=%.1f generate_ms=%.1f chunks=%s",
                    self.model_name,
                    index,
                    len(cases),
                    case.name or f"case_{index}",
                    case.reference_audio,
                    temperature,
                    max_generate_length,
                    reference_encode_ms,
                    generate_ms,
                    chunks,
                )
        LOGGER.info(
            "NanoVLLM VoxCPM warmup completed model=%s cases=%s wall_ms=%.1f",
            self.model_name,
            len(cases),
            (time.perf_counter() - started) * 1000.0,
        )

    def _start_loop(self) -> None:
        with self._loop_lock:
            if self._loop is not None:
                return
            loop = asyncio.new_event_loop()
            ready = threading.Event()
            thread = threading.Thread(
                target=_run_loop,
                args=(loop, ready),
                name=f"tts-pool-nanovllm-loop-{self.model_name}",
                daemon=True,
            )
            self._loop = loop
            self._loop_thread = thread
            thread.start()
            ready.wait()

    def _stop_loop(self) -> None:
        with self._loop_lock:
            loop = self._loop
            thread = self._loop_thread
            self._loop = None
            self._loop_thread = None
        if loop is not None:
            loop.call_soon_threadsafe(loop.stop)
        if thread is not None:
            thread.join(timeout=5.0)

    def _run_on_loop(self, coroutine: Any) -> Any:
        loop = self._loop
        if loop is None:
            raise RuntimeError("NanoVLLM VoxCPM event loop is not running")
        future = asyncio.run_coroutine_threadsafe(coroutine, loop)
        return future.result()


def _run_loop(loop: asyncio.AbstractEventLoop, ready: threading.Event) -> None:
    asyncio.set_event_loop(loop)
    ready.set()
    try:
        loop.run_forever()
    finally:
        loop.close()


def _model_info_dict(model_info: Any) -> dict[str, Any]:
    if isinstance(model_info, dict):
        return dict(model_info)
    model_dump = getattr(model_info, "model_dump", None)
    if callable(model_dump):
        return dict(model_dump())
    if hasattr(model_info, "_asdict"):
        return dict(model_info._asdict())
    return dict(getattr(model_info, "__dict__", {}))


def _pcm_wav_bytes(pcm: bytes, *, sample_rate_hz: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as writer:
        writer.setnchannels(1)
        writer.setsampwidth(2)
        writer.setframerate(sample_rate_hz)
        writer.writeframes(pcm)
    return buffer.getvalue()
