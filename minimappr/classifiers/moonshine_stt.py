"""Direct ONNX Runtime Moonshine speech-to-text transcriber.

The model is fetched from Hugging Face once on first load, rather than
depending on the unmaintained ``useful-moonshine-onnx`` wrapper. Callers load
it in a worker thread, keeping model I/O and autoregressive decoding off the
audio ingest path.

Two surfaces:

- :class:`MoonshineTranscriber` decodes greedily and keeps the log-probability
  of every token it picked (:meth:`MoonshineTranscriber.decode`); a text-only
  ``transcribe(samples, sample_rate_hz) -> str`` convenience remains.
- :class:`MoonshineSpeechToTextEngine` is the C3 ``SpeechToTextEngine``
  (``core/speech_contracts.py``) registered under ``"moonshine"`` in
  ``classifiers/speech_to_text_engines.py``.

Confidence (Moonshine has no native score): the geometric mean of the
softmax probability of each greedily chosen token, end-of-sequence included,
i.e. ``exp(mean(log p(token_t | tokens_<t, audio)))``. It lies in (0, 1]
(1 only when every pick had probability 1) and drops when the decoder is
unsure, which is what noise, music and garbled speech do to it. When decoding
hits the token budget without emitting end-of-sequence (Moonshine's typical
repetition loop on non-speech), the missing end-of-sequence is charged at its
actual probability at the last step, so a runaway decode cannot look confident.

An empty transcript is a no-speech verdict, not a transcript: Moonshine emits
end-of-sequence first on noise, music and silence, and does so confidently
(measured p(EOS) 0.9-1.0), so the token score would rank those *above* clean
speech. For an empty transcript the confidence is instead the decoder's
probability of starting any content at the first step, ``1 - p(EOS_0)``,
floored like the token score. It is low for exactly the inputs that produced no
words, so a confidence threshold drops them along with garbled transcripts.
Moonshine has no word alignment, so word timings are always ``None``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy.signal import resample_poly

from minimappr.classifiers.onnxruntime_loading import import_onnxruntime
from minimappr.core.speech_contracts import SpeechToTextResult

MOONSHINE_ENGINE_NAME = "moonshine"
MOONSHINE_TARGET_SAMPLE_RATE_HZ = 16_000
DEFAULT_MOONSHINE_MODEL_ID = "onnx-community/moonshine-base-ONNX"
_ENCODER_FILENAME = "encoder_model_quantized.onnx"
_DECODER_FILENAME = "decoder_model_merged_quantized.onnx"
# Moonshine base is trained on English only.
MOONSHINE_SUPPORTED_LANGUAGE_PREFIXES = frozenset({"en"})


@dataclass(frozen=True, slots=True)
class MoonshineDecodeConfig:
    """Greedy-decode budget.

    ``max_tokens_per_audio_second``: Moonshine's reference decoder caps output at
    about 6 tokens per second of audio; English read speech is ~3-4 tokens/s, so
    the cap only bites on runaway (repetition-loop) decodes.
    ``minimum_reportable_confidence``: numerical floor so an underflowing
    ``exp`` of a very negative mean log-probability still satisfies the
    (0, 1] contract; it is far below any real score.
    """

    max_tokens_per_audio_second: float = 6.0
    minimum_reportable_confidence: float = 1e-12


@dataclass(frozen=True, slots=True)
class MoonshineDecodeResult:
    text: str
    # Natural-log probability of each token the greedy decoder chose (end-of-sequence included).
    chosen_token_log_probabilities: tuple[float, ...]
    reached_end_of_sequence: bool
    # Log-probability of end-of-sequence at the final step when the budget ran out first.
    final_step_end_of_sequence_log_probability: float | None
    # Log-probability of end-of-sequence at the first decoder step (no-speech score).
    first_step_end_of_sequence_log_probability: float
    audio_duration_seconds: float


class MoonshineUnavailableError(RuntimeError):
    """Raised when the configured direct ONNX Moonshine runtime cannot load."""


class UnsupportedSpeechLanguageError(ValueError):
    """The engine cannot transcribe the requested language (no silent English fallback)."""


def moonshine_confidence_from_decode(decode_result: MoonshineDecodeResult, decode_config: MoonshineDecodeConfig) -> float:
    """Geometric-mean chosen-token probability, or ``1 - p(EOS_0)`` for an empty transcript.

    See the module docstring for why.
    """
    if not decode_result.text:
        any_content_probability = float(-np.expm1(decode_result.first_step_end_of_sequence_log_probability))
        return float(min(1.0, max(decode_config.minimum_reportable_confidence, any_content_probability)))
    log_probabilities = list(decode_result.chosen_token_log_probabilities)
    if not decode_result.reached_end_of_sequence and decode_result.final_step_end_of_sequence_log_probability is not None:
        log_probabilities.append(decode_result.final_step_end_of_sequence_log_probability)
    if not log_probabilities:
        raise ValueError("Moonshine decode produced no tokens; confidence is undefined")
    confidence = float(np.exp(np.mean(log_probabilities)))
    return float(min(1.0, max(decode_config.minimum_reportable_confidence, confidence)))


def _log_softmax_last_axis(logits: np.ndarray) -> np.ndarray:
    logits64 = logits.astype(np.float64)
    shifted = logits64 - logits64.max(axis=-1, keepdims=True)
    return shifted - np.log(np.exp(shifted).sum(axis=-1, keepdims=True))


class MoonshineTranscriber:
    """Moonshine base transcriber backed by quantized ONNX models (loads in ``__init__``)."""

    def __init__(
        self,
        model_id: str = DEFAULT_MOONSHINE_MODEL_ID,
        cache_dir: Path | str | None = None,
        *,
        local_files_only: bool = False,
        decode_config: MoonshineDecodeConfig | None = None,
    ) -> None:
        self._decode_config = decode_config or MoonshineDecodeConfig()
        try:
            ort = import_onnxruntime()
            from huggingface_hub import snapshot_download
            from transformers import AutoConfig, AutoTokenizer
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise MoonshineUnavailableError(
                "Moonshine STT requires the 'stt' extra (pip install 'minimappr[stt]')"
            ) from exc

        try:
            snapshot_path = snapshot_download(
                repo_id=model_id,
                cache_dir=str(cache_dir) if cache_dir is not None else None,
                local_files_only=local_files_only,
                # One worker: huggingface_hub marks symlinks supported before testing them, so on
                # Windows parallel downloads skip its copy fallback and fail (WinError 1314).
                max_workers=1,
                allow_patterns=[
                    "config.json",
                    "generation_config.json",
                    "tokenizer*",
                    "special_tokens_map.json",
                    "added_tokens.json",
                    f"onnx/{_ENCODER_FILENAME}",
                    f"onnx/{_DECODER_FILENAME}",
                ],
            )
            model_path = Path(snapshot_path)
            encoder_path = model_path / "onnx" / _ENCODER_FILENAME
            decoder_path = model_path / "onnx" / _DECODER_FILENAME
            if not encoder_path.is_file() or not decoder_path.is_file():
                raise FileNotFoundError("Moonshine ONNX encoder or decoder artifact is missing")
            self._config = AutoConfig.from_pretrained(model_path, local_files_only=True)
            self._tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
            self._encoder_session = ort.InferenceSession(str(encoder_path))
            self._decoder_session = ort.InferenceSession(str(decoder_path))
        except Exception as exc:  # noqa: BLE001 - model download/load boundary
            raise MoonshineUnavailableError(f"Unable to load Moonshine ONNX model {model_id!r}: {exc}") from exc

        self._eos_token_id = int(self._config.eos_token_id)
        self._decoder_start_token_id = int(self._config.decoder_start_token_id)
        self._decoder_layers = int(self._config.decoder_num_hidden_layers)
        self._key_value_heads = int(self._config.decoder_num_key_value_heads)
        self._key_value_dimension = int(self._config.hidden_size // self._config.decoder_num_attention_heads)
        self._max_positions = int(self._config.max_position_embeddings)

    @property
    def decode_config(self) -> MoonshineDecodeConfig:
        # ``getattr``: unit tests build instances via ``__new__`` with stub sessions.
        return getattr(self, "_decode_config", None) or MoonshineDecodeConfig()

    def transcribe(self, samples: np.ndarray, sample_rate_hz: int) -> str:
        """Text-only convenience over :meth:`decode`; empty audio -> ``""``."""
        if np.asarray(samples).size == 0:
            return ""
        return self.decode(samples, sample_rate_hz).text

    def decode(self, samples: np.ndarray, sample_rate_hz: int) -> MoonshineDecodeResult:
        """Greedy decode keeping per-token log-probabilities. Raises on empty audio."""
        waveform = self._mono_waveform_at_target_rate(samples, sample_rate_hz)
        if waveform.size == 0:
            raise ValueError("Moonshine STT received empty audio")

        audio = np.ascontiguousarray(waveform[None, :], dtype=np.float32)
        audio_duration_seconds = audio.shape[-1] / MOONSHINE_TARGET_SAMPLE_RATE_HZ
        encoder_outputs = self._encoder_session.run(None, {"input_values": audio})[0]
        generated_tokens = np.array([[self._decoder_start_token_id]], dtype=np.int64)
        max_tokens = min(
            max(1, int(audio_duration_seconds * self.decode_config.max_tokens_per_audio_second)),
            self._max_positions,
        )
        past_key_values = self._empty_past_key_values(batch_size=audio.shape[0])
        chosen_token_log_probabilities: list[float] = []
        reached_end_of_sequence = False
        last_step_end_of_sequence_log_probability: float | None = None
        first_step_end_of_sequence_log_probability: float | None = None

        for token_index in range(max_tokens):
            use_cache_branch = token_index > 0
            decoder_inputs: dict[str, Any] = {
                "input_ids": generated_tokens[:, -1:],
                "encoder_hidden_states": encoder_outputs,
                "use_cache_branch": np.asarray([use_cache_branch], dtype=np.bool_),
                **past_key_values,
            }
            outputs = self._decoder_session.run(None, decoder_inputs)
            step_log_probabilities = _log_softmax_last_axis(outputs[0][:, -1, :])
            next_tokens = step_log_probabilities.argmax(axis=-1, keepdims=True).astype(np.int64)
            chosen_token_log_probabilities.append(float(step_log_probabilities[0, int(next_tokens[0, 0])]))
            last_step_end_of_sequence_log_probability = float(step_log_probabilities[0, self._eos_token_id])
            if first_step_end_of_sequence_log_probability is None:
                first_step_end_of_sequence_log_probability = last_step_end_of_sequence_log_probability
            self._update_past_key_values(past_key_values, outputs[1:], use_cache_branch=use_cache_branch)
            generated_tokens = np.concatenate((generated_tokens, next_tokens), axis=-1)
            if np.all(next_tokens == self._eos_token_id):
                reached_end_of_sequence = True
                break

        decoded = self._tokenizer.batch_decode(generated_tokens, skip_special_tokens=True)
        return MoonshineDecodeResult(
            text=str(decoded[0]).strip() if decoded else "",
            chosen_token_log_probabilities=tuple(chosen_token_log_probabilities),
            reached_end_of_sequence=reached_end_of_sequence,
            final_step_end_of_sequence_log_probability=(
                None if reached_end_of_sequence else last_step_end_of_sequence_log_probability
            ),
            first_step_end_of_sequence_log_probability=float(first_step_end_of_sequence_log_probability),
            audio_duration_seconds=float(audio_duration_seconds),
        )

    @staticmethod
    def _mono_waveform_at_target_rate(samples: np.ndarray, sample_rate_hz: int) -> np.ndarray:
        waveform = np.asarray(samples, dtype=np.float32)
        # MultiSensorBuffer uses the (channels, samples) convention, including
        # for a one-channel extraction. Moonshine takes one mono waveform per
        # batch item; a stray channel axis would make the encoder input rank 3.
        if waveform.ndim == 2:
            waveform = waveform.mean(axis=0, dtype=np.float32)
        elif waveform.ndim != 1:
            raise ValueError(
                f"Moonshine STT expects mono samples or a (channels, samples) array; received shape {waveform.shape}"
            )
        if sample_rate_hz <= 0:
            raise ValueError(f"sample_rate_hz must be positive, got {sample_rate_hz}")
        if sample_rate_hz != MOONSHINE_TARGET_SAMPLE_RATE_HZ and waveform.size > 0:
            waveform = resample_poly(waveform, up=MOONSHINE_TARGET_SAMPLE_RATE_HZ, down=sample_rate_hz).astype(
                np.float32
            )
        return waveform

    def _empty_past_key_values(self, *, batch_size: int) -> dict[str, np.ndarray]:
        return {
            f"past_key_values.{layer}.{module}.{key_or_value}": np.zeros(
                (batch_size, self._key_value_heads, 0, self._key_value_dimension),
                dtype=np.float32,
            )
            for layer in range(self._decoder_layers)
            for module in ("decoder", "encoder")
            for key_or_value in ("key", "value")
        }

    def _update_past_key_values(
        self,
        past_key_values: dict[str, np.ndarray],
        present_values: list[np.ndarray],
        *,
        use_cache_branch: bool,
    ) -> None:
        # Merged Moonshine decoder cache outputs follow the cache-input order.
        # Encoder cache is immutable after the first pass.
        for cache_name, present_value in zip(past_key_values, present_values):
            if not use_cache_branch or ".decoder." in cache_name:
                past_key_values[cache_name] = present_value


def require_moonshine_supported_language(language: str) -> str:
    """Normalised BCP-47 tag, or :class:`UnsupportedSpeechLanguageError`."""
    normalised = language.strip().lower()
    primary_subtag = normalised.replace("_", "-").split("-", 1)[0]
    if primary_subtag not in MOONSHINE_SUPPORTED_LANGUAGE_PREFIXES:
        raise UnsupportedSpeechLanguageError(
            f"Moonshine base transcribes English only; stt_language={language!r} is not supported"
        )
    return normalised


class MoonshineSpeechToTextEngine:
    """C3 ``SpeechToTextEngine`` over :class:`MoonshineTranscriber`.

    Construction is cheap; the model loads on first :meth:`transcribe` (or an
    explicit :meth:`load`) under a lock, so it can be built on the event loop
    and used from worker threads. Load failures raise
    :class:`MoonshineUnavailableError` on every call (no cached silent disable).
    """

    engine_name = MOONSHINE_ENGINE_NAME

    def __init__(
        self,
        *,
        model_id: str = DEFAULT_MOONSHINE_MODEL_ID,
        model_cache_dir: Path | str | None = None,
        local_files_only: bool = False,
        decode_config: MoonshineDecodeConfig | None = None,
        transcriber: MoonshineTranscriber | None = None,
    ) -> None:
        self._model_id = model_id
        self._model_cache_dir = model_cache_dir
        self._local_files_only = local_files_only
        self._decode_config = decode_config or MoonshineDecodeConfig()
        self._transcriber = transcriber
        self._load_lock = threading.Lock()

    @property
    def loaded(self) -> bool:
        return self._transcriber is not None

    def load(self) -> MoonshineTranscriber:
        with self._load_lock:
            if self._transcriber is None:
                self._transcriber = MoonshineTranscriber(
                    self._model_id,
                    self._model_cache_dir,
                    local_files_only=self._local_files_only,
                    decode_config=self._decode_config,
                )
            return self._transcriber

    def transcribe(self, samples: np.ndarray, sample_rate_hz: int, *, language: str) -> SpeechToTextResult:
        normalised_language = require_moonshine_supported_language(language)
        decode_result = self.load().decode(samples, sample_rate_hz)
        return SpeechToTextResult(
            text=decode_result.text,
            confidence=moonshine_confidence_from_decode(decode_result, self._decode_config),
            language=normalised_language,
            engine=self.engine_name,
            word_timings=None,
        )


__all__ = [
    "DEFAULT_MOONSHINE_MODEL_ID",
    "MOONSHINE_ENGINE_NAME",
    "MoonshineDecodeConfig",
    "MoonshineDecodeResult",
    "MoonshineSpeechToTextEngine",
    "MoonshineTranscriber",
    "MoonshineUnavailableError",
    "UnsupportedSpeechLanguageError",
    "moonshine_confidence_from_decode",
    "require_moonshine_supported_language",
]
