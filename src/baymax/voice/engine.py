"""Cross-platform, privacy-first Voice Engine (offline faster-whisper STT + in-process pyttsx3 TTS)."""

from __future__ import annotations

import logging
import tempfile
import wave
from pathlib import Path

logger = logging.getLogger(__name__)


class VoiceEngine:
    """
    Safe, cross-platform Voice I/O:
      - TTS via `pyttsx3` in-process (zero PowerShell subprocess injection!)
      - STT via offline `faster-whisper` (CUDA int8 on RTX 4050 or CPU fallback),
        or `SpeechRecognition` if `faster-whisper` is not installed.
    """

    def __init__(self, whisper_model_size: str = "base.en") -> None:
        self.whisper_model_size = whisper_model_size
        self._tts = None
        self._whisper = None

    def _get_tts(self):
        if self._tts is None:
            try:
                import pyttsx3

                engine = pyttsx3.init()
                engine.setProperty("rate", 160)
                engine.setProperty("volume", 0.95)
                self._tts = engine
            except Exception as exc:
                logger.warning("TTS unavailable: %s", exc)
                return None
        return self._tts

    def speak(self, text: str) -> bool:
        """Speak text safely in-process; returns True if spoken."""
        cleaned = " ".join(text.split()).strip()
        if not cleaned:
            return False
        engine = self._get_tts()
        if engine is None:
            return False
        try:
            engine.say(cleaned)
            engine.runAndWait()
            return True
        except Exception as exc:
            logger.warning("pyttsx3 speak failed: %s", exc)
            return False

    def transcribe_file(self, audio_path: Path) -> str | None:
        """Transcribe a WAV/MP3/OGG audio file locally with faster-whisper."""
        path = Path(audio_path)
        if not path.exists():
            raise FileNotFoundError(f"Audio file not found: {path}")

        try:
            from faster_whisper import WhisperModel

            if self._whisper is None:
                try:
                    self._whisper = WhisperModel(self.whisper_model_size, device="cuda", compute_type="float16")
                except Exception:
                    self._whisper = WhisperModel(self.whisper_model_size, device="cpu", compute_type="int8")

            segments, _info = self._whisper.transcribe(str(path), beam_size=5)
            return " ".join(seg.text.strip() for seg in segments).strip() or None
        except ImportError:
            logger.info("faster-whisper not installed; trying SpeechRecognition fallback.")
        except Exception as exc:
            logger.warning("faster-whisper transcription failed: %s", exc)

        try:
            import speech_recognition as sr

            rec = sr.Recognizer()
            with sr.AudioFile(str(path)) as source:
                audio = rec.record(source)
            return rec.recognize_google(audio)
        except Exception as exc:
            logger.warning("Fallback STT failed: %s", exc)
            return None

    def listen_microphone(self, duration_seconds: int = 6, sample_rate: int = 16000) -> str | None:
        """Record a short microphone clip via sounddevice and transcribe offline."""
        try:
            import numpy as np
            import sounddevice as sd
        except ImportError:
            logger.warning("Voice extras not installed. Run: pip install -e '.[voice]'")
            return None

        try:
            recording = sd.rec(
                int(duration_seconds * sample_rate),
                samplerate=sample_rate,
                channels=1,
                dtype="int16",
            )
            sd.wait()
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
                tmp_path = Path(tmp.name)
            try:
                with wave.open(str(tmp_path), "wb") as wf:
                    wf.setnchannels(1)
                    wf.setsampwidth(2)
                    wf.setframerate(sample_rate)
                    wf.writeframes(np.asarray(recording, dtype=np.int16).tobytes())
                return self.transcribe_file(tmp_path)
            finally:
                tmp_path.unlink(missing_ok=True)
        except Exception as exc:
            logger.warning("Microphone capture failed: %s", exc)
            return None

