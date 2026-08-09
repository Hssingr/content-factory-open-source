import uuid
from sqlalchemy import Boolean, Float, String, ForeignKey, UniqueConstraint
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.dialects.postgresql import UUID

from app.database import Base


class ChannelVoice(Base):
    __tablename__ = "channel_voices"
    __table_args__ = (
        UniqueConstraint("channel_id", "language", "gender", name="uq_channel_voice_language_gender"),
    )

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    channel_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("channels.id", ondelete="CASCADE"), nullable=False)
    language: Mapped[str] = mapped_column(String(10), nullable=False)
    # Roadmap Phase D1 — one voice per (channel, language, gender); Agent 3
    # selects between a language's configured genders based on the story
    # blueprint's protagonist_gender (app/agents/agent3_audio/services/audio.py).
    # "feminine" | "masculine". Every pre-existing row backfills to "feminine"
    # via the migration's server_default — identical to today's single-voice
    # behavior; the operator adds masculine rows through the Agent 1 UI.
    # (Migration 012 originally set server_default="masculine" here, the
    # inverse of its own stated intent — fixed going forward by migration
    # 016; see code_report/agent1_frontend_backend_audit_2026_07_30.md.)
    gender: Mapped[str] = mapped_column(String(16), nullable=False, server_default="feminine")
    # TTS provider for this language's voice. ElevenLabs is the pipeline's
    # sole audio-generation provider (CLAUDE.md §2/§10.3 — Cartesia support
    # was removed). This column is kept (not dropped) purely as the
    # legacy-detection signal: a pre-existing row can still carry a stale
    # non-"elevenlabs" value from before that removal, and
    # `run_audio_generation()` (app/agents/agent3_audio/services/audio.py)
    # checks it explicitly, skipping that one language non-fatally
    # (`VOICE_PROVIDER_UNSUPPORTED_LEGACY`) rather than crashing or silently
    # reassigning it to a guessed ElevenLabs voice ID.
    provider: Mapped[str] = mapped_column(String(32), nullable=False, default="elevenlabs")
    voice_id: Mapped[str] = mapped_column(String(128), nullable=False)
    emotion: Mapped[str] = mapped_column(String(64), nullable=True)
    music_style: Mapped[str] = mapped_column(String(64), nullable=True)
    use_case: Mapped[str | None] = mapped_column(String(64), nullable=True)

    # TTS model — ElevenLabs model identifier: "eleven_v3" | "eleven_multilingual_v2"
    # | "eleven_flash_v2_5".
    tts_model: Mapped[str] = mapped_column(String(64), nullable=False, server_default="eleven_v3")

    # Per-voice overrides for ElevenLabs VoiceSettings.
    # When set, these take full precedence over the emotion preset defaults in tts.py.
    stability_override: Mapped[float | None] = mapped_column(Float, nullable=True)
    similarity_override: Mapped[float | None] = mapped_column(Float, nullable=True)
    style_override: Mapped[float | None] = mapped_column(Float, nullable=True)
    # speed_override takes full precedence over speed_profile + emotion delta when set.
    speed_override: Mapped[float | None] = mapped_column(Float, nullable=True)
    use_speaker_boost: Mapped[bool] = mapped_column(Boolean, nullable=False, server_default="true")

    # ElevenLabs eleven_v3 only: maps to stability float — "creative"=0.30 | "natural"=0.65 | "robust"=0.85
    # NULL defaults to "natural" (0.65). Ignored for other ElevenLabs models.
    v3_stability_preset: Mapped[str | None] = mapped_column(String(16), nullable=True)

    # Base speed multiplier. Emotion speed delta is added on top; clamped to [0.7, 1.2].
    # "slow"=0.85 | "normal"=0.97 | "fast"=1.05 | "very_fast"=1.12
    # speed_override takes full precedence when set.
    speed_profile: Mapped[str] = mapped_column(String(16), nullable=False, server_default="normal")

    channel: Mapped["Channel"] = relationship("Channel", back_populates="voices")
