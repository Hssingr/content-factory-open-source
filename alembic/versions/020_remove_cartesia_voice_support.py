"""Remove Cartesia voice support — ElevenLabs becomes the sole TTS provider.

Phase 0 of code_report/elevenlabs_audio_design_roadmap.md: Cartesia's backend
integration, configuration, dependency, and UI are removed entirely.
ElevenLabs is now the only audio-generation provider this codebase calls.

- channel_voices.cartesia_pronunciation_dict_id is dropped — it was only
  ever read by Cartesia's Sonic 3/3.5 request formatting
  (_build_cartesia_tts_kwargs(), deleted from tts.py in the same phase).
- channel_voices.tts_model's server_default changes "sonic-2" -> "eleven_v3"
  — the project's real runtime default is now an ElevenLabs model.

No existing row's provider/voice_id/tts_model value is rewritten by this
migration. A persisted Cartesia voice ID is meaningless to ElevenLabs, and
silently reassigning it to a guessed ElevenLabs voice would violate this
codebase's "Voice IDs are operator-provided hard inputs" rule (CLAUDE.md §8)
and its "no silent fallbacks" Golden Rule. Instead, run_audio_generation()
(app/agents/agent3_audio/services/audio.py) now guards on
ChannelVoice.provider != "elevenlabs" at read time — a legacy row is
skipped for that language, logged (VOICE_PROVIDER_UNSUPPORTED_LEGACY),
never crashed on. The operator fixes it by re-saving the voice through
Agent 1's now-ElevenLabs-only picker. The channel_voices.provider column
itself is kept (not dropped) — it is the only way to detect a legacy row.

Revision ID: 020
Revises: 019
Create Date: 2026-08-09
"""

from alembic import op
import sqlalchemy as sa

revision = "020"
down_revision = "019"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.drop_column("channel_voices", "cartesia_pronunciation_dict_id")
    op.alter_column(
        "channel_voices",
        "tts_model",
        server_default="eleven_v3",
    )


def downgrade() -> None:
    op.add_column(
        "channel_voices",
        sa.Column("cartesia_pronunciation_dict_id", sa.String(length=128), nullable=True),
    )
    op.alter_column(
        "channel_voices",
        "tts_model",
        server_default="sonic-2",
    )
