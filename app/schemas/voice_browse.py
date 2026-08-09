from pydantic import BaseModel


class VoiceSummary(BaseModel):
    """One ElevenLabs voice-catalog entry (the pipeline's sole TTS provider,
    CLAUDE.md §2/§10.3)."""
    voice_id: str
    name: str
    description: str = ""
    gender: str | None = None
    language: str | None = None
    accent: str | None = None
    age: str | None = None
    preview_url: str | None = None
    provider: str


class VoiceBrowseResponse(BaseModel):
    voices: list[VoiceSummary]
    has_more: bool
    # Opaque pagination token — echo back as the next request's `cursor` param
    # (an ElevenLabs page number). Callers never need to interpret it themselves.
    next_cursor: str | None = None
