import uuid

from fastapi import APIRouter, Depends, Query

from app.schemas.voice_browse import VoiceBrowseResponse
from app.services.auth import get_current_user_id
from app.agents.agent1_setup.services import elevenlabs_voices

router = APIRouter(prefix="/api/agent1", tags=["agent1-voices"])


@router.get("/voices", response_model=VoiceBrowseResponse)
def list_voices(
    search: str | None = Query(None, description="Free-text search across name/description"),
    gender: str | None = Query(None, description="Free-text, e.g. male|female"),
    language: str | None = Query(None, description="Language/locale code, e.g. en"),
    accent: str | None = Query(None),
    age: str | None = Query(None),
    use_case: str | None = Query(None),
    cursor: str | None = Query(None, description="Opaque next_cursor from a previous response"),
    page_size: int = Query(20, ge=1, le=100),
    user_id: uuid.UUID = Depends(get_current_user_id),
):
    """Browse ElevenLabs' voice catalog — paginated and filtered the same
    way ElevenLabs' own Voice Library lets an operator browse it
    (`get_shared()`). ElevenLabs is this pipeline's sole TTS provider
    (CLAUDE.md §2/§10.3).

    This is Agent 1 setup-time tooling only: it helps the operator find a
    real Voice ID to paste into a Voice card; it never validates or writes
    a `ChannelVoice` row itself (that remains `PUT .../voices`, unchanged).
    """
    return elevenlabs_voices.list_shared_voices(
        search=search, gender=gender, age=age, accent=accent,
        language=language, use_case=use_case,
        page_size=page_size, cursor=cursor,
    )
