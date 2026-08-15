"""Shared parent-aware story-blueprint resolution."""

from sqlalchemy.orm import Session

from app.models import Content


def resolve_story_blueprint_content(content: Content, db: Session) -> Content:
    """Return the Content row that owns the effective blueprint.

    Parent-backed Shorts use their live parent row; parents and Solo Shorts
    keep their own row. A missing parent safely leaves the original content as
    owner so callers receive an empty blueprint rather than crashing.
    """
    if (
        not getattr(content, "story_blueprint", None)
        and getattr(content, "parent_content_id", None)
        and callable(getattr(db, "get", None))
    ):
        parent = db.get(Content, content.parent_content_id)
        if parent is not None:
            return parent
    return content


def resolve_effective_story_blueprint(content: Content, db: Session) -> dict:
    """Return this content's blueprint or its parent-backed Short blueprint."""
    owner = resolve_story_blueprint_content(content, db)
    return getattr(owner, "story_blueprint", None) or {}
