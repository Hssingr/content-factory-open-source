import uuid
from sqlalchemy import Float, String, Boolean, Text, ForeignKey
from sqlalchemy.orm import Mapped, mapped_column, relationship
from sqlalchemy.dialects.postgresql import UUID

from app.database import Base


class Channel(Base):
    __tablename__ = "channels"

    id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id: Mapped[uuid.UUID] = mapped_column(UUID(as_uuid=True), ForeignKey("users.id", ondelete="CASCADE"), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    niche: Mapped[str] = mapped_column(String(255), nullable=False)
    tone: Mapped[str] = mapped_column(String(255), nullable=False)
    active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)

    # Channel logo + derived watermark (see CLAUDE.md §8.9). logo_path/
    # logo_source/logo_watermark_path are nullable — a logo is optional; a
    # channel with none renders no watermark. Paths are relative to
    # settings.media_path, matching every other media-path convention in
    # this codebase (audio/video/thumbnails). watermark_opacity is the
    # operator-chosen transparency level (0.0-1.0), NOT NULL with a
    # server_default matching settings.channel_watermark_opacity's own
    # default — every channel has a real value even before a logo is set,
    # so the wizard's opacity slider always has something to show.
    logo_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    logo_source: Mapped[str | None] = mapped_column(String(20), nullable=True)  # "uploaded" | "generated"
    logo_watermark_path: Mapped[str | None] = mapped_column(String(500), nullable=True)
    watermark_opacity: Mapped[float] = mapped_column(Float, nullable=False, default=0.55)

    user: Mapped["User"] = relationship("User", back_populates="channels")
    config: Mapped["ChannelConfig"] = relationship("ChannelConfig", back_populates="channel", uselist=False)
    languages: Mapped[list["ChannelLanguage"]] = relationship("ChannelLanguage", back_populates="channel")
    voices: Mapped[list["ChannelVoice"]] = relationship("ChannelVoice", back_populates="channel")
    sources: Mapped[list["ChannelSource"]] = relationship("ChannelSource", back_populates="channel")
    platforms: Mapped[list["ChannelPlatform"]] = relationship("ChannelPlatform", back_populates="channel")
    publish_timings: Mapped[list["ChannelPublishTiming"]] = relationship("ChannelPublishTiming", back_populates="channel")
    contents: Mapped[list["Content"]] = relationship("Content", back_populates="channel")
