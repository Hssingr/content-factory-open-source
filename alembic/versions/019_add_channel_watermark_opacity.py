"""Add channel watermark opacity + custom-watermark-upload support.

Follow-up to migration 018 (CLAUDE.md §8.9) — the derived watermark's
transparency is now operator-configurable per channel instead of a single
global settings constant. channels.watermark_opacity is NOT NULL with a
server_default matching settings.channel_watermark_opacity's own default
(0.55), so every existing channel row backfills to a real value and the
wizard's opacity slider always has something to show, even before a logo
is ever set.

No new column is needed for "custom watermark upload" — it writes to the
same channels.logo_watermark_path a derived watermark already occupies;
see app.agents.agent1_setup.services.channel_logo.save_uploaded_watermark().

Revision ID: 019
Revises: 018
Create Date: 2026-08-10
"""

from alembic import op
import sqlalchemy as sa

revision = "019"
down_revision = "018"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column(
        "channels",
        sa.Column("watermark_opacity", sa.Float(), nullable=False, server_default="0.55"),
    )


def downgrade() -> None:
    op.drop_column("channels", "watermark_opacity")
