"""Add channel logo + derived watermark fields.

Channel logo feature (CLAUDE.md §8.9) — additive, nullable columns. A logo
is optional: existing channels backfill to NULL on all three columns, which
renders no watermark on that channel's videos (see
app.agents.agent5_render.services.remotion_builder's watermark props
construction, gated on channel.logo_watermark_path being non-empty).

channels.logo_path: path (relative to media_path) to the accepted original
logo image, PNG-normalized regardless of source format. NULL until an
operator accepts an uploaded or generated logo.

channels.logo_source: "uploaded" | "generated" — which path produced the
accepted logo. NULL alongside logo_path when no logo is set.

channels.logo_watermark_path: path (relative to media_path) to the derived
white-on-transparent watermark PNG, re-derivable at any time from
logo_path via app.agents.agent1_setup.services.channel_logo.derive_watermark().

Revision ID: 018
Revises: 017
Create Date: 2026-08-06
"""

from alembic import op
import sqlalchemy as sa

revision = "018"
down_revision = "017"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("channels", sa.Column("logo_path", sa.String(500), nullable=True))
    op.add_column("channels", sa.Column("logo_source", sa.String(20), nullable=True))
    op.add_column("channels", sa.Column("logo_watermark_path", sa.String(500), nullable=True))


def downgrade() -> None:
    op.drop_column("channels", "logo_watermark_path")
    op.drop_column("channels", "logo_source")
    op.drop_column("channels", "logo_path")
