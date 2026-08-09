"""Add extensible section-level audio-design metadata to audio_files.

Revision ID: 021
Revises: 020
Create Date: 2026-08-09
"""

from alembic import op
import sqlalchemy as sa
from sqlalchemy.dialects import postgresql

revision = "021"
down_revision = "020"
branch_labels = None
depends_on = None


def upgrade() -> None:
    op.add_column("audio_files", sa.Column("audio_design", postgresql.JSONB(), nullable=True))


def downgrade() -> None:
    op.drop_column("audio_files", "audio_design")
