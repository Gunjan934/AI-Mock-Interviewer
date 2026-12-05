"""add interview_sessions.title (display rename; keeps role intact)

Revision ID: e5f6a7b8c9d0
Revises: d4e5f6a7b8c9
Create Date: 2026-11-30 12:00:00.000000

Smallest safe schema change for Interview History "Rename": a nullable
display-title column. Does NOT alter `role`, answers, evaluations, or any
other data. `role` remains the interview role; `title or role` is displayed.
"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = 'e5f6a7b8c9d0'
down_revision = 'd4e5f6a7b8c9'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.add_column(sa.Column('title', sa.String(length=255), nullable=True))


def downgrade():
    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.drop_column('title')
