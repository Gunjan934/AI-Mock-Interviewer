"""interview integrity + device-check state

Revision ID: b1c2d3e4f5a6
Revises: e5f6a7b8c9d0
Create Date: 2026-12-04

Additive, nullable columns on interview_sessions recording that the
candidate passed the pre-interview camera + consent gate. No existing
column/table/relationship is altered; safe on populated tables.
"""
from alembic import op
import sqlalchemy as sa

# revision identifiers, used by Alembic.
revision = 'b1c2d3e4f5a6'
down_revision = 'e5f6a7b8c9d0'
branch_labels = None
depends_on = None


def upgrade():
    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.add_column(sa.Column('camera_verified_at', sa.DateTime(), nullable=True))
        batch_op.add_column(sa.Column('consent_accepted_at', sa.DateTime(), nullable=True))
        batch_op.add_column(sa.Column('mic_ready', sa.Boolean(), nullable=True))
        batch_op.add_column(sa.Column('screen_sharing', sa.Boolean(), nullable=True))


def downgrade():
    with op.batch_alter_table('interview_sessions', schema=None) as batch_op:
        batch_op.drop_column('screen_sharing')
        batch_op.drop_column('mic_ready')
        batch_op.drop_column('consent_accepted_at')
        batch_op.drop_column('camera_verified_at')
