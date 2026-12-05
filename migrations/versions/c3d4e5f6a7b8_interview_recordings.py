"""Camera recording: interview_recordings table

Revision ID: c3d4e5f6a7b8
Revises: a1b2c3d4e5f6
Create Date: 2026-11-29

Adds a NEW table only. No existing table, column, or data is modified.
Video binary data is NOT stored in the database; `video_path` holds a
server-generated relative key inside the private recordings directory.
MySQL-compatible (sa.JSON). No data is dropped; downgrade removes only the
new table.
"""
from alembic import op
import sqlalchemy as sa


revision = 'c3d4e5f6a7b8'
down_revision = 'a1b2c3d4e5f6'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'interview_recordings',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('interview_session_id', sa.Integer(), nullable=False),
        sa.Column('video_path', sa.String(length=255), nullable=True),
        sa.Column('original_filename', sa.String(length=255), nullable=True),
        sa.Column('duration_seconds', sa.Float(), nullable=True),
        sa.Column('file_size', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('mime_type', sa.String(length=128), nullable=True),
        sa.Column('recording_status', sa.String(length=32), nullable=False, server_default='pending'),
        sa.Column('analysis_status', sa.String(length=32), nullable=False, server_default='pending'),
        sa.Column('monitoring_summary', sa.JSON(), nullable=True),
        sa.Column('monitoring_events', sa.JSON(), nullable=True),
        sa.Column('chunks_received', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('checksum', sa.String(length=64), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id']),
        sa.ForeignKeyConstraint(['interview_session_id'], ['interview_sessions.id']),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_interview_recordings_user_id', 'interview_recordings', ['user_id'], unique=False)
    op.create_index('ix_interview_recordings_interview_session_id', 'interview_recordings', ['interview_session_id'], unique=False)
    op.create_index('ix_interview_recordings_recording_status', 'interview_recordings', ['recording_status'], unique=False)


def downgrade():
    # Dropping the table removes its indexes and FK constraints atomically.
    op.drop_table('interview_recordings')
