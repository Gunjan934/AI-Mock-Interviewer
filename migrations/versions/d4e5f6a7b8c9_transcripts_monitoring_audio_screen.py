"""Camera extension: transcripts, monitoring events, audio analysis, screen recordings

Revision ID: d4e5f6a7b8c9
Revises: c3d4e5f6a7b8
Create Date: 2026-11-29

Adds NEW tables only. No existing table/column/data modified. MySQL-compatible.
Downgrade drops only the new tables. No data is destroyed on upgrade.
"""
from alembic import op
import sqlalchemy as sa


revision = 'd4e5f6a7b8c9'
down_revision = 'c3d4e5f6a7b8'
branch_labels = None
depends_on = None


def upgrade():
    op.create_table(
        'interview_transcripts',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('interview_session_id', sa.Integer(), nullable=False),
        sa.Column('question_id', sa.Integer(), nullable=True),
        sa.Column('question_text', sa.Text(), nullable=True),
        sa.Column('transcript_text', sa.Text(), nullable=False),
        sa.Column('transcription_status', sa.String(length=32), nullable=False, server_default='pending'),
        sa.Column('transcription_source', sa.String(length=32), nullable=True),
        sa.Column('transcription_confidence', sa.Float(), nullable=True),
        sa.Column('answer_started_at', sa.DateTime(), nullable=True),
        sa.Column('answer_ended_at', sa.DateTime(), nullable=True),
        sa.Column('answer_duration_seconds', sa.Float(), nullable=True),
        sa.Column('recording_id', sa.Integer(), nullable=True),
        sa.Column('recording_offset_seconds', sa.Float(), nullable=True),
        sa.Column('segments', sa.JSON(), nullable=True),
        sa.Column('meta', sa.JSON(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id']),
        sa.ForeignKeyConstraint(['interview_session_id'], ['interview_sessions.id']),
        sa.ForeignKeyConstraint(['question_id'], ['session_questions.id']),
        sa.ForeignKeyConstraint(['recording_id'], ['interview_recordings.id']),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_interview_transcripts_user_id', 'interview_transcripts', ['user_id'])
    op.create_index('ix_interview_transcripts_interview_session_id', 'interview_transcripts', ['interview_session_id'])
    op.create_index('ix_interview_transcripts_question_id', 'interview_transcripts', ['question_id'])

    op.create_table(
        'interview_screen_recordings',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('interview_session_id', sa.Integer(), nullable=False),
        sa.Column('screen_video_path', sa.String(length=255), nullable=True),
        sa.Column('original_filename', sa.String(length=255), nullable=True),
        sa.Column('mime_type', sa.String(length=128), nullable=True),
        sa.Column('duration_seconds', sa.Float(), nullable=True),
        sa.Column('file_size', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('recording_status', sa.String(length=32), nullable=False, server_default='pending'),
        sa.Column('chunks_received', sa.Integer(), nullable=False, server_default='0'),
        sa.Column('checksum', sa.String(length=64), nullable=True),
        sa.Column('started_at_offset_seconds', sa.Float(), nullable=True),
        sa.Column('linked_recording_id', sa.Integer(), nullable=True),
        sa.Column('consent_given', sa.Boolean(), nullable=False, server_default=sa.text('0')),
        sa.Column('sharing_events', sa.JSON(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.Column('updated_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id']),
        sa.ForeignKeyConstraint(['interview_session_id'], ['interview_sessions.id']),
        sa.ForeignKeyConstraint(['linked_recording_id'], ['interview_recordings.id']),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_interview_screen_recordings_user_id', 'interview_screen_recordings', ['user_id'])
    op.create_index('ix_interview_screen_recordings_interview_session_id', 'interview_screen_recordings', ['interview_session_id'])
    op.create_index('ix_interview_screen_recordings_recording_status', 'interview_screen_recordings', ['recording_status'])

    op.create_table(
        'interview_monitoring_events',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('interview_session_id', sa.Integer(), nullable=False),
        sa.Column('event_type', sa.String(length=64), nullable=False),
        sa.Column('label', sa.String(length=128), nullable=True),
        sa.Column('event_timestamp', sa.DateTime(), nullable=True),
        sa.Column('timestamp_seconds', sa.Float(), nullable=True),
        sa.Column('duration_seconds', sa.Float(), nullable=True),
        sa.Column('source', sa.String(length=32), nullable=True),
        sa.Column('recording_id', sa.Integer(), nullable=True),
        sa.Column('screen_recording_id', sa.Integer(), nullable=True),
        sa.Column('meta', sa.JSON(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id']),
        sa.ForeignKeyConstraint(['interview_session_id'], ['interview_sessions.id']),
        sa.ForeignKeyConstraint(['recording_id'], ['interview_recordings.id']),
        sa.ForeignKeyConstraint(['screen_recording_id'], ['interview_screen_recordings.id']),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_interview_monitoring_events_user_id', 'interview_monitoring_events', ['user_id'])
    op.create_index('ix_interview_monitoring_events_interview_session_id', 'interview_monitoring_events', ['interview_session_id'])
    op.create_index('ix_interview_monitoring_events_event_type', 'interview_monitoring_events', ['event_type'])

    op.create_table(
        'interview_audio_analyses',
        sa.Column('id', sa.Integer(), nullable=False),
        sa.Column('user_id', sa.Integer(), nullable=False),
        sa.Column('interview_session_id', sa.Integer(), nullable=False),
        sa.Column('question_id', sa.Integer(), nullable=True),
        sa.Column('transcript_id', sa.Integer(), nullable=True),
        sa.Column('answer_duration_seconds', sa.Float(), nullable=True),
        sa.Column('speaking_duration_seconds', sa.Float(), nullable=True),
        sa.Column('speaking_pace_wpm', sa.Float(), nullable=True),
        sa.Column('word_count', sa.Integer(), nullable=True),
        sa.Column('pause_information', sa.JSON(), nullable=True),
        sa.Column('filler_word_count', sa.Integer(), nullable=True),
        sa.Column('filler_word_examples', sa.JSON(), nullable=True),
        sa.Column('repeated_word_count', sa.Integer(), nullable=True),
        sa.Column('repeated_word_examples', sa.JSON(), nullable=True),
        sa.Column('clarity_feedback', sa.Text(), nullable=True),
        sa.Column('delivery_feedback', sa.Text(), nullable=True),
        sa.Column('areas_for_improvement', sa.JSON(), nullable=True),
        sa.Column('analysis_status', sa.String(length=32), nullable=False, server_default='completed'),
        sa.Column('measured_signals', sa.JSON(), nullable=True),
        sa.Column('created_at', sa.DateTime(), nullable=True),
        sa.ForeignKeyConstraint(['user_id'], ['users.id']),
        sa.ForeignKeyConstraint(['interview_session_id'], ['interview_sessions.id']),
        sa.ForeignKeyConstraint(['question_id'], ['session_questions.id']),
        sa.ForeignKeyConstraint(['transcript_id'], ['interview_transcripts.id']),
        sa.PrimaryKeyConstraint('id'),
    )
    op.create_index('ix_interview_audio_analyses_user_id', 'interview_audio_analyses', ['user_id'])
    op.create_index('ix_interview_audio_analyses_interview_session_id', 'interview_audio_analyses', ['interview_session_id'])
    op.create_index('ix_interview_audio_analyses_question_id', 'interview_audio_analyses', ['question_id'])


def downgrade():
    op.drop_table('interview_audio_analyses')
    op.drop_table('interview_monitoring_events')
    op.drop_table('interview_screen_recordings')
    op.drop_table('interview_transcripts')
