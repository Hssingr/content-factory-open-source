"""Agent 7 — publishing.

Roadmap: code_report/agent7_publisher_and_credential_verification_roadmap.md.
Runs after Agent 6 approves metadata (``Content.status ==
"METADATA_APPROVED"``) and publishes a content item's render to the
channel's connected platform account, using credentials Agent 1's
Credentials step (CLAUDE.md §8.10) verified.

Implemented: TikTok (Phase 1 — ``services/tiktok_publisher.py``), driven
today only from the operator harness (``test_pipeline/test_full_pipeline.py``,
behind ``--publish-tiktok``, never on by default). Not yet built: Facebook/
Instagram/YouTube publishers, the ``dispatch_publishing()`` Beat-task wiring,
and any operator-facing manual-trigger API/UI — see the roadmap doc for the
remaining phases and the open ``PublishSchedule.content_id`` binding design
question (§7.6) this phase deliberately does not resolve.
"""
