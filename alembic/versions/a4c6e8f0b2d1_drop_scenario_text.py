"""drop scenario_text; scenario_data becomes the only (required) record

Revision ID: a4c6e8f0b2d1
Revises: 9d3e5b7a1c2f
Create Date: 2026-12-15 12:00:00.000000

"""
import json
import re
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = 'a4c6e8f0b2d1'
down_revision: Union[str, Sequence[str], None] = '9d3e5b7a1c2f'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None

_NAME_RE = re.compile(r"^\s*-?\s*Full name:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)
_GENDER_RE = re.compile(r"^\s*-?\s*Gender:\s*(.+?)\s*$", re.IGNORECASE | re.MULTILINE)


def _text_to_record(text: str) -> dict:
    """Wrap a legacy free-text scenario so no content is lost."""
    identity = {}
    m = _NAME_RE.search(text or "")
    if m and m.group(1).lower() != "not specified":
        identity["full_name"] = m.group(1)
    m = _GENDER_RE.search(text or "")
    if m and m.group(1).lower() != "not specified":
        identity["gender"] = m.group(1)
    record = {"patient_identity": identity} if identity else {}
    record["scenario_description"] = text or ""
    return record


def upgrade() -> None:
    conn = op.get_bind()
    scenario = sa.table(
        'scenario',
        sa.column('scenario_id', sa.String),
        sa.column('scenario_text', sa.String),
        sa.column('scenario_data', sa.JSON),
    )
    rows = conn.execute(
        sa.select(scenario.c.scenario_id, scenario.c.scenario_text).where(
            scenario.c.scenario_data.is_(None)
        )
    ).fetchall()
    for scenario_id, text in rows:
        conn.execute(
            scenario.update()
            .where(scenario.c.scenario_id == scenario_id)
            .values(scenario_data=_text_to_record(text))
        )

    op.alter_column('scenario', 'scenario_data', existing_type=sa.JSON(), nullable=False)
    op.drop_column('scenario', 'scenario_text')


def downgrade() -> None:
    op.add_column('scenario', sa.Column('scenario_text', sa.String(), nullable=True))
    op.alter_column('scenario', 'scenario_data', existing_type=sa.JSON(), nullable=True)
    # Best effort: restore text for rows that came from the legacy backfill
    conn = op.get_bind()
    scenario = sa.table(
        'scenario',
        sa.column('scenario_id', sa.String),
        sa.column('scenario_text', sa.String),
        sa.column('scenario_data', sa.JSON),
    )
    for scenario_id, data in conn.execute(
        sa.select(scenario.c.scenario_id, scenario.c.scenario_data)
    ).fetchall():
        if isinstance(data, str):
            data = json.loads(data)
        desc = (data or {}).get("scenario_description")
        if desc:
            conn.execute(
                scenario.update()
                .where(scenario.c.scenario_id == scenario_id)
                .values(scenario_text=desc)
            )
