"""add structured scenario_data to scenario

Revision ID: 8c1f2a9d4b7e
Revises: 434fee0ef9a4
Create Date: 2026-12-15 10:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '8c1f2a9d4b7e'
down_revision: Union[str, Sequence[str], None] = '434fee0ef9a4'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.add_column('scenario', sa.Column('scenario_data', sa.JSON(), nullable=True))


def downgrade() -> None:
    op.drop_column('scenario', 'scenario_data')
