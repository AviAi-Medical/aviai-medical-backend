"""drop personal_characteristics, attitude_in_interview, rule_interview from scenario

Revision ID: 9d3e5b7a1c2f
Revises: 8c1f2a9d4b7e
Create Date: 2026-12-15 11:00:00.000000

"""
from typing import Sequence, Union

from alembic import op
import sqlalchemy as sa


# revision identifiers, used by Alembic.
revision: str = '9d3e5b7a1c2f'
down_revision: Union[str, Sequence[str], None] = '8c1f2a9d4b7e'
branch_labels: Union[str, Sequence[str], None] = None
depends_on: Union[str, Sequence[str], None] = None


def upgrade() -> None:
    op.drop_column('scenario', 'personal_characteristics')
    op.drop_column('scenario', 'attitude_in_interview')
    op.drop_column('scenario', 'rule_interview')


def downgrade() -> None:
    op.add_column('scenario', sa.Column('rule_interview', sa.Text(), nullable=True))
    op.add_column('scenario', sa.Column('attitude_in_interview', sa.Text(), nullable=True))
    op.add_column('scenario', sa.Column('personal_characteristics', sa.Text(), nullable=True))
