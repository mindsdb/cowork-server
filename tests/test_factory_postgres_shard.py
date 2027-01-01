"""The factory-postgres shards run each file of the Factory's PostgreSQL selection once."""

from pathlib import Path

import pytest
import yaml

from scripts.factory_postgres_shard import selected_files, shard_files

WORKFLOW = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "tests-services.yml"


def test_the_workflows_shards_share_the_whole_selection():
    numbers = yaml.safe_load(WORKFLOW.read_text())["jobs"]["factory-postgres-shards"]["strategy"]["matrix"]["number"]
    files = selected_files()
    shards = [shard_files(number=number, shards=len(numbers)) for number in numbers]

    assert numbers == list(range(1, len(numbers) + 1))
    assert all(shards)
    assert sorted(name for shard in shards for name in shard) == sorted(files)
    assert len(set(files)) == len(files) and all(Path(name).is_file() for name in files)


@pytest.mark.parametrize("number", [0, 4])
def test_a_shard_outside_the_run_is_refused(number):
    with pytest.raises(ValueError, match="is not one of 3"):
        shard_files(number=number, shards=3)
