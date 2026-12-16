import os

import pytest

from training.prepare_dataset import _get_process_rss_mb


@pytest.mark.skipif(os.name != "nt", reason="Exercises Windows process handles")
def test_current_process_working_set():
    assert _get_process_rss_mb() > 0
