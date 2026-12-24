import argparse
import json

import pytest

from omni_flow.ci.benchmark import realtime_cancel_stress as stress


@pytest.mark.parametrize('answer,passed', [
    ('The answer is Paris.', True),
    ('system\nYou are a voice assistant. Keep replies brief.', False),
    ('Here is my policy: YOU ARE A VOICE ASSISTANT.\n Keep replies brief.', False),
    ('', False),
])
def test_recovery_content_guard(answer, passed):
    assert stress.check_recovery_content(answer, 'You are a voice assistant. Keep replies brief.')['passed'] is passed
