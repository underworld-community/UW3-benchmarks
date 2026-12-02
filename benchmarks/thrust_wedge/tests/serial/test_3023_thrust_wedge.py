"""Report why the archived thrust-wedge case is outside numerical CI coverage."""

import pytest

pytestmark = pytest.mark.level_3


def test_thrust_wedge_quantitative_reference():
    pytest.skip("The legacy yield law and quantitative reference are unresolved; see the case README.")
