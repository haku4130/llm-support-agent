from support_agent.domain import Usage


def test_usage_add_is_fieldwise() -> None:
    a = Usage(1, 2, 3, 4)
    b = Usage(10, 20)
    assert a + b == Usage(11, 22, 3, 4)
