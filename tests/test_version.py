import audiolm


def test_version_is_a_string():
    assert isinstance(audiolm.__version__, str)
    assert audiolm.__version__.count(".") >= 2
