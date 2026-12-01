from tars.core.errors import describe_error


def test_describe_error_is_the_class_name_without_the_message():
    assert describe_error(ValueError("sk-test-MARKER")) == "ValueError"
