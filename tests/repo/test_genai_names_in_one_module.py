from tests.repo import SRC, files_containing


def test_gen_ai_attribute_names_appear_in_one_module():  # OBS-04
    assert files_containing(SRC, "gen_ai.") == {SRC / "tars/tracing/genai.py"}
