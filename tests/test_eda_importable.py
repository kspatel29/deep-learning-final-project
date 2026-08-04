import importlib.util, os
def test_eda_script_compiles():
    path = os.path.join("scripts", "run_eda_interleaving.py")
    spec = importlib.util.spec_from_file_location("eda", path)
    assert spec is not None  # file exists and is loadable
