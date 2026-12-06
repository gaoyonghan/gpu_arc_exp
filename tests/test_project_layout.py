import subprocess
import sys
from pathlib import Path
from shutil import copyfile

from src.config import PROJECT_DIR, load_json


def test_default_configs_store_weights_and_results_under_the_model():
    inference = load_json(PROJECT_DIR / "configs/inference.json")
    evaluation = load_json(PROJECT_DIR / "configs/evaluation.json")
    model_dir = Path("model") / inference["model_id"].replace("/", "__")
    checkpoint = Path(inference["model_path"])
    predictions = Path(inference["output"]["predictions"])
    metrics = Path(evaluation["output"])

    assert checkpoint == model_dir
    assert (PROJECT_DIR / checkpoint / "config.json").is_file()
    assert (PROJECT_DIR / checkpoint / "preprocessor_config.json").is_file()
    assert (PROJECT_DIR / checkpoint / "weights" / "pytorch_model.bin").is_file()
    assert predictions.is_relative_to(model_dir / "result")
    assert Path(evaluation["predictions"]) == predictions
    assert Path(evaluation["ground_truth"]).parent == predictions.parent
    assert metrics.parent == predictions.parent


def test_launcher_finds_project_venv_after_relocation(tmp_path):
    project = tmp_path / "relocated project"
    environment = project / "environment"
    venv = environment / "venv"
    (venv / "lib/python3.10/site-packages").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("include-system-site-packages = false\n")
    launcher = environment / "run.py"
    copyfile(PROJECT_DIR / "environment/run.py", launcher)
    (project / "probe.py").write_text("import sys\nprint(sys.prefix)\n")

    result = subprocess.run(
        [sys.executable, "-I", "-S", "-B", str(launcher), "probe"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )

    assert Path(result.stdout.strip()) == venv
