"""Pure-CPU fresh-user workflow validator for README.md, QUICKSTART.md, and WINDOWS11_LAPTOP_QUALIFICATION.md.

Catches four common documentation regressions automatically:
1. Placeholder ``--bootstrap-hf <...>`` tokens instead of a real pinned HF repo@revision.
2. Undefined shell / PowerShell variables (``$VAR`` / ``$env:VAR``) referenced in runnable blocks.
3. Evaluating a checkpoint path that does not match the trained output directory in the same walkthrough.
4. Invoking ``.venv-cpu\\...\\check_env.py`` or ``.venv-train\\...\\check_env.py`` before creating that venv.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
WORKFLOW_DOCS = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "docs/QUICKSTART.md",
    REPO_ROOT / "docs/WINDOWS11_LAPTOP_QUALIFICATION.md",
)

_BUILTINS_SH = {"PWD", "HOME", "PATH", "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "HF_HUB_CACHE"}
_BUILTINS_PS = {"PWD", "PATH", "PYTHONPATH", "CUDA_VISIBLE_DEVICES", "LOCALAPPDATA", "SYSTEMROOT", "ERRORACTION", "SHAREDBIN"}

_FENCE_RE = re.compile(r"```(bash|sh|shell|powershell|ps1)\n(.*?)```", re.DOTALL)


def _iter_blocks(doc: Path) -> list[tuple[str, str]]:
    text = doc.read_text(encoding="utf-8")
    return [(lang, body) for lang, body in _FENCE_RE.findall(text)]


def test_no_placeholder_bootstrap_hf_in_workflow_docs() -> None:
    for doc in WORKFLOW_DOCS:
        text = doc.read_text(encoding="utf-8")
        assert not re.search(r"--bootstrap-hf\s+<", text), f"Placeholder --bootstrap-hf in {doc.name}"
        assert not re.search(r"--bootstrap-box-source\s+<", text), f"Placeholder --bootstrap-box-source in {doc.name}"
        if "--bootstrap-hf" in text:
            assert "rynem8/so101-newton-assets@" in text, f"Unpinned --bootstrap-hf in {doc.name}"


def test_workflow_blocks_define_vars_before_use() -> None:
    # Track cumulative definitions per language within each doc (walkthrough sections share state).
    for doc in WORKFLOW_DOCS:
        defined_sh = set(_BUILTINS_SH)
        defined_ps = set(_BUILTINS_PS)
        for lang, body in _iter_blocks(doc):
            if lang in ("bash", "sh", "shell"):
                for raw_line in body.splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    # Record exports / assignments on this line
                    m_exp = re.match(r"^(?:export\s+)?([A-Z][A-Z0-9_]*)=", line)
                    if m_exp:
                        defined_sh.add(m_exp.group(1))
                    # Check referenced $VAR / ${VAR} (ignoring ${VAR:-default})
                    for m in re.finditer(r"\$(?:\{([A-Z][A-Z0-9_]*)(?::-([^}]*))?\}|([A-Z][A-Z0-9_]*))", line):
                        name = m.group(1) or m.group(3)
                        has_default = m.group(2) is not None
                        if has_default or name in defined_sh:
                            continue
                        raise AssertionError(f"{doc.name}: undefined bash var ${name} in: {line}")
            else:
                for raw_line in body.splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    m_env = re.match(r"^\$env:([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
                    if m_env:
                        defined_ps.add(m_env.group(1).upper())
                    m_var = re.match(r"^\$([A-Za-z_][A-Za-z0-9_]*)\s*=", line)
                    if m_var:
                        defined_ps.add(m_var.group(1).upper())
                    for m in re.finditer(r"\$env:([A-Za-z_][A-Za-z0-9_]*)", line):
                        nm = m.group(1).upper()
                        # Ignore write targets like `$env:FOO = ...` or `Remove-Item Env:FOO`
                        if m.start() == 0 and "=" in line:
                            continue
                        assert nm in defined_ps, f"{doc.name}: undefined PowerShell $env:{m.group(1)} in: {line}"
                    for m in re.finditer(r"(?<!\\)\$([A-Za-z_][A-Za-z0-9_]*)\b", line):
                        nm = m.group(1).upper()
                        if nm == "ENV":
                            continue
                        assert nm in defined_ps, f"{doc.name}: undefined PowerShell ${m.group(1)} in: {line}"


def test_windows_quickstart_executes_before_hashing_and_matches_eval_checkpoint() -> None:
    qs = (REPO_ROOT / "docs/QUICKSTART.md").read_text(encoding="utf-8")
    win_section = qs.split("## Self-Contained `handover` Walkthrough — Windows 11 PowerShell", 1)[1].split("\n---\n", 1)[0]
    exec_pos = win_section.find("--out outputs\\win_handover_5 --execute --explicit-go")
    hash_pos = win_section.find("Get-FileHash $MANIFEST")
    assert exec_pos != -1, "Windows walkthrough must run generate --execute --explicit-go"
    assert hash_pos != -1 and exec_pos < hash_pos, "Windows walkthrough must --execute generate BEFORE hashing manifest"
    assert "--out outputs\\win_act_probe" in win_section
    assert "--checkpoint outputs\\win_act_probe\\checkpoints\\d<draws>_u<updates>\\pretrained_model_ema" in win_section
    assert "outputs\\win_act\\pretrained_model_ema" not in win_section


def test_windows_laptop_doc_creates_venvs_before_check_env() -> None:
    doc = (REPO_ROOT / "docs/WINDOWS11_LAPTOP_QUALIFICATION.md").read_text(encoding="utf-8")
    venv_cpu_pos = doc.find("uv venv --python 3.12 .venv-cpu")
    venv_train_pos = doc.find("uv venv --python 3.12 .venv-train")
    cpu_check_pos = doc.find(r".\.venv-cpu\Scripts\python.exe scripts\check_env.py")
    train_check_pos = doc.find(r".\.venv-train\Scripts\python.exe scripts\check_env.py")
    assert venv_cpu_pos != -1 and cpu_check_pos > venv_cpu_pos, "check_env.py on .venv-cpu called before venv creation"
    assert venv_train_pos != -1 and train_check_pos > venv_train_pos, "check_env.py on .venv-train called before venv creation"
