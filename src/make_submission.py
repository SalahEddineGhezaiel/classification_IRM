"""Build the zip for Google Classroom. Run it again whenever the report changes.

python -m src.make_submission
Output: submission/classification_IRM/ and submission/classification_IRM.zip (git-ignored: they
contain the Word report with real MRI images and the patient numbers of the CSV files).
"""
import shutil
import subprocess
from pathlib import Path

from src.predict import FINAL_MODEL

FOLDER = Path("submission/classification_IRM")
GITHUB = "https://github.com/SalahEddineGhezaiel/classification_IRM"
NOT_SUBMITTED = (".claude/", "CLAUDE.md", ".gitignore", "docs/oral_notes.md")
# Not on GitHub, so added by name: private file -> place in the package.
PRIVATE = {"report/private/rapport.docx": "rapport.docx",
           FINAL_MODEL.as_posix(): FINAL_MODEL.as_posix(),
           "data/selection.csv": "data/selection.csv",
           "data/patient_split.csv": "data/patient_split.csv",
           "data/splits.csv": "data/splits.csv"}

README = f"""Classification ACR d'images IRM mammaires - Projet semestriel 4, sujet 1

Prototype académique. Non destiné au diagnostic médical.
CONFIDENTIEL : rapport.docx contient des images IRM et data/ des numéros de patientes.
Ne pas publier ce dossier.

GitHub : {GITHUB}
Le dépôt GitHub est privé pour protéger la confidentialité des données : l'accès est donné sur invitation.
Rapport : rapport.docx
Modèle final : {FINAL_MODEL.as_posix()} (poids, classes et paramètres de prétraitement)

Démarrer l'application (Windows, Python 3.13), dans PowerShell, depuis ce dossier :

  python -m venv .venv
  .venv\\Scripts\\Activate.ps1
  (Get-Content requirements.txt) -replace 'cu126', 'cpu' | Set-Content requirements-cpu.txt
  pip install -r requirements-cpu.txt
  python -m streamlit run app.py

Si PowerShell refuse d'activer l'environnement, lancer d'abord :
  Set-ExecutionPolicy -Scope Process RemoteSigned

Avec un GPU NVIDIA : pip install -r requirements.txt
Pas d'image IRM sous la main : "python -m src.make_fake_data" crée des images synthétiques
dans data/fake/. Les autres commandes sont dans README.md.
"""


def package_files():
    """Source file -> place in the package. Only files tracked by git are taken, so private data
    cannot slip in, plus the five private files listed above."""
    tracked = subprocess.run(["git", "ls-files", "-z"], capture_output=True, check=True,
                             encoding="utf-8").stdout.split("\0")
    files = {f: f for f in tracked if f and not f.startswith(NOT_SUBMITTED)}
    return {**files, **PRIVATE}


def main():
    files = package_files()
    missing = [f for f in files if not Path(f).is_file()]
    if missing:
        raise SystemExit(f"missing files, nothing was built: {missing}")
    if FOLDER.parent.exists():
        shutil.rmtree(FOLDER.parent)  # start clean: no file of an older package stays
    for source, target in files.items():
        (FOLDER / target).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, FOLDER / target)
    # BOM: older Windows programs then read the accents correctly
    (FOLDER / "LISEZMOI.txt").write_text(README, encoding="utf-8-sig")
    archive = Path(shutil.make_archive(str(FOLDER), "zip", FOLDER.parent, FOLDER.name))
    print(f"{len(files) + 1} files -> {archive} ({archive.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
