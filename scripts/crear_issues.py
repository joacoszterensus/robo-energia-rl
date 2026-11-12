"""Crea o sincroniza labels, milestones e issues en GitHub a partir de scripts/issues.json.

Uso:
    python scripts/crear_issues.py --repo joacoszterensus/robo-energia-rl --dry-run
    python scripts/crear_issues.py --repo joacoszterensus/robo-energia-rl

Requiere: gh CLI logueado con permiso `repo`.
Es idempotente: no duplica labels, milestones ni issues con el mismo título.
Si un issue ya existe y su cuerpo en el JSON cambió, actualiza el cuerpo en GitHub
(el JSON es la fuente de verdad del texto; los comentarios y checks en GitHub no se tocan).
Los issues se crean en el orden del JSON, así que en un repo nuevo quedan numerados 1..N.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent


def gh(*args: str, entrada: str | None = None) -> str:
    resultado = subprocess.run(
        ["gh", *args], input=entrada, capture_output=True, text=True
    )
    if resultado.returncode != 0:
        sys.exit(f"Error en gh {' '.join(args[:3])}: {resultado.stderr.strip()}")
    return resultado.stdout


def gh_json(*args: str) -> list | dict:
    salida = gh(*args)
    return json.loads(salida) if salida.strip() else []


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--repo", required=True, help="dueño/nombre del repo")
    parser.add_argument("--archivo", default=str(RAIZ / "scripts" / "issues.json"))
    parser.add_argument("--dry-run", action="store_true", help="solo muestra qué haría")
    args = parser.parse_args()

    datos = json.loads(Path(args.archivo).read_text(encoding="utf-8"))
    repo = args.repo
    seco = args.dry_run

    nombres_labels = {l["name"] for l in datos["labels"]}
    titulos_milestones = {m["title"] for m in datos["milestones"]}
    for i, issue in enumerate(datos["issues"], start=1):
        faltan = set(issue["labels"]) - nombres_labels
        if faltan:
            sys.exit(f"Issue {i} usa labels inexistentes: {faltan}")
        if issue["milestone"] not in titulos_milestones:
            sys.exit(f"Issue {i} usa milestone inexistente: {issue['milestone']}")

    # Labels
    existentes = {
        l["name"] for l in gh_json("label", "list", "--repo", repo, "--limit", "200", "--json", "name")
    }
    for label in datos["labels"]:
        accion = "actualizar" if label["name"] in existentes else "crear"
        print(f"[label] {accion}: {label['name']}")
        if not seco:
            gh("label", "create", label["name"], "--repo", repo, "--force",
               "--color", label["color"], "--description", label["description"])

    # Milestones
    existentes_m = {
        m["title"] for m in gh_json("api", f"repos/{repo}/milestones?state=all&per_page=100")
    }
    for m in datos["milestones"]:
        if m["title"] in existentes_m:
            print(f"[milestone] ya existe: {m['title']}")
            continue
        print(f"[milestone] crear: {m['title']} (vence {m['due_on']})")
        if not seco:
            gh("api", f"repos/{repo}/milestones", "--method", "POST",
               "-f", f"title={m['title']}",
               "-f", f"description={m['description']}",
               "-f", f"due_on={m['due_on']}T23:59:00Z")

    # Issues
    existentes_i = {
        i["title"]: i for i in gh_json("issue", "list", "--repo", repo, "--state", "all",
                                       "--limit", "500", "--json", "title,number,body")
    }
    for n, issue in enumerate(datos["issues"], start=1):
        actual = existentes_i.get(issue["title"])
        if actual is not None:
            if actual["body"].strip() == issue["body"].strip():
                print(f"[issue {n:2d}] sin cambios: {issue['title']}")
            else:
                print(f"[issue {n:2d}] actualizar cuerpo de #{actual['number']}: {issue['title']}")
                if not seco:
                    gh("issue", "edit", str(actual["number"]), "--repo", repo,
                       "--body-file", "-", entrada=issue["body"])
            continue
        print(f"[issue {n:2d}] crear: {issue['title']}  "
              f"<{issue['milestone']}> {','.join(issue['labels'])}")
        if not seco:
            url = gh("issue", "create", "--repo", repo, "--title", issue["title"],
                     "--body-file", "-", "--label", ",".join(issue["labels"]),
                     "--milestone", issue["milestone"], entrada=issue["body"])
            print(f"            {url.strip()}")


if __name__ == "__main__":
    main()
