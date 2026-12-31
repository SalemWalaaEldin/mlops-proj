"""Configure the linked FinAgent Vercel project without printing secret values."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

from dotenv import dotenv_values

ROOT = Path(__file__).resolve().parents[1]
TEAM = "team_bzKXe69ZGH8mnkzWqBtD9ZjZ"
SCOPE = "alykabbani5s-projects"
PROJECT = "finagent-mlops"
REQUIRED = ("GROQ_API_KEY", "PINECONE_API_KEY", "SEC_USER_AGENT")
OPTIONAL = (
    "GROQ_MODEL", "PINECONE_INDEX_NAME", "PINECONE_CLOUD", "PINECONE_REGION",
    "EMBEDDING_MODEL", "LANGCHAIN_API_KEY", "LANGCHAIN_TRACING_V2", "LANGCHAIN_PROJECT",
)


def configuration(root: Path = ROOT) -> tuple[dict, dict[str, str]]:
    link = json.loads((root / ".vercel/project.json").read_text(encoding="utf-8"))
    if link.get("orgId") != TEAM or link.get("projectName") != PROJECT:
        raise ValueError("Wrong Vercel project/workspace; stop and check the project link.")
    values = dotenv_values(root / ".env")
    missing = [key for key in REQUIRED if not values.get(key)]
    if missing:
        raise ValueError("Missing local settings: " + ", ".join(missing))
    selected = {key: values[key] for key in (*REQUIRED, *OPTIONAL) if values.get(key)}
    return link, selected


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Validate locally without uploading.")
    args = parser.parse_args()
    try:
        link, values = configuration()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"Configuration stopped: {exc}\n")
    print(f"Target: {SCOPE}/{PROJECT}")
    if args.check:
        print("Local configuration valid. Variable names: " + ", ".join(values))
        return
    cli = shutil.which("vercel.cmd") or shutil.which("vercel")
    if cli is None:
        parser.exit(1, "Vercel CLI is not installed.\n")

    def invoke(arguments, value=None):
        result = subprocess.run([cli, *arguments, "--scope", SCOPE, "--non-interactive"],
                                cwd=ROOT, input=value, text=True, capture_output=True)
        if result.returncode:
            error = result.stderr + result.stdout
            for key, secret in values.items():
                if "API_KEY" in key:
                    error = error.replace(secret, "[redacted]")
            parser.exit(1, "Vercel command failed:\n" + error + "\n")

    # Verify the explicit project context before any environment mutation.
    invoke(["project", "inspect", link["projectId"]])
    for key, value in values.items():
        sensitivity = "--sensitive" if "API_KEY" in key else "--no-sensitive"
        invoke(["env", "add", key, "production", "--force", "--yes", sensitivity], value)
        print(f"Configured {key}")
    print("Production settings configured. Local .env was not uploaded.")


if __name__ == "__main__":
    main()
