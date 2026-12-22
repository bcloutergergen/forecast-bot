"""Print what the account can see of a competition: its projects and rounds."""
import sys

from crunch.api import Client


def main(name):
    client = Client.from_env()
    try:
        competition = client.competitions.get(name)
    except Exception as error:  # noqa: BLE001
        print("competition not readable:", type(error).__name__, error)
        return 1
    for field in ("name", "display_name", "status", "format", "mode", "start", "end"):
        print(f"{field}: {getattr(competition, field, None)}")
    try:
        projects = competition.projects.list("@me")
    except Exception as error:  # noqa: BLE001
        print("projects not readable:", type(error).__name__, error)
        return 1
    print("number of projects:", len(projects))
    for project in projects:
        print("project:", getattr(project, "name", None))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1]))
