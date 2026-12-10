"""Gate the advisory PR Agent review and publish its Markdown to one PR comment."""

import base64
import json
import os
import re
import subprocess
import sys
from html import escape
from html.parser import HTMLParser
from pathlib import Path
from unicodedata import category, normalize

REPOSITORY = "hardikashah-eng/GrootEvaluationFramework"
BASE = "main"
MARKER = "<!-- pr-agent-review:"
BOT_ID = 41898282  # github-actions[bot] on github.com
ATTACHMENTS = {
    ".pdf",
    ".doc",
    ".docx",
    ".xls",
    ".xlsx",
    ".pptx",
    ".csv",
    ".zip",
    ".p12",
    ".pfx",
    ".pem",
    ".key",
}

MAX_DIFF_BYTES = 200_000
# Paths whose text never goes to the model: such a PR goes to manual review
# before its diff is fetched.
PRIVATE_DIRS = set()
PRIVATE_PREFIXES = ()

NOT_SENT = " No diff was sent to the model."
HUMAN_REVIEW = (
    "This change includes a document, binary file, or possible credential."
    " Please check it manually."
)


def api(endpoint, *args, payload=None, raw=False):
    command = ["gh", "api", f"repos/{REPOSITORY}/{endpoint}", *args]
    if payload is not None:
        command += ["--input", "-"]
    response = subprocess.run(
        command,
        input=json.dumps(payload).encode() if payload is not None else None,
        stdout=subprocess.PIPE,
        check=True,
    ).stdout
    return response if raw else json.loads(response)


def records(endpoint, fields):
    """Read JSON lines across all pages without passing unneeded fields on to the reviewer."""
    lines = api(
        endpoint + "?per_page=100", "--paginate", "--jq", f".[] | {fields} | @json", raw=True
    )
    return [json.loads(line) for line in lines.splitlines()]


def eligible(pr, event, name):
    if (
        pr["state"] != "open"
        or pr["draft"]
        or pr["base"]["ref"] != BASE
        or pr["base"]["repo"]["full_name"] != REPOSITORY
        or (pr["head"].get("repo") or {}).get("full_name") != REPOSITORY
    ):
        return False
    if name == "pull_request_target":
        source = event["pull_request"]
        return (
            event["action"] in ("opened", "ready_for_review")
            and not source["draft"]
            and pr["head"]["sha"] == source["head"]["sha"]
        )
    if (
        name == "issue_comment"
        and event["action"] == "created"
        and event["issue"].get("pull_request")
    ):
        comment = event["comment"]
        return comment["body"].strip() == "/review" and comment["user"]["id"] == pr["user"]["id"]
    return False


def private_path(name):
    name = name.casefold()
    path = Path(name)
    return (
        path.suffix in ATTACHMENTS
        or path.name == ".env"
        or path.name.startswith(".env.")
        or name.startswith(PRIVATE_PREFIXES)
        or bool(PRIVATE_DIRS.intersection(path.parts[:-1]))
    )


def hold(directory, reason):
    (directory / "review.md").write_text(reason + NOT_SENT, encoding="utf-8")


def prepare(pr, directory):
    number = pr["number"]
    # Ask gh for paths only. Check both sides of renames before requesting a diff.
    comparison = f"compare/{pr['base']['sha']}...{pr['head']['sha']}"
    # The compare API returns up to 300 files on its first page.
    # An incomplete listing goes to manual review.
    try:
        paths = api(comparison, "--jq", "[.files[] | [.filename, .previous_filename]] | @json")
    except subprocess.CalledProcessError:
        hold(
            directory, "GitHub could not supply the changed paths. Please review the PR manually."
        )
        return
    if len(paths) != pr["changed_files"]:
        hold(directory, "GitHub did not return every changed path.")
        return
    if any(private_path(n) for pair in paths for n in pair if n):
        hold(directory, HUMAN_REVIEW)
        return
    try:
        diff = api(comparison, "-H", "Accept: application/vnd.github.diff", raw=True)
    except subprocess.CalledProcessError:
        # GitHub can refuse to render a large comparison before we can measure its bytes.
        hold(directory, "GitHub could not supply the diff. Please review it manually.")
        return
    if len(diff) > MAX_DIFF_BYTES:
        hold(directory, "This diff exceeds 200 KB. Please review it manually.")
        return
    if not diff.strip():
        hold(directory, "GitHub returned an empty diff.")
        return
    if b"\nBinary files " in diff or b"\nGIT binary patch" in diff:
        hold(directory, HUMAN_REVIEW)
        return
    # The PR may have changed between its path listing and the diff request.
    latest = api(f"pulls/{number}")
    if latest["head"]["sha"] == pr["head"]["sha"] and latest["base"]["sha"] == pr["base"]["sha"]:
        (directory / "change.diff").write_bytes(diff)


def output(key, value):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf-8") as handle:
        print(f"{key}={value}", file=handle)


def export_review(directory):
    review = directory / "review.md"
    if not review.exists():
        return
    text = review.read_text(encoding="utf-8").strip()
    if not text:
        raise ValueError("PR Agent produced an empty review")
    # Bound the base64 job output as well as the final GitHub comment, including multibyte text.
    encoded = text.encode("utf-8")
    if len(encoded) > 60000:
        text = (
            encoded[:60000].decode("utf-8", errors="ignore")
            + "\n\n[Review truncated to fit a GitHub comment.]"
        )
    output("markdown", base64.b64encode(text.encode()).decode("ascii"))


class AdvisoryText(HTMLParser):
    """Read the visible findings from PR Agent's Markdown and HTML table, never rendering markup."""

    def __init__(self):
        super().__init__()
        self.parts = []

    def handle_data(self, data):
        self.parts.append(data)

    def handle_starttag(self, tag, attrs):
        if tag in {"br", "p", "tr", "li", "summary"}:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag in {"td", "th"}:
            self.parts.append(" ")


def omit_verdict_word(match):
    word = match[0]
    # Fold the Cyrillic e for matching without changing unrelated words.
    folded = word.casefold().replace("\u0435", "e")
    if folded in {"passed", "lgtm"} or folded.startswith("approv"):
        return "[coordinator verdict omitted]"
    return word


def quoted_findings(markdown):
    parser = AdvisoryText()
    try:
        parser.feed(markdown)
        parser.close()
        text = "".join(parser.parts)
    except (AssertionError, ValueError):
        # Malformed generated HTML is still safe to present as literal text.
        text = markdown
    text = "".join(char for char in normalize("NFKC", text) if category(char) != "Cf")
    # Treat Markdown underscores as delimiters and filter verdict words regardless of punctuation.
    text = re.sub(r"[^\W_]+", omit_verdict_word, text)
    literal = escape(text.strip(), quote=False)
    if len(literal) > 60000:
        literal = literal[:60000] + "\n[Findings truncated to fit a GitHub comment.]"
    return f"<pre>{literal}</pre>"


def publish(pr, markdown, run):
    number = pr["number"]
    # Authorship and marker must both match. Serialize publishers per PR in the workflow.
    comments = records(f"issues/{number}/comments", "{id, body, author: .user.id}")
    prior = None
    for comment in comments:
        marker = re.match(re.escape(MARKER) + r"(\d+)[.](\d+) -->\n", comment["body"] or "")
        if marker and comment["author"] == BOT_ID:
            if tuple(map(int, marker.groups())) > run:
                return
            prior = comment["id"]
            break
    body = (
        f"{MARKER}{run[0]}.{run[1]} -->\n"
        f"**PR Agent: Advisory, does not count as a review** · `{pr['head']['sha'][:12]}`\n\n"
        f"{quoted_findings(markdown)}\n\n"
        "The PR author can request a fresh review with `/review`."
    )
    if prior is None:
        api(f"issues/{number}/comments", "--method", "POST", payload={"body": body})
    else:
        api(f"issues/comments/{prior}", "--method", "PATCH", payload={"body": body})


def main(command):
    if os.environ["GITHUB_REPOSITORY"] != REPOSITORY:
        return
    event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text(encoding="utf-8"))
    name = os.environ["GITHUB_EVENT_NAME"]
    number = event["number"] if name == "pull_request_target" else event["issue"]["number"]
    pr = api(f"pulls/{int(number)}")
    if not eligible(pr, event, name):
        return
    if command == "prepare":
        directory = Path(os.environ["RUNNER_TEMP"]) / "pr-agent"
        directory.mkdir(mode=0o700)
        prepare(pr, directory)
        output("head", pr["head"]["sha"])
    elif command == "publish":
        if pr["head"]["sha"] == os.environ["REVIEW_HEAD"]:
            markdown = base64.b64decode(os.environ["REVIEW_MARKDOWN"], validate=True).decode()
            publish(
                pr,
                markdown,
                (int(os.environ["GITHUB_RUN_ID"]), int(os.environ["GITHUB_RUN_ATTEMPT"])),
            )
    else:
        raise ValueError("Unknown PR Agent operation")


if __name__ == "__main__":
    if sys.argv[1] == "export":
        export_review(Path(os.environ["RUNNER_TEMP"]) / "pr-agent")
    else:
        main(sys.argv[1])
