"""
HTML report: CLI-style trace blocks and the standalone page.

Copyright (c) 2026 Keysight Technologies, Inc.
"""

import html
from pathlib import Path

from ..grading import TraceResult
from ..messages import path_text
from ..rule_config import ERROR, WARNING
from .common import CODE_WIDTH, SEVERITY_WIDTH, block_rows


def html_block(trace: Path, result: TraceResult, gate: str = "") -> list[str]:
    """Render one trace as a preformatted block laid out like the CLI."""
    css = {ERROR: "err", WARNING: "warn"}
    indent = " " * (2 + CODE_WIDTH + 2 + SEVERITY_WIDTH + 2)
    lines = [f'<span class="path">{html.escape(path_text(trace))}</span>']
    for rule, severity, message in block_rows(result, gate):
        head, *more = message.split("\n")
        link = f'<a href="#{rule.lower()}">{rule}</a>' if rule else ""
        pad = " " * (CODE_WIDTH - len(rule))
        lines.append(
            f"  {link}{pad}  "
            f'<span class="{css.get(severity, "ok")}">'
            f"{severity.ljust(SEVERITY_WIDTH)}</span>  {html.escape(head)}"
        )
        lines += [indent + html.escape(line) for line in more]
    return ['<pre class="cli">' + "\n".join(lines) + "</pre>", ""]


# Stylesheet for the HTML report; follows the viewer's light or dark theme
HTML_STYLE = """
:root { color-scheme: light dark; --fg: #1f2328; --bg: #fff;
  --muted: #59636e; --line: #d1d9e0; --head: #f6f8fa; --link: #0969da;
  --err: #cf222e; --warn: #9a6700; --ok: #1a7f37; }
@media (prefers-color-scheme: dark) { :root { --fg: #f0f6fc; --bg: #0d1117;
  --muted: #9198a1; --line: #3d444d; --head: #151b23; --link: #4493f8;
  --err: #ff7b72; --warn: #d29922; --ok: #3fb950; } }
body { margin: 0 auto; max-width: 72rem; padding: 2rem 1rem;
  font: 15px/1.5 system-ui, sans-serif; color: var(--fg); background: var(--bg); }
a { color: var(--link); }
h1, h2 { border-bottom: 1px solid var(--line); padding-bottom: .3em; }
code { font: 0.9em ui-monospace, monospace; background: var(--head);
  padding: .1em .3em; border-radius: 4px; }
table { border-collapse: collapse; display: block; overflow-x: auto;
  margin: 0 0 1rem; }
th, td { border: 1px solid var(--line); padding: .35em .7em;
  text-align: left; vertical-align: top; }
th { background: var(--head); }
pre.cli { font: 13px/1.45 ui-monospace, monospace; background: var(--head);
  border: 1px solid var(--line); border-radius: 6px; padding: .8em 1em;
  overflow-x: auto; }
pre.cli .path { text-decoration: underline; }
pre.cli .err { color: var(--err); }
pre.cli .warn { color: var(--warn); }
pre.cli .ok { color: var(--ok); }
pre.cli a { color: var(--muted); }
hr { border: 0; border-top: 1px solid var(--line); margin: 2rem 0; }
"""


def render_html(report: str) -> str:
    """Convert the markdown report into a standalone HTML page."""
    import markdown

    body = markdown.markdown(report, extensions=["tables", "toc"])
    return (
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n'
        f"<title>Chakra Linter Report</title>\n<style>{HTML_STYLE}</style>\n"
        f"</head>\n<body>\n{body}\n</body>\n</html>"
    )
