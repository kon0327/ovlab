"""Standard experiment navigation, separate from generic artifact copying."""
from __future__ import annotations

import html
from urllib.parse import urlsplit

from ovlab_report_sdk.plugin import ReportModuleValidationError

def safe_href(value):
    if not isinstance(value, str) or not value or "\\" in value or any(ord(char) < 32 for char in value):
        raise ReportModuleValidationError("Report navigation requires a relative local link")
    parsed = urlsplit(value)
    if parsed.scheme or parsed.netloc or value.startswith("/"):
        raise ReportModuleValidationError("Report navigation requires a relative local link")
    return value


def add_navigation(contents, href):
    href = html.escape(safe_href(href), quote=True)
    anchor = f'<a class="experiment-return" href="{href}">← Experiment overview</a>'
    if '<div class="related">' in contents:
        return contents.replace('<div class="related">', '<div class="related">' + anchor, 1)
    navigation = '<nav aria-label="Experiment navigation" style="padding:.5rem 1.25rem;margin:0;background:#eaf2fb;font:600 14px/1.5 system-ui,sans-serif"><span style="display:inline-flex;align-items:center;min-height:44px">' + anchor + '</span></nav>'
    return contents.replace('</header>', '</header>' + navigation, 1)
