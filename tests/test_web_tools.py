"""Tests for web tools."""

from arlo_runtime.tools.web import _html_to_readable_text


def test_strips_scripts():
    html = '<html><script>alert("xss")</script><body>Hello</body></html>'
    text = _html_to_readable_text(html)
    assert "alert" not in text
    assert "Hello" in text


def test_strips_styles():
    html = "<html><style>body { color: red; }</style><body>Content</body></html>"
    text = _html_to_readable_text(html)
    assert "color" not in text
    assert "Content" in text


def test_strips_nav_footer():
    html = """
    <html>
    <body>
        <nav>Navigation</nav>
        <main>Main content</main>
        <footer>Footer</footer>
    </body>
    </html>
    """
    text = _html_to_readable_text(html)
    assert "Navigation" not in text
    assert "Footer" not in text
    assert "Main content" in text


def test_preserves_text():
    html = "<html><body><h1>Title</h1><p>Paragraph text.</p></body></html>"
    text = _html_to_readable_text(html)
    assert "Title" in text
    assert "Paragraph text." in text


def test_handles_empty_html():
    assert _html_to_readable_text("") == ""


def test_plain_text_passthrough():
    text = _html_to_readable_text("just plain text")
    assert "just plain text" in text
