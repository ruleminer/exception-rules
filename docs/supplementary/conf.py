"""Build the reviewer supplement independently of notebooks and API imports."""

project = "exception-rules — Supplementary materials"
author = "Dawid Macha, Łukasz Wróbel, Łukasz Macha, Marek Sikora"
copyright = "2026, the authors"
root_doc = "supplementary_materials"
extensions = ["sphinx.ext.mathjax"]
include_patterns = [root_doc + ".rst", "supplementary/**"]
html_theme = "alabaster"
html_title = project
html_show_sourcelink = False
html_theme_options = {"page_width": "1120px", "body_max_width": "900px"}
highlight_language = "text"
