# Third-Party Notices

This repository includes modified copies of third-party skills. Their licenses apply to those parts.

## Scientific Agent Skills (K-Dense Inc.) — `skills/aeon`, `skills/scikit-learn`, `skills/statistical-analysis`

Source: https://github.com/K-Dense-AI/scientific-agent-skills (commit 157fc7be3a4b6784821be0b58fa19d69b26990e0)

Changes: each `SKILL.md` gained a "TRFS Project Notes" section, a sentence in its `description`, and
a `customized-by` metadata line. All other files are unchanged. The `license:` field inside the aeon
and scikit-learn skills refers to the upstream libraries (BSD-3-Clause); the skill files are
distributed under the repository license below.

```
MIT License

Copyright (c) 2025 K-Dense Inc.

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.```

## AI Research Skills — autoresearch (Orchestra Research) — basis for `skills/trfs-autoresearch`

Source: Orchestra Research AI Research Skills (`@orchestra-research/ai-research-skills`), skill
`autoresearch` v1.0.0, declared `license: MIT` in its SKILL.md.

`trfs-autoresearch` is a modified version: `SKILL.md`, `references/skill-routing.md`,
`references/agent-continuity.md` and the templates were rewritten for TRFS research, and
`references/trfs-hypothesis-bank.md` was added. `references/progress-reporting.md` and
`templates/progress-presentation.html` are copied with a one-word change. The original skill is not
modified or replaced: `trfs-autoresearch` has a different name and can be installed next to it.
