# Writing mathematics for GitHub

Display equations use `math` fences. Inline formulas use GitHub's dollar-and-backtick form when they contain set braces, asterisks, or other Markdown-sensitive characters:

~~~text
```math
i^* \in \arg\max_{i\in A} w_i
```

The selected set is $`\{A,B\}`$.
~~~

Use `\lt` and `\gt` inside formulas. In table cells, use `\lvert` and `\rvert` for absolute values or cardinalities; a literal vertical bar can split the cell even inside backticks. Use `\lVert` and `\rVert` for norms. These choices preserve mathematical notation through GitHub's Markdown and HTML processing.

From the repository root, run:

```console
python scripts/check_markdown_math.py
python -m unittest discover -s tests -p test_markdown_math.py
```

The checker scans Git-tracked Markdown by default; pass explicit paths to check new files before staging. It catches known formatting risks, including the Weight Greedy formula that previously produced a superscript error. It uses only the Python standard library. The workflow runs these checks when documentation changes.

After publication, inspect the changed GitHub pages as well: static checks cannot reproduce every frontend rendering rule. GitHub's supported syntax is documented in [Writing mathematical expressions](https://docs.github.com/en/get-started/writing-on-github/working-with-advanced-formatting/writing-mathematical-expressions).
