"""Regression cases for the formulas that broke on GitHub's Markdown path."""

from __future__ import annotations

import unittest

from scripts.check_markdown_math import scan_markdown


WEIGHT_GREEDY = r"""i^*\in\arg\max_{i\in A}w_i,\qquad
S\leftarrow S\cup\{i^*\},\qquad
A\leftarrow A\setminus(\{i^*\}\cup N_H(i^*)).
"""


class MarkdownMathTests(unittest.TestCase):
    def codes(self, text: str) -> set[str]:
        return {issue.code for issue in scan_markdown(text).issues}

    def test_original_weight_greedy_display_is_caught(self):
        # Actual docs/03_methods.md formula behind the superscript error.
        result = scan_markdown("An iteration is\n\n$$\n" + WEIGHT_GREEDY + "$$\n")
        self.assertEqual([issue.code for issue in result.issues], ["bare-display"])
        self.assertEqual(result.issues[0].line, 3)
        self.assertEqual(len(result.formulas), 1)

    def test_math_fence_preserves_original_weight_greedy_expression(self):
        original = scan_markdown("$$\n" + WEIGHT_GREEDY + "$$\n")
        fixed = scan_markdown("```math\n" + WEIGHT_GREEDY + "```\n")
        self.assertFalse(fixed.issues)
        self.assertEqual(original.formulas[0].text.strip(), fixed.formulas[0].text.strip())
        # i^* is legal TeX; protection fixes the Markdown layer.
        self.assertIn("i^*", fixed.formulas[0].text)

    def test_unprotected_inline_set_braces(self):
        self.assertEqual(self.codes(r"Both $\{A\}$ and $\{B,C,D\}$ are independent."),
                         {"inline-set-braces"})

    def test_protected_inline_sets_preserve_tex(self):
        original = scan_markdown(r"Both $\{A\}$ and $\{B,C,D\}$ are independent.")
        fixed = scan_markdown(r"Both $`\{A\}`$ and $`\{B,C,D\}`$ are independent.")
        self.assertFalse(fixed.issues)
        self.assertEqual([item.text for item in original.formulas],
                         [item.text for item in fixed.formulas])

    def test_repeated_optimum_stars_in_table(self):
        text = r"| `exact_gap` | Per-instance $\max(0,F^*-F)/F^*$ when positive. |"
        self.assertEqual(self.codes(text), {"inline-asterisk"})
        self.assertFalse(scan_markdown(text.replace("$\\max", "$`\\max")
                                     .replace("F^*$", "F^*`$")).issues)

    def test_literal_inline_bars_are_protected(self):
        self.assertEqual(self.codes(r"The error is $|F(S)-\widetilde F(S)|$."),
                         {"inline-pipe"})
        self.assertFalse(scan_markdown(
            r"| Error | $`\lvert F(S)-\widetilde F(S)\rvert`$ |").issues)

    def test_safe_simple_dollar_math_remains_accepted(self):
        self.assertFalse(scan_markdown(r"For $n$ actions, the cost is $O(n^2)$.").issues)

    def test_markdown_prose_code_and_currency_are_ignored(self):
        text = """**Bold**, *emphasis*, and a table | separator.
A code example is `$\\{A\\}$` and a price is $5.
```text
$$
i^* and \\{A\\}
$$
```
"""
        result = scan_markdown(text)
        self.assertFalse(result.issues)
        self.assertFalse(result.formulas)

    def test_protected_inline_still_checks_tex_risks(self):
        self.assertIn("raw-angle", self.codes(r"$`i<j`$"))
        self.assertIn("forbidden-macro", self.codes(r"$`\operatorname{tr}(A)`$"))
        self.assertFalse(scan_markdown(r"$`i\lt j`$ and $`\mathrm{tr}(A)`$").issues)

    def test_nested_and_unclosed_delimiters_remain_errors(self):
        self.assertIn("nested-delimiter", self.codes("```math\n$$x$$\n```\n"))
        self.assertIn("unclosed-fence", self.codes("```math\nx\n"))
        self.assertIn("unclosed-inline", self.codes("Value $x"))


if __name__ == "__main__":
    unittest.main()
