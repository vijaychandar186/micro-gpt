import pathlib
import unittest


class TestDocs(unittest.TestCase):
    def test_expected_docs_exist(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        expected = [
            "00-overview.md",
            "01-dataset.md",
            "02-tokenizer.md",
            "03-autograd.md",
            "04-parameters.md",
            "05-architecture.md",
            "06-training-loop.md",
            "07-inference.md",
            "08-run-guide.md",
            "09-progression.md",
            "10-real-stuff.md",
            "11-faq.md",
        ]
        for name in expected:
            self.assertTrue((root / "docs" / name).exists(), f"missing docs/{name}")

    def test_readme_links_docs(self):
        root = pathlib.Path(__file__).resolve().parents[1]
        readme = (root / "README.md").read_text(encoding="utf-8")
        self.assertIn("## Documentation Index", readme)
        self.assertIn("docs/00-overview.md", readme)
        self.assertIn("docs/11-faq.md", readme)


if __name__ == "__main__":
    unittest.main()
