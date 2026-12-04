"""Compare the extracted app with the current research source, when both are present."""

import ast
import re
import unittest
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT.parent / "src/fakeddit_v3"


@unittest.skipUnless(SOURCE.is_dir(), "Research source is outside a standalone web repository")
class CompatibilityTests(unittest.TestCase):
    def test_input_validation_and_catalog_are_unchanged(self):
        names = {"catalog", "validate_request", "BACKBONES", "METHODS", "MAX_IMAGE"}

        def contract(path):
            nodes = ast.parse(path.read_text()).body
            selected = []
            for node in nodes:
                if isinstance(node, ast.FunctionDef) and node.name in names:
                    selected.append(ast.dump(node))
                if isinstance(node, ast.Assign) and any(
                    isinstance(target, ast.Name) and target.id in names for target in node.targets
                ):
                    selected.append(ast.dump(node))
            return selected

        self.assertEqual(
            contract(SOURCE / "demo_service.py"), contract(ROOT / "src/fakeddit_v3/demo_service.py")
        )
        self.assertEqual(
            (SOURCE / "demo_explanation.py").read_bytes(),
            (ROOT / "src/fakeddit_v3/demo_explanation.py").read_bytes(),
        )

    def test_frontend_outside_connection_popup_is_unchanged(self):
        original = (SOURCE / "web/index.html").read_text()
        original = original.replace('<script src="/connection.js" defer></script>\n', "")
        current = (ROOT / "src/fakeddit_v3/web/index.html").read_text()
        current = current.replace('<script src="/connection.js" defer></script>\n', "")

        def without_popup(text):
            return re.sub(r'<dialog id="connection".*?</dialog>', "<CONNECTION_POPUP>", text, flags=re.S)

        self.assertEqual(without_popup(original), without_popup(current))
        self.assertTrue(
            (ROOT / "src/fakeddit_v3/web/style.css")
            .read_text()
            .startswith((SOURCE / "web/style.css").read_text())
        )

    def test_runtime_archive_contains_exact_current_source_and_no_weights(self):
        with zipfile.ZipFile(ROOT / "kaggle/runtime.zip") as archive:
            for name in archive.namelist():
                self.assertIn(Path(name).suffix, {".py", ".json"})
                if name.startswith("src/fakeddit_v3/"):
                    self.assertEqual(archive.read(name), (ROOT.parent / name).read_bytes(), name)


if __name__ == "__main__":
    unittest.main()
