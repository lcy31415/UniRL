"""Check the minimal project's imports and local G1 model without simulation."""
import ast
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = ROOT / "source/unirl"


class StructureTests(unittest.TestCase):
    def test_python_imports(self):
        for path in [*PACKAGE.glob("*.py"), *(ROOT / "scripts").glob("*.py")]:
            tree = ast.parse(path.read_text(), filename=str(path))
            compile(tree, str(path), "exec")
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    if node.level or (node.module or "").startswith("unirl."):
                        name = node.module.removeprefix("unirl.")
                        self.assertTrue((PACKAGE / f"{name}.py").is_file(), f"{path}: {name}")
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    self.assertNotEqual(ast.unparse(node.func), "gym.register")

    def test_local_robot_meshes(self):
        urdf = PACKAGE / "assets/g1/urdf/g1_29dof_rev_1_0.urdf"
        tree = ET.parse(urdf)
        joints = tree.findall("joint")
        self.assertEqual(sum(joint.get("type") == "revolute" for joint in joints), 29)
        meshes = tree.findall(".//mesh")
        self.assertTrue(meshes)
        for mesh in meshes:
            self.assertTrue((urdf.parent / mesh.get("filename")).is_file(), mesh.get("filename"))

    def test_simulator_starts_before_environment_import(self):
        for path in (ROOT / "scripts").glob("*.py"):
            tree = ast.parse(path.read_text())
            launch_line = next(node.lineno for node in tree.body if isinstance(node, ast.Assign) and any(isinstance(target, ast.Name) and target.id == "app" for target in node.targets))
            environment_import = next(node.lineno for node in tree.body if isinstance(node, ast.ImportFrom) and node.module == "unirl.environment")
            self.assertLess(launch_line, environment_import)


if __name__ == "__main__":
    unittest.main()
