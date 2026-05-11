"""Tests for skill discovery."""

import os

from arlo_runtime.tools.skills import discover_skills


def test_discovers_skills(workspace_dir):
    # Create a skill
    skill_dir = os.path.join(workspace_dir, "skills", "test-skill")
    os.makedirs(skill_dir)
    with open(os.path.join(skill_dir, "SKILL.md"), "w") as f:
        f.write("# Test Skill\nA test skill description.\n\n## Procedure\n1. Do thing\n")

    skills_root = os.path.join(workspace_dir, "skills")
    skills = discover_skills([skills_root])

    assert len(skills) == 1
    assert skills[0].name == "Test Skill"
    assert skills[0].description == "A test skill description."


def test_empty_skills_dir(workspace_dir):
    skills_root = os.path.join(workspace_dir, "skills")
    skills = discover_skills([skills_root])
    assert len(skills) == 0


def test_nonexistent_dir():
    skills = discover_skills(["/nonexistent/path"])
    assert len(skills) == 0


def test_multiple_skills(workspace_dir):
    skills_root = os.path.join(workspace_dir, "skills")

    for name in ("alpha", "beta", "gamma"):
        skill_dir = os.path.join(skills_root, name)
        os.makedirs(skill_dir)
        with open(os.path.join(skill_dir, "SKILL.md"), "w") as f:
            f.write(f"# {name.title()}\n{name} skill.\n")

    skills = discover_skills([skills_root])
    assert len(skills) == 3
    # Should be sorted
    names = [s.name for s in skills]
    assert names == sorted(names)
