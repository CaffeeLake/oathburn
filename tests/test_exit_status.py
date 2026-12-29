# SPDX-License-Identifier: AGPL-3.0-or-later
"""Scripts must be able to tell from the exit status that a run failed."""

import os
import subprocess
import sys
import tempfile
import unittest


def run(*arguments: str) -> subprocess.CompletedProcess[str]:
    environment = {
        key: value
        for key, value in os.environ.items()
        if not key.startswith(("OATHBURN_", "HERETIC_"))
    }
    with tempfile.TemporaryDirectory() as directory:
        return subprocess.run(
            [
                sys.executable,
                "-c",
                "from oathburn.main import main; main()",
                *arguments,
            ],
            cwd=directory,
            env=environment,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=300,
            check=False,
        )


class ExitStatusTests(unittest.TestCase):
    def test_unknown_model_action_is_a_configuration_error(self) -> None:
        # Before, the whole optimization ran and then nothing was exported.
        result = run("--model", "test/model", "--model-action", "sve")

        self.assertEqual(result.returncode, 2, result.stdout + result.stderr)
        self.assertIn("model_action", result.stdout)

    def test_help_succeeds(self) -> None:
        self.assertEqual(run("--help").returncode, 0)


if __name__ == "__main__":
    unittest.main()
