from agent import as_gui, configure
from skydive_agent.actions.parser import parse_action_line
import unittest, ast


class Checks(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(
            as_gui(parse_action_line("click 1000 0")), "pyautogui.click(1919,0)"
        )
        self.assertIn(
            "dragTo(1919,1079", as_gui(parse_action_line("drag 0 0 1000 1000"))
        )

    def test_text(self):
        for s in ['type "Hello World"', """type "a');exit();#"""]:
            t = ast.parse(as_gui(parse_action_line(s)))
            self.assertEqual(len(t.body), 1)
            self.assertEqual(t.body[0].value.func.attr, "write")

    def test_permissions(self):
        for s in [
            'open_app "terminal"',
            "press ctrl+alt+t",
            "press alt+f2",
            'open_url "https://example.org"',
        ]:
            with self.assertRaises(ValueError):
                as_gui(parse_action_line(s))

    def test_profile(self):
        c = configure("fixture", "/tmp/not-a-run")
        self.assertFalse(c.agent.allow_slow_bash or c.llm.gemini_hedge_enabled)
        self.assertEqual(c.agent.max_steps_per_task, 30)
        self.assertEqual(c.llm.model, "gemini-helium")


if __name__ == "__main__":
    unittest.main()
