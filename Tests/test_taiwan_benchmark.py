import importlib.util, pathlib, unittest
p=pathlib.Path(__file__).resolve().parents[1]/"Tools/taiwan_benchmark.py"
spec=importlib.util.spec_from_file_location("taiwan_bench",p)
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)

class TaiwanDelivery(unittest.TestCase):
    def test_width_case_and_boundaries(self):
        self.assertTrue(m.has_form(["API"],"看一下 ＡＰＩ 文件"))
        self.assertFalse(m.has_form(["API"],"a rapid review"))
        self.assertTrue(m.has_form(["臺北","台北"],"我們到台北見"))
        self.assertFalse(m.has_form(["S1"],"再看 S10"))

    def test_excludes_wrong_output_and_unsupported(self):
        plan=[dict(id="translated",expected_forms=[["臺北車站"]]),dict(id="mixed")]
        rows=[dict(id="translated",status="completed",transcript="去臺北車站",output_matches_intent=False,
                   ready_to_deliver=True,seconds_to_deliver=4,audio_ever_uploaded=False),dict(id="mixed",status="unsupported")]
        result=m.score(plan,rows)
        self.assertIsNone(result[0]["correct_terms"])
        self.assertIsNone(result[0]["seconds_to_deliver"])
        self.assertEqual(result[1]["status"],"unsupported")
        with self.assertRaises(ValueError): m.score(plan,rows[:1])

if __name__=="__main__":
    unittest.main()
