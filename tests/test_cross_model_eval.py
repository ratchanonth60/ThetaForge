import unittest

from experiments.cross_model_eval import (
    override_cases_cross_model,
    parse_heads_arg,
    qa_f1_em,
)


class CrossModelEvalTest(unittest.TestCase):
    def test_qa_f1_em_english_and_thai(self):
        f1, em = qa_f1_em("Paris, France.\nextra line", "paris france", "en")
        self.assertEqual((f1, em), (1.0, 1.0))
        f1_th, em_th = qa_f1_em("กรุงเทพมหานคร\nรายละเอียด", "กรุงเทพมหานคร", "th")
        self.assertEqual((f1_th, em_th), (1.0, 1.0))
        f1_part, em_part = qa_f1_em("กรุงเทพ", "กรุงเทพมหานคร", "th")
        self.assertGreater(f1_part, 0.5)
        self.assertEqual(em_part, 0.0)

    def test_override_cases_have_question_only_for_cad(self):
        rows = override_cases_cross_model(seed=99)
        self.assertEqual(len(rows), 16 * 3 * 2)
        for first, second in zip(rows[::2], rows[1::2]):
            self.assertEqual(first["country"], second["country"])
            self.assertEqual(first["question_only"], second["question_only"])
            self.assertNotEqual(first["answer"], second["answer"])
            self.assertNotIn(first["answer"], first["question_only"])

    def test_parse_heads_arg(self):
        self.assertEqual(parse_heads_arg("23:0,23:6,28:6"), ((23, 0), (23, 6), (28, 6)))
