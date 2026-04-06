import math
import unittest

from src.microgpt.core import Value, build_vocab, rmsnorm, softmax, tokenize_document


class TestCore(unittest.TestCase):
    def test_autograd_branching(self):
        a = Value(2.0)
        b = Value(3.0)
        c = a * b
        loss = c + a
        loss.backward()
        self.assertAlmostEqual(a.grad, 4.0, places=7)
        self.assertAlmostEqual(b.grad, 2.0, places=7)

    def test_softmax_distribution(self):
        probs = softmax([Value(1.0), Value(2.0), Value(3.0)])
        total = sum(p.data for p in probs)
        self.assertAlmostEqual(total, 1.0, places=7)
        self.assertTrue(all(0.0 <= p.data <= 1.0 for p in probs))

    def test_rmsnorm_rms_close_to_one(self):
        x = [Value(1.0), Value(-2.0), Value(3.0), Value(-4.0)]
        y = rmsnorm(x)
        rms = math.sqrt(sum(v.data * v.data for v in y) / len(y))
        self.assertAlmostEqual(rms, 1.0, places=4)

    def test_vocab_and_tokenization(self):
        docs = ["emma", "olivia"]
        uchars, bos, vocab_size = build_vocab(docs)
        self.assertIn("e", uchars)
        self.assertEqual(vocab_size, len(uchars) + 1)

        tokens = tokenize_document("emma", uchars, bos)
        self.assertEqual(tokens[0], bos)
        self.assertEqual(tokens[-1], bos)


if __name__ == "__main__":
    unittest.main()
