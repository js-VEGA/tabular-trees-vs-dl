"""src/ft_transformer.py 테스트."""
import unittest

import torch
from torch.nn import functional as F

from src.ft_transformer import Block, FeatureTokenizer, FTTransformer, MultiheadAttention


def small(n_features=5, dropout=0.0):
    torch.manual_seed(0)
    return FTTransformer(n_features, d_token=16, n_blocks=2, n_heads=4,
                         attention_dropout=dropout, ffn_dropout=dropout)


class TokenizerTest(unittest.TestCase):
    def test_each_feature_is_scaled_and_shifted_by_its_own_vectors(self):
        torch.manual_seed(0)
        t = FeatureTokenizer(3, 8)
        self.assertEqual(tuple(t.weight.shape), (3, 8))
        self.assertEqual(tuple(t.bias.shape), (3, 8))
        x = torch.randn(4, 3)
        out = t(x)
        self.assertEqual(tuple(out.shape), (4, 3, 8))
        for j in range(3):
            torch.testing.assert_close(out[:, j], x[:, j:j + 1] * t.weight[j] + t.bias[j])

    def test_parameters_are_not_zero_at_start(self):
        t = FeatureTokenizer(3, 8)
        self.assertGreater(t.weight.abs().sum().item(), 0)
        self.assertGreater(t.bias.abs().sum().item(), 0)


class AttentionTest(unittest.TestCase):
    def test_matches_pytorch_scaled_dot_product_attention(self):
        torch.manual_seed(0)
        a = MultiheadAttention(16, 4, 0.0).eval()
        x = torch.randn(3, 6, 16)
        q, k, v = (f(x).view(3, 6, 4, 4).transpose(1, 2) for f in (a.q, a.k, a.v))
        expected = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(3, 6, 16)
        torch.testing.assert_close(a(x), a.out(expected))

    def test_heads_must_divide_the_width(self):
        with self.assertRaises(ValueError):
            MultiheadAttention(10, 4, 0.0)

    def test_tokens_in_one_row_do_not_see_other_rows(self):
        torch.manual_seed(0)
        a = MultiheadAttention(16, 4, 0.0).eval()
        x = torch.randn(3, 6, 16)
        torch.testing.assert_close(a(x)[0], a(x[:1])[0])

    def test_biases_start_at_zero_and_weights_do_not(self):
        a = MultiheadAttention(16, 4, 0.0)
        for name in ("q", "k", "v", "out"):
            layer = getattr(a, name)
            self.assertEqual(layer.bias.abs().sum().item(), 0, name)
            self.assertGreater(layer.weight.abs().sum().item(), 0, name)


class BlockTest(unittest.TestCase):
    def test_residual_dropout_drops_the_change_but_never_the_input(self):
        torch.manual_seed(0)
        x = torch.randn(3, 6, 16)
        block = Block(16, 4, 20, 0.0, 0.0, residual_dropout=1.0, first=False)
        torch.testing.assert_close(block.train()(x), x)       # 변화량이 전부 0이 되면 입력만 남아
        self.assertFalse(torch.allclose(block.eval()(x), x))  # 평가 때는 꺼져


class FTTransformerTest(unittest.TestCase):
    def test_output_has_one_number_per_row_even_for_a_batch_of_one(self):
        self.assertEqual(tuple(small()(torch.randn(8, 5)).shape), (8,))
        self.assertEqual(tuple(small()(torch.randn(1, 5)).shape), (1,))

    def test_gradient_reaches_every_parameter(self):
        model = small()
        model(torch.randn(32, 5)).sum().backward()
        for name, p in model.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertGreater(p.grad.abs().sum().item(), 0, name)

    def test_cls_token_starts_uniform_within_one_over_sqrt_width(self):
        torch.manual_seed(0)
        cls = FTTransformer(5, d_token=512).cls
        bound = 512 ** -0.5
        self.assertLessEqual(cls.abs().max().item(), bound)
        self.assertAlmostEqual(cls.std().item(), bound / 3 ** 0.5, delta=0.1 * bound)  # 균등분포의 표준편차

    def test_residual_dropout_reaches_every_block(self):
        model = FTTransformer(5, d_token=16, n_blocks=3, n_heads=4, attention_dropout=0.0,
                              ffn_dropout=0.0, residual_dropout=1.0).train()
        x = torch.randn(8, 5)
        # 모든 블록의 변화량이 사라지면 CLS 토큰만 남아 행마다 출력이 같다
        torch.testing.assert_close(model(x), model(x)[:1].expand(8))

    def test_dropout_is_active_only_in_training_mode(self):
        model, x = small(dropout=0.5), torch.randn(16, 5)
        model.train()
        self.assertFalse(torch.equal(model(x), model(x)))
        model.eval()
        torch.testing.assert_close(model(x), model(x))

    def test_learns_an_interaction_of_two_features(self):
        model = small()
        x = torch.randn(512, 5)
        y = (x[:, 0] * x[:, 1] > 0).float()
        opt = torch.optim.AdamW(model.parameters(), lr=3e-3)
        for _ in range(30):
            for idx in torch.randperm(len(x)).split(64):
                opt.zero_grad()
                F.binary_cross_entropy_with_logits(model(x[idx]), y[idx]).backward()
                opt.step()
        model.eval()
        with torch.no_grad():
            accuracy = ((model(x) > 0).float() == y).float().mean().item()
        self.assertGreater(accuracy, 0.9)


if __name__ == "__main__":
    unittest.main()
