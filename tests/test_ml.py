import unittest
import torch
from backend.ml.models import TransformerModel, LSTMModel

class TestMLModels(unittest.TestCase):
    def setUp(self):
        self.batch_size = 4
        self.seq_len = 60
        self.features = 12
        self.x = torch.randn(self.batch_size, self.seq_len, self.features)
        
    def test_transformer_shape(self):
        model = TransformerModel(feature_count=self.features, d_model=32, num_heads=2, num_layers=2)
        output = model(self.x)
        self.assertEqual(output.shape, (self.batch_size, 1))
        
    def test_lstm_shape(self):
        model = LSTMModel(feature_count=self.features, hidden_size=32, num_layers=1)
        output = model(self.x)
        self.assertEqual(output.shape, (self.batch_size, 1))

if __name__ == '__main__':
    unittest.main()
