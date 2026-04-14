import pytest
import torch.nn as nn
from src.parser import ModelParser

class SimpleModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(10, 10)
        self.encoder = nn.Linear(10, 10)
        self.norm = nn.LayerNorm(10)
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        return self.norm(self.encoder(self.embedding(x)))

def test_parser_hierarchical_output():
    model = SimpleModel()
    parser = ModelParser()
    structure = parser.parse(model)
    
    # Assert top-level structure
    assert isinstance(structure, dict)
    assert "total_parameters" in structure
    assert "architecture" in structure
    
    # Assert layer detection
    arch = structure["architecture"]
    assert any(item["type"] == "Embedding" for item in arch)
    assert any(item["type"] == "Linear" for item in arch)
    assert any(item["type"] == "LayerNorm" for item in arch)

# def test_parser_with_gpt2():
#     # This might fail if transformers is not working, but for TDD we start here
#     from transformers import AutoModelForCausalLM
#     try:
#         model = AutoModelForCausalLM.from_pretrained("gpt2")
#         parser = ModelParser()
#         structure = parser.parse(model)
#         assert structure["total_parameters"] > 100_000_000
#         assert "GPT2LMHeadModel" in structure["summary"]
#     except Exception as e:
#         pytest.fail(f"Could not load/parse GPT-2: {e}")
