"""token_logprobs (chunked + checkpointed) must equal a naive full-logits computation."""
import torch

from search_r1_lora.models import collate, token_logprobs


class TinyLM(torch.nn.Module):
    def __init__(self, vocab=50, hidden=16):
        super().__init__()
        self.emb = torch.nn.Embedding(vocab, hidden)
        self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

        class Backbone(torch.nn.Module):
            def __init__(inner):
                super().__init__()

            def forward(inner, input_ids, attention_mask):
                return type("O", (), {"last_hidden_state": torch.tanh(self.emb(input_ids))})()

        self.model = Backbone()

    def get_base_model(self):
        return self


def test_chunked_matches_naive():
    torch.manual_seed(0)
    lm = TinyLM()
    b = collate([{"input_ids": [1, 2, 3, 4, 5, 6, 7], "loss_mask": [0, 0, 1, 1, 0, 1, 1]},
                 {"input_ids": [8, 9, 10], "loss_mask": [0, 1, 1]}], pad_id=0)
    lp = token_logprobs(lm, b["input_ids"], b["attention_mask"], chunk=2)
    logits = lm.lm_head(torch.tanh(lm.emb(b["input_ids"])))
    naive = torch.gather(logits[:, :-1].log_softmax(-1), -1, b["input_ids"][:, 1:, None])[..., 0]
    assert torch.allclose(lp[:, 1:], naive, atol=1e-5)
    (lp * b["loss_mask"]).sum().backward()
    assert lm.lm_head.weight.grad is not None
