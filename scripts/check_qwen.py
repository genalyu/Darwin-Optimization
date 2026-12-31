"""CPU integration check with tiny, randomly initialized Qwen3.5 checkpoints."""
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
import torch
from transformers import Qwen3_5Config, Qwen3_5ForConditionalGeneration

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from marti.models.actor import Actor
from marti.adapter_checkpoint import verify_adapter
from peft import get_peft_model_state_dict


def check(tied, use_sdpa=False):
    torch.manual_seed(42)
    config = Qwen3_5Config(
        tie_word_embeddings=tied,
        text_config=dict(vocab_size=128, hidden_size=32, intermediate_size=64,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                         head_dim=8, linear_key_head_dim=8, linear_value_head_dim=8,
                         linear_num_key_heads=2, linear_num_value_heads=4,
                         layer_types=["linear_attention","full_attention"], tie_word_embeddings=tied),
        vision_config=dict(depth=1, hidden_size=32, num_heads=4, intermediate_size=64,
                           out_hidden_size=32))
    with TemporaryDirectory() as folder:
        base = Qwen3_5ForConditionalGeneration(config).eval()
        base.save_pretrained(folder)
        actor = Actor(folder, use_sdpa=use_sdpa, bf16=False, lora_rank=4, lora_alpha=8, target_modules="all-linear")
        if use_sdpa and actor.model.config._attn_implementation != "sdpa":
            raise RuntimeError("requested SDPA was not enabled")
        tokens = torch.arange(1,17).reshape(2,8)
        mask = torch.ones_like(tokens)
        with torch.no_grad():
            expected = base(input_ids=tokens,attention_mask=mask,use_cache=False).logits
        values, output = actor(tokens,num_actions=3,attention_mask=mask,return_output=True)
        torch.testing.assert_close(output.logits,expected[:,-4:-1],atol=1e-5,rtol=1e-4)
        ref = expected[:,-4:-1].float().log_softmax(-1).gather(-1,tokens[:,-3:,None]).squeeze(-1)
        torch.testing.assert_close(values,ref,atol=1e-5,rtol=1e-4)
        (-values.mean()).backward()
        trainable = {k:p for k,p in actor.model.named_parameters() if p.requires_grad}
        assert trainable and all("lora_" in k and "visual" not in k and p.grad is not None
                                 and torch.isfinite(p.grad).all() for k,p in trainable.items())
        assert any(p.grad.abs().sum()>0 for p in trainable.values())
        target = Path(folder)/"adapter"
        actor.model.save_pretrained(target,save_embedding_layers=False)
        verify_adapter(target,get_peft_model_state_dict(actor.model,save_embedding_layers=False))
        print("tied",tied,"sdpa",use_sdpa,"adapter tensors",len(trainable))


if __name__=="__main__":
    for tied in (True,False):
        check(tied)
        check(tied, use_sdpa=True)
