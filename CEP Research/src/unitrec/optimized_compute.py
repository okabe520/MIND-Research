"""Equivalent single-device UniTRec compute for the pinned author model."""
import inspect
from textwrap import dedent
from types import MethodType

import torch
from torch.nn import functional as F
from transformers.models.UniTRec.configuration_unitrec import UniTRecConfig
from transformers.models.UniTRec.modeling_unitrec import UniTRecAttention, UniTRecModel
from safetensors.torch import load_file


def build_model(backbone, initialize=True, device="cuda"):
    config = UniTRecConfig.from_pretrained(backbone)
    config.gradient_checkpoint = True
    config.encoder_seq_len = 1024
    config.decoder_seq_len = 64
    config.dropout = config.activation_dropout = config.attention_dropout = 0
    config.init_temperature = 1
    config.max_temperature = 100
    config.encoder_local_attention_layers = 3
    model = UniTRecModel(config=config, dis_scoring=True, ppl_scoring=True)
    if initialize:
        weights = load_file(backbone / "model.safetensors")
        with torch.no_grad():
            for key, parameter in model.named_parameters():
                if not key.startswith(("shared.", "encoder.", "decoder.", "lm_head.")) or "local_embed_positions" in key:
                    continue
                aliases = [key, "model." + key]
                if key == "lm_head.weight":
                    aliases.extend(["model.shared.weight", "shared.weight"])
                mapping = next((name for name in aliases if name in weights), None)
                if mapping is None or weights[mapping].shape != parameter.shape:
                    raise ValueError(f"BART weight mismatch for {key}")
                parameter.copy_(weights[mapping])
    model.gradient_checkpointing_enable()
    return model.to(device)


def selected_token_ppl(hidden, targets, head):
    flat = targets.reshape(-1, targets.shape[-1])
    valid = flat.ne(-100)
    rows, positions = valid.nonzero(as_tuple=True)
    probabilities = F.log_softmax(head(hidden[rows, positions]), dim=-1, dtype=torch.float32)
    tokens = probabilities.gather(1, flat[rows, positions, None]).flatten()
    totals = torch.zeros(len(flat), device=hidden.device, dtype=tokens.dtype).scatter_add(0, rows, tokens)
    return (totals / valid.sum(1)).reshape(targets.shape[:-1])


def optimized_author_forward():
    source = dedent(inspect.getsource(UniTRecModel.forward))
    for anchor, substitute in [
        ("            logits = self.lm_head(decoder_outputs).view",
         "            ppl_scores = selected_token_ppl(decoder_outputs, targets, self.lm_head) * torch.clamp(self.temperature, min=1/self.max_temperature, max=self.max_temperature)\n"),
        ("            logits = self.lm_head(decoder_outputs)",
         "            ppl_scores = selected_token_ppl(decoder_outputs, targets, self.lm_head)\n"),
    ]:
        start = source.index(anchor)
        end = source.index("        else:", start)
        source = source[:start] + substitute + source[end:]
    namespace = {}
    exec(compile(source, "<equivalent UniTRec forward>", "exec"), globals(), namespace)
    return namespace["forward"]


def factored_attention(module, hidden_states, key_value_states=None, attention_mask=None):
    batch, target_length, _ = hidden_states.shape
    query = module._shape(module.q_proj(hidden_states), target_length, batch)
    if key_value_states is None:
        key = module._shape(module.k_proj(hidden_states), target_length, batch)
        value = module._shape(module.v_proj(hidden_states), target_length, batch)
    else:
        group = module.group_size
        groups = batch // group
        _, source_length, dim = key_value_states.shape
        source = key_value_states.reshape(groups, group, source_length, dim)[:, 0].contiguous()
        key = module._shape(module.k_proj(source), source_length, groups).repeat_interleave(group, 0)
        value = module._shape(module.v_proj(source), source_length, groups).repeat_interleave(group, 0)
    mask = attention_mask == 0 if attention_mask is not None else None
    out = F.scaled_dot_product_attention(query, key, value, attn_mask=mask,
                                         dropout_p=module.dropout if module.training else 0.0)
    return module.out_proj(out.transpose(1, 2).reshape(batch, target_length, module.embed_dim))


class UniTRecCompute:
    def __init__(self, model):
        self.model = model
        self.original = model.forward
        self.optimized = MethodType(optimized_author_forward(), model)
        self.attentions = [(layer, layer.forward) for layer in model.modules() if isinstance(layer, UniTRecAttention)]
        self.enabled = None
        self.set_optimized(True)

    def set_optimized(self, enabled):
        if self.enabled == enabled:
            return
        self.enabled = enabled
        self.model.forward = self.optimized if enabled else self.original
        for layer, original in self.attentions:
            layer.forward = MethodType(factored_attention, layer) if enabled else original

    def forward(self, batch, trim=True):
        group = batch[4].shape[1] if self.model.training else batch[4].shape[0]
        for layer, _ in self.attentions:
            layer.group_size = group
        if trim:
            history_length = int(batch[2].sum(-1).max())
            title_length = int(batch[5].max()) + 1
        else:
            history_length, title_length = 1024, 64
        self.model.encoder_seq_len = history_length
        self.model.decoder_seq_len = title_length
        return self.model(*[value[..., :history_length].to(self.model.shared.weight.device) for value in batch[:4]],
                          batch[4][..., :title_length].to(self.model.shared.weight.device), batch[5].to(self.model.shared.weight.device),
                          batch[6][..., :title_length].to(self.model.shared.weight.device))
