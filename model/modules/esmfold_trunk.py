import esm
import torch
import torch.nn as nn

from .lora import LoRAConfig, replace_linear_with_lora


class SimpleTrunkExtractor(nn.Module):
    """Extract sequence and pair features from ESMFold's trunk."""

    def __init__(self, lora_config: LoRAConfig = None):
        super().__init__()
        self.esmfold = esm.pretrained.esmfold_v1()
        self.esmfold.esm.half()
        self.esmfold.requires_grad_(False)

        if lora_config and lora_config.enabled:
            replace_linear_with_lora(
                self.esmfold.trunk.blocks,
                target_modules=lora_config.target_modules,
                rank=lora_config.rank,
                alpha=lora_config.alpha,
                dropout=lora_config.dropout,
            )

    @torch.no_grad()
    def forward(self, aa_tokens, mask):
        batch_size, length = aa_tokens.shape
        residx = torch.arange(length, device=aa_tokens.device).expand(batch_size, length)
        esmaa = self.esmfold._af2_idx_to_esm_idx(aa_tokens, mask)
        esm_s = self.esmfold._compute_language_model_representations(esmaa)
        weights = self.esmfold.esm_s_combine
        esm_s = (weights.softmax(0).unsqueeze(0) @ esm_s.to(weights.dtype)).squeeze(2)

        mask = mask.float()
        s = self.esmfold.esm_s_mlp(esm_s) + self.esmfold.embedding(aa_tokens)
        z = s.new_zeros(batch_size, length, length, self.esmfold.cfg.trunk.pairwise_state_dim)
        z = z + self.esmfold.trunk.pairwise_positional_embedding(residx, mask=mask)
        for block in self.esmfold.trunk.blocks:
            s, z = block(s, z, mask=mask, residue_index=residx, chunk_size=None)
        return s, z
