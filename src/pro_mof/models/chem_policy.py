"""High-Level Chemical Policy (pi_theta^{chem}, "The Chemist") with discrete GRPO.

Wraps MOFFlow-2's pretrained autoregressive Transformer (MOFSequenceModule) to support:
  1. Batched autoregressive sampling with exact per-token rollout log-probabilities.
  2. Differentiable re-evaluation of token log-probabilities under pi_theta^{chem}.
  3. Exact zero-variance per-token categorical KL divergence D_KL(pi_theta || pi_{theta,ref}).
  4. Clipped GRPO policy gradient update (Algorithm 1, line 16).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class ChemRolloutBatch:
    """Rollout data for a batch of generated chemical building-block sequences."""

    token_ids: torch.Tensor       # [B, L] including <BOS> at index 0
    action_mask: torch.Tensor     # [B, L-1] True for valid generated tokens up to & incl <EOS>
    old_log_probs: torch.Tensor   # [B, L-1] log pi_old(y_t | y_{<t}, c)
    sequences: List[str]          # Decoded SMILES strings
    cond_values: Optional[torch.Tensor]  # [B, 1] or None


class HighLevelChemPolicy:
    """Discrete autoregressive policy + GRPO updater wrapping MOFSequenceModule."""

    def __init__(self, seq_module: nn.Module, ref_seq_module: Optional[nn.Module], tokenizer):
        self.module = seq_module
        self.ref_module = ref_seq_module
        self.tokenizer = tokenizer

        self.bos_id = tokenizer.vocab["<BOS>"]
        self.eos_id = tokenizer.vocab["<EOS>"]
        self.pad_id = tokenizer.vocab["<PAD>"]
        self.is_conditional = bool(seq_module.is_conditional)

    def _embed_context(self, module: nn.Module, cond_values: Optional[torch.Tensor]) -> Optional[torch.Tensor]:
        if not self.is_conditional or cond_values is None:
            return None
        return module._embed_property(cond_values)

    @torch.no_grad()
    def sample(
        self,
        batch_size: int,
        device: torch.device,
        max_len: int = 256,
        temperature: float = 1.0,
        top_p: float = 1.0,
        cond_values: Optional[torch.Tensor] = None,
    ) -> ChemRolloutBatch:
        """Autoregressively sample `batch_size` MOF sequences and record exact log-probs."""
        self.module.eval()
        if self.is_conditional and cond_values is None:
            cond_values = torch.full((batch_size, 1), 4.0, dtype=torch.float32, device=device)
        elif cond_values is not None:
            cond_values = cond_values.to(device=device, dtype=torch.float32)

        context = self._embed_context(self.module, cond_values)

        ids = torch.full((batch_size, 1), self.bos_id, dtype=torch.long, device=device)
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        step_log_probs: List[torch.Tensor] = []
        step_masks: List[torch.Tensor] = []

        for _ in range(max_len - 1):
            logits = self.module(ids, context=context)[:, -1, :]  # [B, V]
            scaled_logits = logits.float() / max(float(temperature), 1e-4)

            if top_p < 1.0:
                sorted_logits, sorted_idx = torch.sort(scaled_logits, descending=True, dim=-1)
                cum_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                remove_mask = cum_probs > top_p
                remove_mask[:, 1:] = remove_mask[:, :-1].clone()
                remove_mask[:, 0] = False
                filter_logits = sorted_logits.masked_fill(remove_mask, float("-inf"))
                probs_sorted = F.softmax(filter_logits, dim=-1)
                sampled_pos = torch.multinomial(probs_sorted, num_samples=1)
                next_tok = sorted_idx.gather(-1, sampled_pos).squeeze(-1)
            else:
                probs = F.softmax(scaled_logits, dim=-1)
                next_tok = torch.multinomial(probs, num_samples=1).squeeze(-1)

            # Log-prob under exact un-truncated policy softmax (at sampling temperature)
            log_probs_all = F.log_softmax(scaled_logits, dim=-1)
            tok_lp = log_probs_all.gather(-1, next_tok.unsqueeze(-1)).squeeze(-1)

            active = ~finished
            next_tok = torch.where(active, next_tok, torch.full_like(next_tok, self.pad_id))
            tok_lp = torch.where(active, tok_lp, torch.zeros_like(tok_lp))

            ids = torch.cat([ids, next_tok.unsqueeze(-1)], dim=1)
            step_log_probs.append(tok_lp)
            step_masks.append(active)

            finished = finished | (next_tok == self.eos_id)
            if finished.all():
                break

        old_log_probs = torch.stack(step_log_probs, dim=1)  # [B, L-1]
        action_mask = torch.stack(step_masks, dim=1)        # [B, L-1]

        sequences: List[str] = []
        for b in range(batch_size):
            tok_list = ids[b].tolist()
            if self.eos_id in tok_list:
                tok_list = tok_list[: tok_list.index(self.eos_id) + 1]
            decoded = "".join(self.tokenizer.decode(tok_list))
            sequences.append(decoded)

        return ChemRolloutBatch(
            token_ids=ids.detach(),
            action_mask=action_mask.detach(),
            old_log_probs=old_log_probs.detach(),
            sequences=sequences,
            cond_values=None if cond_values is None else cond_values.detach(),
        )

    def compute_grpo_loss(
        self,
        rollout: ChemRolloutBatch,
        advantages: torch.Tensor,
        clip_eps: float = 0.2,
        kl_beta: float = 0.02,
        temperature: float = 1.0,
        adv_clip_max: float = 5.0,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute clipped GRPO loss + exact categorical KL for pi_theta^{chem}."""
        # Keep dropout disabled during RL updates so rollout, current, and ref log-probs match identically
        self.module.eval()
        device = rollout.token_ids.device

        input_ids = rollout.token_ids[:, :-1]   # [B, T]
        target_ids = rollout.token_ids[:, 1:]   # [B, T]
        mask = rollout.action_mask.float()      # [B, T]
        old_lp = rollout.old_log_probs.float()  # [B, T]

        context = self._embed_context(self.module, rollout.cond_values)
        logits = self.module(input_ids, context=context).float() / max(float(temperature), 1e-4)
        log_probs_all = F.log_softmax(logits, dim=-1)
        cur_lp = log_probs_all.gather(-1, target_ids.unsqueeze(-1)).squeeze(-1)  # [B, T]

        adv = torch.clamp(advantages.to(device=device, dtype=torch.float32), -adv_clip_max, adv_clip_max)
        adv_tok = adv.unsqueeze(-1).expand_as(cur_lp)

        log_ratio = torch.clamp(cur_lp - old_lp, -20.0, 20.0)
        ratio = torch.exp(log_ratio)
        unclipped = -adv_tok * ratio
        clipped = -adv_tok * torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps)
        pg_loss_tok = torch.maximum(unclipped, clipped)

        denom = mask.sum().clamp(min=1.0)
        policy_loss = (pg_loss_tok * mask).sum() / denom

        if self.ref_module is not None and kl_beta > 0.0:
            with torch.no_grad():
                ref_context = self._embed_context(self.ref_module, rollout.cond_values)
                ref_logits = self.ref_module(input_ids, context=ref_context).float() / max(float(temperature), 1e-4)
                ref_log_probs_all = F.log_softmax(ref_logits, dim=-1)
            probs_cur = torch.exp(log_probs_all)
            kl_tok = (probs_cur * (log_probs_all - ref_log_probs_all)).sum(dim=-1)  # [B, T]
            kl_loss = (kl_tok * mask).sum() / denom
        else:
            kl_loss = torch.zeros((), device=device)

        total_loss = policy_loss + kl_beta * kl_loss
        with torch.no_grad():
            clip_frac = (((ratio - 1.0).abs() > clip_eps).float() * mask).sum() / denom
            approx_kl = (0.5 * ((cur_lp - old_lp) ** 2) * mask).sum() / denom

        stats = {
            "chem_loss": float(total_loss.item()),
            "chem_pg_loss": float(policy_loss.item()),
            "chem_kl_loss": float(kl_loss.item()),
            "chem_clip_frac": float(clip_frac.item()),
            "chem_approx_kl": float(approx_kl.item()),
        }
        return total_loss, stats
