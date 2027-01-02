"""Speculative decoding orchestration (MTP first, extensible to other methods)."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.distributed as dist

from kavor.kernels.sampler import Sampler, launch_minp_sample

from .base import MTPModelAdapter, MTPState
from .sampler import (
    fast_residual_sample,
    fast_verify_accept,
    filtered_probabilities,
    minp_sumexp,
    sample_residual_rows,
    sharded_argmax,
)


@dataclass
class VerifyResult:
    new_tokens: list[list[int]]
    row_indices: torch.Tensor | None
    accept_lengths: list[int]
    device_tokens: torch.Tensor | None = None


def _greedy_accepted_tokens(drafts: list[int], predictions: list[int]) -> list[int]:
    accepted = 0
    while accepted < len(drafts) and drafts[accepted] == predictions[accepted]:
        accepted += 1
    return predictions[:accepted + 1]


class SpeculativeEngine:
    """Model-agnostic speculative decode driver.

    The target model supplies the MTP module through standard hooks (see
    :class:`MTPModelAdapter`); the runner supplies context/metadata helpers.
    """

    def __init__(self, runner, config, model):
        self.runner = runner
        self.config = config
        self.model = model
        self.enabled = getattr(config, "speculative_method", "none") == "mtp"
        self.max_spec_tokens = int(getattr(config, "speculative_num_tokens", 0) or 0)
        adapter_cls = getattr(model, "speculative_adapter_cls", MTPModelAdapter)
        self.adapter = adapter_cls(model)
        scale = getattr(config, "speculative_draft_logit_scale", None)
        if scale is None:
            scale = getattr(model, "speculative_draft_logit_scale", 1.0)
        self.draft_logit_scale = float(scale)
        self.states: dict[int, MTPState] = {}
        self._gen = torch.Generator(device="cuda")
        self._gen.manual_seed(0x5EEDC0DE)
        self._rng_device = "cuda"
        self.capture_store = None
        # Reuse prepared sampling-parameter tensors across steps/draft loops;
        # requests share the same sampling config in the common case.
        self._sample_tensor_cache: dict[tuple, dict[str, torch.Tensor]] = {}
        self._row_param_cache: dict[tuple, tuple] = {}

    def setup_capture(self, max_bs: int) -> None:
        """Allocate persistent verify-projection buffers before cache planning."""
        if not self.enabled:
            return
        setup = getattr(self.model, "setup_spec_capture", None)
        if setup is not None:
            self.capture_store = setup(max_bs, self.max_spec_tokens)
            return
        mods = list(getattr(self.model, "_gdp_attn_modules", None) or [])
        if not mods:
            return
        from .capture import GDPCaptureStore
        first = mods[0]
        max_rows = max(1, int(max_bs) * (self.max_spec_tokens + 1))
        device = next(first.parameters()).device
        self.capture_store = GDPCaptureStore(
            len(mods), max_rows, first.conv_dim,
            first.local_heads, first.num_householder, device)

    # ------------------------------------------------------------------
    # State / eligibility
    # ------------------------------------------------------------------

    def release(self, seq_ids: list[int]) -> None:
        for seq_id in seq_ids:
            self.states.pop(seq_id, None)

    def set_state(self, seq_id: int, hidden: torch.Tensor,
                  input_ids: torch.Tensor, start_pos: int) -> None:
        self.states[seq_id] = MTPState(
            hidden=hidden.contiguous(),
            input_ids=input_ids.contiguous(),
            start_pos=int(start_pos),
        )

    def eligible(self, seq) -> bool:
        """Whether speculative drafting preserves exact request sampling."""
        runner = self.runner
        if runner._penalty_active(seq):
            return False
        if runner._needs_full_vocab_sampling(seq):
            return False
        if seq.top_k > Sampler.CANDIDATE_TOPK:
            return False
        return True

    # ------------------------------------------------------------------
    # Prefill-side draft KV population
    # ------------------------------------------------------------------

    def update_prefill_windows(self, seqs, hidden_rows_list, input_ids_list,
                               start_positions, layer_idx: int = 0):
        """Fill draft KV for prompt chunk rows whose next token is known."""
        if not seqs:
            return None
        return self.runner._spec_mtp_prefill_windows(
            seqs, hidden_rows_list, input_ids_list, start_positions, layer_idx)

    # ------------------------------------------------------------------
    # Draft proposal for a decode step
    # ------------------------------------------------------------------

    @staticmethod
    def _seq_param_key(seq):
        return (float(seq.temperature), float(seq.top_p),
                int(seq.top_k), float(seq.min_p))

    def _prepare_sample_cached(self, seqs) -> dict[str, torch.Tensor]:
        key = tuple(self._seq_param_key(seq) for seq in seqs)
        cached = self._sample_tensor_cache.get(key)
        if cached is None:
            cached = self.runner.prepare_sample(seqs)
            if len(self._sample_tensor_cache) >= 16:
                self._sample_tensor_cache.clear()
            self._sample_tensor_cache[key] = cached
        return cached

    @staticmethod
    def _min_p_only(seqs) -> bool:
        return all(
            int(seq.top_k) <= 0 and float(seq.top_p) >= 1.0 for seq in seqs)

    def _sample_draft_rows(self, logits: torch.Tensor, seqs,
                           tensors: dict | None = None) -> torch.Tensor:
        if all(seq.temperature <= 0 for seq in seqs):
            return self.runner.sampler.greedy(logits)
        if tensors is None:
            tensors = self._prepare_sample_cached(seqs)
        return self.runner.sampler(
            logits,
            tensors["temperatures"],
            tensors["top_ps"],
            tensors["top_ks"],
            tensors["min_ps"],
            full_vocab=False,
            min_p_only=self._min_p_only(seqs),
        )

    def _draft_tokens(self, hidden, seqs, tensors, use_shortlist):
        if use_shortlist:
            return self.runner._spec_mtp_shortlist(hidden), None
        logits_fn = getattr(self.runner, "_spec_mtp_logits", None) or self.adapter.mtp_logits
        logits = logits_fn(hidden)
        if self.draft_logit_scale != 1.0:
            logits = logits / self.draft_logit_scale
        return self._sample_draft_rows(logits, seqs, tensors), logits

    @torch.inference_mode()
    def propose(
        self, seqs: list, *, keep_drafts_on_device: bool = False,
    ) -> tuple[list[list[int]] | torch.Tensor, dict]:
        """Refresh MTP context for all seqs and draft up to K tokens per seq.

        Returns ``(draft_tokens, draft_logits)`` where ``draft_logits`` maps
        seq_id -> ``[K_i, V_local]`` local-shard logits for stochastic
        verification. A single greedy sequence can keep its draft IDs on
        device until the target completes verification.
        """
        drafts: list[list[int]] = [[] for _ in seqs]
        # Per-step logits row views; upstream copies them into a stacked
        # buffer only when verification needs the combined tensor.
        draft_logits: dict[int, list[torch.Tensor]] = {}
        if not seqs:
            return drafts, draft_logits

        # Replay the newly accepted target prefix into the draft KV cache.
        refresh = [
            (i, seq) for i, seq in enumerate(seqs)
            if seq.seq_id in self.states
        ]
        refresh_out = {}
        if refresh:
            r_seqs = [seq for _, seq in refresh]
            r_hidden = [self.states[seq.seq_id].hidden for _, seq in refresh]
            r_inputs = [self.states[seq.seq_id].input_ids for _, seq in refresh]
            r_starts = [self.states[seq.seq_id].start_pos for _, seq in refresh]
            # Only replay the accepted prefix rows; padded rows would still
            # be routed through the draft MoE and read extra expert weights.
            W_refresh = max(1, max(int(h.shape[0]) for h in r_hidden))
            out_rows = self.runner._spec_mtp_refresh(
                r_seqs, r_hidden, r_inputs, r_starts, W_refresh, 0)
            for (i, seq), out in zip(refresh, out_rows):
                refresh_out[seq.seq_id] = out

        active = []
        for i, seq in enumerate(seqs):
            k = min(int(getattr(seq, "spec_num_tokens", 0) or 0),
                    self.max_spec_tokens)
            if k > 0 and seq.seq_id in refresh_out:
                active.append((i, seq, k))
            elif k > 0:
                # No target hidden context yet: skip speculation safely.
                seq.spec_num_tokens = 0
        if not active:
            return drafts, draft_logits

        active_seqs = [seq for _, seq, _ in active]
        # 模型自带状态化草稿头(如 Qwen4 的 QSA indexer ring)在递归草稿中会被
        # 推测位置改写;快照接受前缀状态,propose 结束前恢复。
        snap_fn = getattr(self.model, "mtp_snapshot_state", None)
        restore_fn = getattr(self.model, "mtp_restore_state", None)
        state_backup = None
        if snap_fn is not None:
            cache = getattr(self.runner, "cache", None)
            slots = None if cache is None else cache.prepare_linear_slot_ids(active_seqs)
            state_backup = snap_fn(slots)
        # Sampling parameters are constant across all recursive draft steps of
        # this proposal (and usually across steps); reuse cached GPU tensors.
        active_tensors = (self._prepare_sample_cached(active_seqs)
                          if any(seq.temperature > 0 for seq in active_seqs) else None)
        use_shortlist = (len(seqs) == 1 and seqs[0].temperature <= 0
                         and getattr(self.model, "mtp_draft_token_ids", None) is not None
                         and (not self.config.speculative_draft_context_blocks
                              or self.model.mtp_draft_context_seq_id == seqs[0].seq_id))
        # Per-seq draft token storage (GPU scalars) and slot position cursor.
        token_rows: dict[int, list[torch.Tensor]] = {
            seq.seq_id: [] for _, seq, _ in active}
        feedback: dict[int, torch.Tensor] = {}
        slot_pos: dict[int, int] = {}
        for _, seq, k in active:
            st = self.states[seq.seq_id]
            slot_pos[seq.seq_id] = st.start_pos + int(st.hidden.shape[0]) - 1
            feedback[seq.seq_id] = refresh_out[seq.seq_id]

        # Step 0: logits from the context-refresh last row.
        step_rows = [feedback[seq.seq_id] for _, seq, _ in active]
        hidden_cat = torch.stack(step_rows, dim=0).contiguous()
        tokens, logits = self._draft_tokens(
            hidden_cat, active_seqs, active_tensors, use_shortlist)
        for row, (_, seq, k) in enumerate(active):
            sid = seq.seq_id
            token_rows[sid].append(tokens[row:row + 1].clone())
            if seq.temperature > 0:
                rows_logits = draft_logits.get(sid)
                if rows_logits is None:
                    rows_logits = []
                    draft_logits[sid] = rows_logits
                rows_logits.append(logits[row].clone())

        max_k = max(k for _, _, k in active)
        # Recursive draft steps j=1..K-1.
        try:
            for j in range(1, max_k):
                step_active = [
                    (seq, k) for _, seq, k in active if k > j
                ]
                if not step_active:
                    break
                s_seqs = [seq for seq, _ in step_active]
                # Feedback hidden is the previous MTP output for this seq.
                prev_hidden = []
                prev_tokens = []
                positions = []
                for seq, _ in step_active:
                    sid = seq.seq_id
                    prev_hidden.append(feedback[sid])
                    prev_tokens.append(token_rows[sid][-1])
                    positions.append(slot_pos[sid] + 1)
                h_cat = torch.stack(prev_hidden, dim=0).contiguous()
                tok_cat = torch.cat(prev_tokens, dim=0).to(torch.int64).contiguous()
                out_h = self.runner._spec_mtp_decode_step(
                    s_seqs, h_cat, tok_cat, positions,
                    [p + 1 for p in positions],
                    layer_idx=min(j, len(self.model.mtp.layers) - 1))
                tokens_j, logits_j = self._draft_tokens(
                    out_h, s_seqs, active_tensors if len(s_seqs) == len(active_seqs) else None,
                    use_shortlist)
                for row, (seq, k) in enumerate(step_active):
                    sid = seq.seq_id
                    slot_pos[sid] = positions[row]
                    feedback[sid] = out_h[row].clone()
                    token_rows[sid].append(tokens_j[row:row + 1].clone())
                    if seq.temperature > 0:
                        rows_logits = draft_logits.get(sid)
                        if rows_logits is None:
                            rows_logits = []
                            draft_logits[sid] = rows_logits
                        rows_logits.append(logits_j[row].clone())
        finally:
            if state_backup is not None and restore_fn is not None:
                restore_fn(state_backup)

        if keep_drafts_on_device:
            assert len(seqs) == 1 and seqs[0].temperature <= 0
            return torch.cat(token_rows[seqs[0].seq_id]).to(torch.int64), draft_logits

        # One D2H sync for all drafted tokens across all seqs.
        flat_tokens = []
        offsets = []
        for _, seq, k in active:
            rows = token_rows[seq.seq_id][:k]
            offsets.append((seq.seq_id, k, len(flat_tokens)))
            if rows:
                flat_tokens.extend(rows)
        if flat_tokens:
            flat_list = torch.cat(flat_tokens, dim=0).to(torch.int64).cpu().tolist()
        else:
            flat_list = []
        for seq, k in ((seq, k) for _, seq, k in active):
            sid = seq.seq_id
            start = next(off for s, _, off in offsets if s == sid)
            drafts[seqs.index(seq)] = flat_list[start:start + k]
        return drafts, draft_logits

    # ------------------------------------------------------------------
    # Draft verification
    # ------------------------------------------------------------------

    def _sample_basic(self, seqs, logits_rows: torch.Tensor) -> list[int]:
        """Regular single-token sampling (handles penalties/full-vocab)."""
        if not seqs:
            return []
        runner = self.runner
        if any(runner._penalty_active(s) for s in seqs):
            runner._apply_penalties(logits_rows, seqs)
        full_vocab = any(runner._needs_full_vocab_sampling(s) for s in seqs)
        tensors = self._prepare_sample_cached(seqs)
        tokens = runner.sampler(
            logits_rows,
            tensors["temperatures"],
            tensors["top_ps"],
            tensors["top_ks"],
            tensors["min_ps"],
            full_vocab=full_vocab,
            min_p_only=self._min_p_only(seqs),
        )
        out = tokens.tolist()
        if any(runner._penalty_active(s) for s in seqs):
            runner._update_penalty_state(seqs, out, False)
        return out

    def _row_param_tensors(self, row_params: list[tuple], device) -> tuple:
        key = (str(device), tuple(tuple(float(v) for v in p) for p in row_params))
        cached = self._row_param_cache.get(key)
        if cached is not None:
            return cached
        temps = torch.tensor([p[0] for p in row_params], dtype=torch.float32,
                             device=device)
        top_ps = torch.tensor([p[1] for p in row_params], dtype=torch.float32,
                              device=device)
        top_ks = torch.tensor([p[2] for p in row_params], dtype=torch.int64,
                              device=device)
        min_ps = torch.tensor([p[3] for p in row_params], dtype=torch.float32,
                              device=device)
        result = (temps, top_ps, top_ks, min_ps)
        if len(self._row_param_cache) >= 16:
            self._row_param_cache.clear()
        self._row_param_cache[key] = result
        return result

    def _fast_minp_verify_eligible(self, seqs, drafts, draft_logits) -> bool:
        if len(seqs) != 1 or not drafts or not drafts[0]:
            return False
        if dist.is_available() and dist.is_initialized() and \
                dist.get_world_size() > 1:
            return False
        seq = seqs[0]
        if (seq.temperature <= 0.0 or float(seq.top_p) < 1.0
                or int(seq.top_k) > 0):
            return False
        if self.runner._penalty_active(seq):
            return False
        sampler = self.runner.sampler
        if sampler.vocab_start != 0:
            return False
        k = len(drafts[0])
        dl = draft_logits.get(seq.seq_id)
        if dl is None or len(dl) != k:
            return False
        return True

    @torch.inference_mode()
    def _verify_minp_single(self, seq, drafts_list, dlogits,
                            target_logits) -> VerifyResult:
        """Fast single-sequence min-p-only stochastic verification.

        Computes row max/sumexp on the stacked target+draft logits with fused
        Triton kernels, decides acceptance on GPU, and samples both the bonus
        row and all candidate residual rows on GPU before one host sync.
        """
        K = len(drafts_list)
        dev = target_logits.device
        V = target_logits.shape[1]
        assert target_logits.shape[0] == K + 1, (
            target_logits.shape, K)
        sampler = self.runner.sampler
        temp = float(seq.temperature)
        min_p = float(seq.min_p)
        log_mp = math.log(max(min_p, 1e-12)) if min_p > 0 else -math.inf
        tm = target_logits[:K + 1]
        dm = torch.stack(
            [d.to(torch.float32).reshape(-1) for d in dlogits], dim=0)
        comb = torch.cat((tm, dm), dim=0)
        if not comb.is_contiguous():
            comb = comb.contiguous()
        maxes = comb.amax(dim=-1)
        sumexp = minp_sumexp(comb, maxes, temp, log_mp)
        tokens_gpu = torch.tensor(
            drafts_list, dtype=torch.int64, device=dev)
        randoms = torch.rand(
            2 * K, generator=self._gen, device=dev, dtype=torch.float32)
        accept = fast_verify_accept(
            comb, maxes, sumexp, tokens_gpu, randoms[:K], temp, log_mp, K)
        residual = fast_residual_sample(
            comb, maxes, sumexp, randoms[K:], temp, log_mp, K)
        # Bonus sample (row K) via the fused min-p sampler.  It reuses the
        # precomputed row max, so no extra full-vocab max pass is needed.
        sampler.seed.add_(1)
        params = self._prepare_sample_cached([seq])
        bonus = launch_minp_sample(
            comb[K:K + 1], maxes[K:K + 1], params["temperatures"][:1],
            params["min_ps"][:1], sampler.seed, None,
            vocab_start=0, row_stride=V)
        packed = torch.cat(
            (accept.to(torch.int64), residual, bonus.to(torch.int64))).tolist()
        acc = packed[:K]
        res = packed[K:2 * K]
        bonus_tok = packed[2 * K]
        a = 0
        while a < K and acc[a]:
            a += 1
        if a == K:
            toks = list(drafts_list) + [int(bonus_tok)]
        else:
            toks = list(drafts_list[:a]) + [int(res[a])]
        row_indices = torch.arange(
            len(toks), dtype=torch.long, device=dev)
        return VerifyResult(
            new_tokens=[toks],
            row_indices=row_indices,
            accept_lengths=[len(toks)],
        )

    @torch.inference_mode()
    def verify(self, seqs: list, drafts: list[list[int]] | torch.Tensor,
               draft_logits: dict, target_logits: torch.Tensor,
               old_cached: list[int]) -> VerifyResult:
        """Accept/reject drafts and return accepted output tokens per seq."""
        if isinstance(drafts, torch.Tensor):
            predictions = sharded_argmax(target_logits, target_logits.shape[1])
            k = drafts.numel()
            tokens = torch.cat((drafts, predictions)).tolist()
            accepted = _greedy_accepted_tokens(tokens[:k], tokens[k:])
            n = len(accepted)
            return VerifyResult([accepted], None, [n], predictions[:n])
        if self._fast_minp_verify_eligible(seqs, drafts, draft_logits):
            return self._verify_minp_single(
                seqs[0], drafts[0], draft_logits[seqs[0].seq_id],
                target_logits)
        n = len(seqs)
        row_bases = []
        acc = 0
        for dr in drafts:
            row_bases.append(acc)
            acc += len(dr) + 1
        assert acc == target_logits.shape[0], (acc, target_logits.shape)
        new_tokens: list[list[int]] = [[] for _ in seqs]
        accept_lengths = [0] * n

        greedy_idxs = []
        stoch_idxs = []
        simple_idxs = []
        for i, seq in enumerate(seqs):
            if not drafts[i]:
                simple_idxs.append(i)
            elif seq.temperature <= 0:
                greedy_idxs.append(i)
            else:
                stoch_idxs.append(i)

        # Penalty state must be refreshed before applying penalties to rows.
        penalty_seqs = [seq for seq in seqs if self.runner._penalty_active(seq)]
        if penalty_seqs:
            self.runner._refresh_penalty_state(seqs, False)

        # ---- greedy draft verification ----
        if greedy_idxs:
            rows = []
            for i in greedy_idxs:
                base = row_bases[i]
                rows.extend(range(base, base + len(drafts[i]) + 1))
            greedy_logits = target_logits
            if len(rows) != acc:
                row_idx = torch.tensor(rows, dtype=torch.long,
                                       device=target_logits.device)
                greedy_logits = target_logits.index_select(0, row_idx)
            argmax = sharded_argmax(greedy_logits, target_logits.shape[1]).tolist()
            pos = 0
            for i in greedy_idxs:
                k = len(drafts[i])
                am = argmax[pos:pos + k + 1]
                pos += k + 1
                new_tokens[i] = _greedy_accepted_tokens(drafts[i], am)
                accept_lengths[i] = len(new_tokens[i])

        # ---- stochastic verification (probability-ratio rejection) ----
        if stoch_idxs:
            comb_rows = []
            row_params = []
            prob_rows = []   # (seq_i, kind, j)
            for i in stoch_idxs:
                seq = seqs[i]
                base = row_bases[i]
                k = len(drafts[i])
                params = (seq.temperature, seq.top_p, seq.top_k, seq.min_p)
                for j in range(k + 1):
                    comb_rows.append(target_logits[base + j])
                    row_params.append(params)
                for j in range(k):
                    comb_rows.append(draft_logits[seq.seq_id][j])
                    row_params.append(params)
            comb = torch.stack(comb_rows, dim=0).contiguous()
            temps, top_ps, top_ks, min_ps = self._row_param_tensors(
                row_params, comb.device)
            probs, _ = filtered_probabilities(
                self.runner.sampler, comb, temps, top_ps, top_ks, min_ps,
                min_p_only=all(
                    p[2] <= 0 and p[1] >= 1.0 for p in row_params))
            # Map each seq's target/draft probability row offsets.
            offsets = {}
            off = 0
            for i in stoch_idxs:
                k = len(drafts[i])
                offsets[i] = (off, off + k + 1)
                off += 2 * k + 1
            # Collect p(d) and q(d) for every draft token.
            entry_meta = []   # (seq_i, j)
            p_r = []
            q_r = []
            toks = []
            for i in stoch_idxs:
                t_off, d_off = offsets[i]
                for j, tok in enumerate(drafts[i]):
                    entry_meta.append((i, j))
                    p_r.append(t_off + j)
                    q_r.append(d_off + j)
                    toks.append(tok)
            if entry_meta:
                dev = comb.device
                p_idx = torch.tensor(p_r, dtype=torch.long, device=dev)
                q_idx = torch.tensor(q_r, dtype=torch.long, device=dev)
                tok_t = torch.tensor(toks, dtype=torch.long, device=dev)
                vocab_start = self.runner.sampler.vocab_start
                v_local = probs.shape[1]
                li = tok_t - vocab_start
                valid = (li >= 0) & (li < v_local)
                safe = li.clamp(0, v_local - 1)
                p_d = probs[p_idx, safe] * valid.float()
                q_d = probs[q_idx, safe] * valid.float()
                if dist.is_available() and dist.is_initialized() and \
                        dist.get_world_size() > 1:
                    dist.all_reduce(p_d, op=dist.ReduceOp.SUM)
                    dist.all_reduce(q_d, op=dist.ReduceOp.SUM)
                u = torch.rand(len(entry_meta), generator=self._gen,
                               device=dev, dtype=torch.float32)
                log_ratio = (
                    torch.log(p_d.clamp_min(1e-30))
                    - torch.log(q_d.clamp_min(1e-30)))
                accept = torch.log(u.clamp_min(1e-30)) < log_ratio
                accept_list = accept.tolist()
            else:
                accept_list = []

            # Determine accepted prefix per seq and collect bonus/residual rows.
            first_fail = {}
            pos = 0
            for i in stoch_idxs:
                k = len(drafts[i])
                flags = accept_list[pos:pos + k]
                pos += k
                a = 0
                while a < k and flags[a]:
                    a += 1
                first_fail[i] = a

            # Bonus rows (all drafts accepted): sample from target row K.
            bonus_idxs = [i for i in stoch_idxs if first_fail[i] == len(drafts[i])]
            bonus_tokens = {}
            if bonus_idxs:
                b_rows = torch.tensor(
                    [row_bases[i] + len(drafts[i]) for i in bonus_idxs],
                    dtype=torch.long, device=target_logits.device)
                b_logits = target_logits.index_select(0, b_rows)
                b_seqs = [seqs[i] for i in bonus_idxs]
                b_tokens = self._sample_basic(b_seqs, b_logits)
                for i, tok in zip(bonus_idxs, b_tokens):
                    bonus_tokens[i] = tok

            # Residual rows (first rejection): sample max(0, p - q).
            reject_idxs = [i for i in stoch_idxs if first_fail[i] < len(drafts[i])]
            residual_tokens = {}
            if reject_idxs:
                p_rows = []
                q_rows = []
                row_keys = []
                for i in reject_idxs:
                    a = first_fail[i]
                    t_off, d_off = offsets[i]
                    p_rows.append(probs[t_off + a])
                    q_rows.append(probs[d_off + a])
                    row_keys.append(int(seqs[i].seq_id * 131 + a))
                p_mat = torch.stack(p_rows, dim=0).contiguous()
                q_mat = torch.stack(q_rows, dim=0).contiguous()
                res_toks = sample_residual_rows(
                    self.runner.sampler, p_mat, q_mat, row_keys, self._gen)
                for i, tok in zip(reject_idxs, res_toks):
                    residual_tokens[i] = tok

            for i in stoch_idxs:
                a = first_fail[i]
                if a == len(drafts[i]):
                    new_tokens[i] = drafts[i][:] + [bonus_tokens[i]]
                else:
                    new_tokens[i] = drafts[i][:a] + [residual_tokens[i]]
                accept_lengths[i] = a + 1

        # ---- non-speculative rows (K=0) ----
        if simple_idxs:
            rows = torch.tensor(
                [row_bases[i] for i in simple_idxs], dtype=torch.long,
                device=target_logits.device)
            s_seqs = [seqs[i] for i in simple_idxs]
            tokens = self._sample_basic(
                s_seqs, target_logits.index_select(0, rows))
            for i, tok in zip(simple_idxs, tokens):
                new_tokens[i] = [tok]
                accept_lengths[i] = 1

        selected_rows = []
        for i, toks in enumerate(new_tokens):
            base = row_bases[i]
            selected_rows.extend(range(base, base + len(toks)))
        row_indices = torch.tensor(
            selected_rows, dtype=torch.long, device=target_logits.device)
        return VerifyResult(
            new_tokens=new_tokens,
            row_indices=row_indices,
            accept_lengths=accept_lengths,
        )

    def commit_states(self, seqs, old_cached: list[int], result: VerifyResult,
                      target_hidden: torch.Tensor) -> None:
        if result.device_tokens is not None:
            hidden = target_hidden[:result.accept_lengths[0]].clone().contiguous()
            self.set_state(seqs[0].seq_id, hidden, result.device_tokens, old_cached[0])
            return
        assert result.row_indices is not None
        selected = target_hidden.index_select(0, result.row_indices)
        offset = 0
        for seq, old_c, toks, n in zip(
                seqs, old_cached, result.new_tokens, result.accept_lengths):
            hidden = selected[offset:offset + n].clone().contiguous()
            offset += n
            tokens = torch.tensor(
                toks, dtype=torch.int64, device=target_hidden.device)
            self.set_state(seq.seq_id, hidden, tokens, old_c)
