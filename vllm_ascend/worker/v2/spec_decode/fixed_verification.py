# SPDX-License-Identifier: Apache-2.0

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from vllm_ascend.scene_aware_verification import ScenarioVerificationConfig
from vllm_ascend.worker.v2.spec_decode.dspark.av_log import AVLogger


@dataclass(frozen=True)
class FixedVerificationPlan:
    scheduled_tokens: np.ndarray
    scheduled_drafts: np.ndarray
    query_offsets: np.ndarray
    logits_offsets: np.ndarray

    @property
    def verified_drafts(self) -> int:
        return int(self.logits_offsets[-1]) - len(self.scheduled_tokens)


class FixedVerificationManager:
    """Track resident request budgets and plan one target batch at a time."""

    def __init__(self, config: ScenarioVerificationConfig, num_speculative_steps: int, *, log: bool):
        self.config = config
        self.num_speculative_steps = num_speculative_steps
        self.request_caps: dict[str, int] = {}
        self.resident_cap_total = 0
        self._rows: dict[str, tuple[int, int, int]] | None = None
        self._logger = AVLogger(lane="scenario", interval=config.log_interval) if log and config.log_interval else None

    def resolve_cap(self, sampling_params) -> int:
        extra_args = sampling_params.extra_args if sampling_params is not None else None
        budget = self.config.resolve(extra_args, self.num_speculative_steps + 1)
        assert budget is not None
        return budget - 1

    def register_request(self, req_id: str, cap: int) -> None:
        self.resident_cap_total += cap - self.request_caps.get(req_id, 0)
        self.request_caps[req_id] = cap

    def remove_request(self, req_id: str) -> None:
        self.resident_cap_total -= self.request_caps.pop(req_id, 0)

    def add_request(self, req_idx: int) -> None:
        # The upstream hook has only a slot index. Ascend registers by request ID.
        pass

    def get_num_tokens(self, scheduled_tokens, scheduled_drafts) -> int:
        if self._rows is not None:
            raise RuntimeError("The previous scenario verification plan is still pending")
        rows = {}
        total = 0
        for req_id, scheduled in scheduled_tokens.items():
            count = len(scheduled_drafts.get(req_id, ()))
            if not 0 <= count < scheduled or count > self.num_speculative_steps:
                raise RuntimeError(f"Invalid scheduled width {scheduled} and draft count {count} for {req_id}")
            if req_id not in self.request_caps:
                raise RuntimeError(f"Missing scenario verification budget for scheduled request {req_id}")
            verified = min(count, self.request_caps[req_id])
            rows[req_id] = (scheduled, count, verified)
            total += scheduled - count + verified
        self._rows = rows
        return total

    def take_plan(self, req_ids: Sequence[str]) -> FixedVerificationPlan:
        rows, self._rows = self._rows, None
        if rows is None:
            raise RuntimeError("No pending scenario verification plan")
        if len(req_ids) != len(rows) or set(req_ids) != rows.keys():
            raise RuntimeError("Scenario verification plan does not match the input batch")

        scheduled, drafts, verified = np.asarray([rows[req_id] for req_id in req_ids], dtype=np.int32).reshape(-1, 3).T
        query_offsets = np.zeros(len(req_ids) + 1, dtype=np.int32)
        logits_offsets = np.zeros_like(query_offsets)
        np.cumsum(scheduled - drafts + verified, out=query_offsets[1:])
        np.cumsum(verified + 1, out=logits_offsets[1:])
        return FixedVerificationPlan(scheduled, drafts, query_offsets, logits_offsets)

    def batch_can_replay(self, has_prefill: bool) -> bool:
        rows = self._rows
        return (
            not has_prefill
            and bool(rows)
            and all(scheduled == drafts + 1 and drafts > 0 for scheduled, drafts, _ in rows.values())
            and any(verified > 0 for _, _, verified in rows.values())
        )

    def clear_plan(self) -> None:
        self._rows = None

    def record_plan(self, plan, batch_desc, *, has_prefill: bool, can_replay: bool) -> None:
        if self._logger is None:
            return
        self._logger.note_graph_mode(batch_desc.cg_mode)
        if batch_desc.cg_mode.name != "FULL":
            reason = "prefill" if has_prefill else "no_bucket" if can_replay else "non_speculative_batch"
        else:
            reason = None
        self._logger.record(
            num_reqs=len(plan.scheduled_tokens),
            scheduled_drafts=int(plan.scheduled_drafts.sum()),
            admitted_drafts=plan.verified_drafts,
            verify_tokens=int(plan.query_offsets[-1]),
            padded_tokens=batch_desc.num_tokens,
            resident_requests=len(self.request_caps),
            resident_cap_total=self.resident_cap_total,
            fallback_reason=reason,
        )

    def record_confidences(self, confidence_probs, input_batch) -> None:
        pass

    def batches_to_profile(self, capture_sizes):
        return ()

    def set_initial_cost_curves(self, timings) -> None:
        pass
