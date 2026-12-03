"""Four routing paradigms plus hybrid policy-first router for heterogeneous LLM fleets.

Implements:
  1. PolicyRuleRouter: Hard residency, OSI licence, modality, schema, manifest & length gates
     (fails closed when zero models satisfy policy).
  2. EncoderClassifierRouter: Lightweight calibrated encoder / logistic difficulty classifier
     (modelling DeBERTa/ModernBERT at ~5.5 ms) with Platt/temperature scaling.
  3. SemanticCentroidRouter: L2-normalised cosine-similarity intent router with explicit
     out-of-distribution (OOD) escalation guard (~3.2 ms).
  4. MatrixFactorisationRouter: RouteLLM-style bilinear preference router predicting
     P(strong strictly preferred over small | x) from pairwise preference data (~4.0 ms).
  5. HybridPolicyClassifierRouter: Production layered router combining Stage 1 hard policy
     gate -> Stage 2 OOD semantic guard + calibrated scorer -> Stage 3 Bayes-optimal
     asymmetric threshold & TTFT SLO check.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from shlh.routing.metrics import fit_temperature_scaling, request_bayes_threshold
from shlh.routing.models import ModelEndpoint, RoutingDecision, RoutingRequest


def _sigmoid(z: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30.0, 30.0)))


# ---------------------------------------------------------------------------
# Paradigm 1: Deterministic Rule-Based & Policy Router
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class PolicyFilterResult:
    admissible: Tuple[str, ...]
    rejected: Dict[str, Tuple[str, ...]]


class PolicyRuleRouter:
    """Deterministic hard-policy filter and rule-based router (Stage 1 gate).

    Never allows a downstream probabilistic model to override sovereignty,
    air-gap isolation, OSI licence compliance, signed manifest integrity,
    modality or context-window constraints. Fails closed on empty admissible set.
    """

    def __init__(
        self,
        fleet: Dict[str, ModelEndpoint],
        workload_pins: Optional[Dict[str, str]] = None,
        length_escalation_tokens: Optional[int] = None,
        require_manifest_verified: bool = False,
        latency_ms: float = 0.18,
    ) -> None:
        self.fleet = fleet
        self.workload_pins = workload_pins or {}
        self.length_escalation_tokens = length_escalation_tokens
        self.require_manifest_verified = require_manifest_verified
        self.latency_ms = latency_ms

    def filter_admissible(self, req: RoutingRequest) -> PolicyFilterResult:
        """Apply every non-negotiable policy invariant and record exact rejection reasons."""
        admissible: List[str] = []
        rejected: Dict[str, Tuple[str, ...]] = {}
        needed_ctx = req.prompt_tokens + req.expected_output_tokens + req.expected_reasoning_tokens

        for name, ep in self.fleet.items():
            reasons: List[str] = []

            # 1. Air-gap & residency sovereignty gate
            if req.residency_required == "AIRGAP":
                if ep.residency_zone != "AIRGAP":
                    reasons.append(f"airgap_violation(zone={ep.residency_zone})")
            elif req.residency_required == "LOCAL_ONLY":
                if ep.residency_zone != "LOCAL":
                    reasons.append(f"local_only_violation(zone={ep.residency_zone})")
            elif req.residency_required == "EU":
                if ep.residency_zone != "EU":
                    reasons.append(f"residency_violation(need=EU,got={ep.residency_zone})")
            elif req.residency_required == "IN":
                # Saffron Ch 3 policy: Indian invoices/notices allowed in IN or zero-retention DPO-approved GLOBAL
                if ep.residency_zone not in ("IN", "GLOBAL"):
                    reasons.append(f"residency_violation(need=IN|GLOBAL,got={ep.residency_zone})")

            # 2. OSI licence compliance gate
            if req.osi_required and not ep.osi_licensed:
                reasons.append("non_osi_licence")

            # 3. Signed manifest gate (Aldermoor change-board rule)
            if self.require_manifest_verified and not ep.manifest_verified:
                reasons.append("unverified_manifest_hash")

            # 4. Modality gate
            if req.requires_vision and not ep.supports_vision:
                reasons.append("missing_vision_modality")

            # 5. Structured schema gate
            if req.requires_strict_schema and not ep.supports_strict_schema:
                reasons.append("missing_strict_schema")

            # 6. Hard context-window gate
            if needed_ctx > ep.max_context_tokens:
                reasons.append(f"context_overflow(need={needed_ctx},max={ep.max_context_tokens})")

            if reasons:
                rejected[name] = tuple(reasons)
            else:
                admissible.append(name)

        return PolicyFilterResult(admissible=tuple(admissible), rejected=rejected)

    def route(
        self,
        req: RoutingRequest,
        cheap_model: str,
        strong_model: str,
    ) -> RoutingDecision:
        """Route strictly via hard policies, workload pins, and optional length rule."""
        pf = self.filter_admissible(req)
        if not pf.admissible:
            return RoutingDecision(
                request_id=req.request_id,
                selected_model=None,
                admissible_models=(),
                denied=True,
                deny_reason="FAIL_CLOSED: zero endpoints satisfy hard policy constraints",
                stage_resolved="policy_deny",
                p_hard_score=1.0,
                threshold_used=1.0,
                router_latency_ms=self.latency_ms,
                metadata={"rejected_count": len(pf.rejected)},
            )

        # Deterministic workload pin (e.g., EU contract_review -> frontier_eu)
        pinned = self.workload_pins.get(req.workload)
        if pinned is not None:
            if pinned in pf.admissible:
                return RoutingDecision(
                    request_id=req.request_id,
                    selected_model=pinned,
                    admissible_models=pf.admissible,
                    denied=False,
                    deny_reason=None,
                    stage_resolved="policy_pin",
                    p_hard_score=1.0,
                    threshold_used=0.0,
                    router_latency_ms=self.latency_ms,
                    metadata={"pin_reason": f"workload_pin:{req.workload}"},
                )
            return RoutingDecision(
                request_id=req.request_id,
                selected_model=None,
                admissible_models=pf.admissible,
                denied=True,
                deny_reason=f"FAIL_CLOSED: pinned model {pinned} failed policy checks",
                stage_resolved="policy_deny",
                p_hard_score=1.0,
                threshold_used=1.0,
                router_latency_ms=self.latency_ms,
            )

        # Length-only heuristic rule
        length_exceeded = (
            self.length_escalation_tokens is not None
            and req.prompt_tokens >= self.length_escalation_tokens
        )
        if length_exceeded and strong_model in pf.admissible:
            chosen = strong_model
            score = 1.0
        elif cheap_model in pf.admissible and not length_exceeded:
            chosen = cheap_model
            score = 0.0
        elif strong_model in pf.admissible:
            chosen = strong_model
            score = 1.0
        else:
            # Fallback to cheapest admissible endpoint
            chosen = min(pf.admissible, key=lambda m: self.fleet[m].output_cost_per_mtok)
            score = 0.5

        return RoutingDecision(
            request_id=req.request_id,
            selected_model=chosen,
            admissible_models=pf.admissible,
            denied=False,
            deny_reason=None,
            stage_resolved="policy_rule",
            p_hard_score=score,
            threshold_used=float(self.length_escalation_tokens or 0),
            router_latency_ms=self.latency_ms,
        )


# ---------------------------------------------------------------------------
# Paradigm 2: Lightweight Encoder / Classifier Router (DeBERTa/ModernBERT model)
# ---------------------------------------------------------------------------

class EncoderClassifierRouter:
    """Calibrated logistic classifier over dense encoder + structural features.

    Models a distilled DeBERTa-v3-small / ModernBERT encoder head scoring
    P(hard | x) in ~5.5 ms, with optional overconfidence simulation and
    temperature scaling calibration on a held-out calibration split.
    """

    def __init__(
        self,
        l2_reg: float = 0.05,
        lr: float = 0.35,
        n_iters: int = 450,
        latency_ms: float = 5.5,
        simulate_overconfidence_factor: float = 1.0,
    ) -> None:
        self.l2_reg = l2_reg
        self.lr = lr
        self.n_iters = n_iters
        self.latency_ms = latency_ms
        self.simulate_overconfidence_factor = simulate_overconfidence_factor
        self.weights_: Optional[np.ndarray] = None
        self.bias_: float = 0.0
        self.temperature_: float = 1.0
        self.feat_mean_: Optional[np.ndarray] = None
        self.feat_std_: Optional[np.ndarray] = None

    @staticmethod
    def _extract_x(requests: Sequence[RoutingRequest]) -> np.ndarray:
        return np.asarray([list(r.features) + list(r.embedding) for r in requests], dtype=float)

    def fit(
        self,
        train_requests: Sequence[RoutingRequest],
        cal_requests: Optional[Sequence[RoutingRequest]] = None,
    ) -> "EncoderClassifierRouter":
        x_raw = self._extract_x(train_requests)
        y = np.asarray([1.0 if r.is_hard else 0.0 for r in train_requests], dtype=float)

        self.feat_mean_ = np.mean(x_raw, axis=0)
        self.feat_std_ = np.maximum(np.std(x_raw, axis=0), 1e-6)
        x = (x_raw - self.feat_mean_) / self.feat_std_

        n, d = x.shape
        w = np.zeros(d, dtype=float)
        b = 0.0

        for _ in range(self.n_iters):
            z = x @ w + b
            p = _sigmoid(z)
            err = p - y
            grad_w = (x.T @ err) / n + self.l2_reg * w
            grad_b = float(np.mean(err))
            w -= self.lr * grad_w
            b -= self.lr * grad_b

        self.weights_ = w * self.simulate_overconfidence_factor
        self.bias_ = b * self.simulate_overconfidence_factor
        self.temperature_ = 1.0

        if cal_requests is not None and len(cal_requests) > 0:
            raw_logits = self.predict_logits(cal_requests)
            y_cal = [r.is_hard for r in cal_requests]
            self.temperature_ = fit_temperature_scaling(raw_logits, y_cal)

        return self

    def predict_logits(self, requests: Sequence[RoutingRequest]) -> np.ndarray:
        if self.weights_ is None or self.feat_mean_ is None or self.feat_std_ is None:
            raise RuntimeError("EncoderClassifierRouter must be fitted before prediction")
        x_raw = self._extract_x(requests)
        x = (x_raw - self.feat_mean_) / self.feat_std_
        return x @ self.weights_ + self.bias_

    def predict_proba(self, requests: Sequence[RoutingRequest], calibrated: bool = True) -> np.ndarray:
        logits = self.predict_logits(requests)
        t = self.temperature_ if calibrated else 1.0
        return np.asarray(_sigmoid(logits / t), dtype=float)


# ---------------------------------------------------------------------------
# Paradigm 3: Semantic Centroid Router (Cosine Similarity + OOD Guard)
# ---------------------------------------------------------------------------

class SemanticCentroidRouter:
    """Embedding-centroid router using cosine similarity to curated intent exemplars.

    Computes cosine similarity to known intent centroids, scores hard-class
    affinity via softmax over similarities, and triggers an explicit OOD
    escalation whenever max cosine similarity drops below `ood_cosine_threshold`.
    """

    def __init__(
        self,
        softmax_temp: float = 0.18,
        ood_cosine_threshold: float = 0.52,
        latency_ms: float = 3.2,
    ) -> None:
        self.softmax_temp = softmax_temp
        self.ood_cosine_threshold = ood_cosine_threshold
        self.latency_ms = latency_ms
        self.centroids_: Dict[str, np.ndarray] = {}
        self.intent_hard_rate_: Dict[str, float] = {}

    def fit(self, train_requests: Sequence[RoutingRequest]) -> "SemanticCentroidRouter":
        """Build L2-normalised centroids from curated in-distribution training intents."""
        grouped: Dict[str, List[np.ndarray]] = {}
        hard_flags: Dict[str, List[float]] = {}
        for r in train_requests:
            if r.is_ood:
                # OOD intents are unseen when centroids are curated
                continue
            grouped.setdefault(r.true_intent, []).append(np.asarray(r.embedding, dtype=float))
            hard_flags.setdefault(r.true_intent, []).append(1.0 if r.is_hard else 0.0)

        self.centroids_ = {}
        self.intent_hard_rate_ = {}
        for intent, vecs in grouped.items():
            mean_v = np.mean(np.stack(vecs, axis=0), axis=0)
            norm = float(np.linalg.norm(mean_v))
            self.centroids_[intent] = mean_v / max(norm, 1e-12)
            self.intent_hard_rate_[intent] = float(np.mean(hard_flags[intent]))
        return self

    def score_request(self, req: RoutingRequest) -> Tuple[float, float, str, bool]:
        """Return (p_hard, max_cosine, nearest_intent, ood_triggered)."""
        if not self.centroids_:
            raise RuntimeError("SemanticCentroidRouter must be fitted before scoring")
        e = np.asarray(req.embedding, dtype=float)
        e_norm = float(np.linalg.norm(e))
        if e_norm > 1e-12:
            e = e / e_norm

        intents = list(self.centroids_.keys())
        sims = np.asarray([float(np.dot(e, self.centroids_[k])) for k in intents], dtype=float)
        best_idx = int(np.argmax(sims))
        max_cos = float(sims[best_idx])
        nearest = intents[best_idx]
        ood_triggered = max_cos < self.ood_cosine_threshold

        # Softmax weights over similarities
        shifted = (sims - np.max(sims)) / max(self.softmax_temp, 1e-6)
        weights = np.exp(shifted)
        weights /= np.sum(weights)
        hard_rates = np.asarray([self.intent_hard_rate_[k] for k in intents], dtype=float)
        p_in_dist = float(np.dot(weights, hard_rates))

        # If OOD guard fires, force conservative escalation score
        p_hard = max(p_in_dist, 0.95) if ood_triggered else p_in_dist
        return p_hard, max_cos, nearest, ood_triggered

    def predict_proba(self, requests: Sequence[RoutingRequest]) -> np.ndarray:
        return np.asarray([self.score_request(r)[0] for r in requests], dtype=float)


# ---------------------------------------------------------------------------
# Paradigm 4: Matrix-Factorisation Preference Router (RouteLLM-style)
# ---------------------------------------------------------------------------

class MatrixFactorisationRouter:
    """RouteLLM-style bilinear preference router predicting P(strong needed | x).

    Learns low-rank model embeddings v_m in R^r, model biases beta_m, and
    prompt projection phi(x) = W_p x + b_p in R^r from pairwise preference tuples:
        P(strong > small | x) = sigmoid( (v_strong - v_small)^T phi(x) + (beta_strong - beta_small) )
    With temperature scaling calibration on a held-out preference split.
    """

    def __init__(
        self,
        latent_dim: int = 6,
        l2_reg: float = 0.03,
        lr: float = 0.25,
        n_iters: int = 500,
        latency_ms: float = 4.0,
        seed: int = 20270315,
    ) -> None:
        self.latent_dim = latent_dim
        self.l2_reg = l2_reg
        self.lr = lr
        self.n_iters = n_iters
        self.latency_ms = latency_ms
        self.seed = seed

        self.w_proj_: Optional[np.ndarray] = None  # shape (d_in, r)
        self.b_proj_: Optional[np.ndarray] = None  # shape (r,)
        self.model_vecs_: Dict[str, np.ndarray] = {}
        self.model_bias_: Dict[str, float] = {}
        self.feat_mean_: Optional[np.ndarray] = None
        self.feat_std_: Optional[np.ndarray] = None
        self.temperature_: float = 1.0

    @staticmethod
    def _extract_x(requests: Sequence[RoutingRequest]) -> np.ndarray:
        return np.asarray([list(r.embedding) + list(r.features) for r in requests], dtype=float)

    def fit_pairwise(
        self,
        train_requests: Sequence[RoutingRequest],
        small_name: str,
        strong_name: str,
        cal_requests: Optional[Sequence[RoutingRequest]] = None,
    ) -> "MatrixFactorisationRouter":
        """Fit bilinear preference factors from synthetic pairwise win labels.

        Preference target y_i = 1 when strong strictly beats small (sampled from
        ground-truth accuracy gap or hard label in golden set), 0 when small ties/wins.
        """
        rng = np.random.default_rng(self.seed)
        x_raw = self._extract_x(train_requests)
        self.feat_mean_ = np.mean(x_raw, axis=0)
        self.feat_std_ = np.maximum(np.std(x_raw, axis=0), 1e-6)
        x = (x_raw - self.feat_mean_) / self.feat_std_

        # Pairwise preference labels: 1 if strong wins cleanly, 0 if small matches/beats
        # Uses deterministic probability target (soft preference or binary hard indicator)
        y = np.asarray([1.0 if r.is_hard else 0.0 for r in train_requests], dtype=float)

        n, d = x.shape
        r = self.latent_dim
        w_p = rng.normal(0.0, 0.25, size=(d, r))
        b_p = np.zeros(r, dtype=float)
        v_sm = rng.normal(0.0, 0.25, size=(r,))
        v_st = rng.normal(0.0, 0.25, size=(r,))
        beta_sm = 0.0
        beta_st = 0.0

        for _ in range(self.n_iters):
            phi = x @ w_p + b_p  # (n, r)
            dv = v_st - v_sm  # (r,)
            db = beta_st - beta_sm
            z = phi @ dv + db  # (n,)
            p = _sigmoid(z)
            err = (p - y) / n  # (n,)

            grad_dv = phi.T @ err  # (r,)
            grad_phi = np.outer(err, dv)  # (n, r)
            grad_wp = x.T @ grad_phi + self.l2_reg * w_p
            grad_bp = np.sum(grad_phi, axis=0) + self.l2_reg * b_p

            w_p -= self.lr * grad_wp
            b_p -= self.lr * grad_bp
            v_st -= self.lr * (grad_dv + self.l2_reg * v_st)
            v_sm -= self.lr * (-grad_dv + self.l2_reg * v_sm)
            beta_st -= self.lr * float(np.sum(err))
            beta_sm -= self.lr * float(-np.sum(err))

        self.w_proj_ = w_p
        self.b_proj_ = b_p
        self.model_vecs_ = {small_name: v_sm, strong_name: v_st}
        self.model_bias_ = {small_name: beta_sm, strong_name: beta_st}
        self.temperature_ = 1.0

        if cal_requests is not None and len(cal_requests) > 0:
            raw_logits = self.predict_win_logits(cal_requests, small_name, strong_name)
            y_cal = [r.is_hard for r in cal_requests]
            self.temperature_ = fit_temperature_scaling(raw_logits, y_cal)

        return self

    def predict_win_logits(
        self,
        requests: Sequence[RoutingRequest],
        small_name: str,
        strong_name: str,
    ) -> np.ndarray:
        if self.w_proj_ is None or self.b_proj_ is None or self.feat_mean_ is None or self.feat_std_ is None:
            raise RuntimeError("MatrixFactorisationRouter must be fitted first")
        x_raw = self._extract_x(requests)
        x = (x_raw - self.feat_mean_) / self.feat_std_
        phi = x @ self.w_proj_ + self.b_proj_
        dv = self.model_vecs_[strong_name] - self.model_vecs_[small_name]
        db = self.model_bias_[strong_name] - self.model_bias_[small_name]
        return phi @ dv + db

    def predict_strong_needed_proba(
        self,
        requests: Sequence[RoutingRequest],
        small_name: str,
        strong_name: str,
        calibrated: bool = True,
    ) -> np.ndarray:
        """Predict P(strong strictly beats small | x) = 1 - P(small matches/beats strong | x)."""
        logits = self.predict_win_logits(requests, small_name, strong_name)
        t = self.temperature_ if calibrated else 1.0
        return np.asarray(_sigmoid(logits / t), dtype=float)


# ---------------------------------------------------------------------------
# Production Layered Architecture: Hybrid Policy + OOD + Calibrated Scorer
# ---------------------------------------------------------------------------

class HybridPolicyClassifierRouter:
    """Three-stage production router combining hard policy, OOD guard & Bayes threshold.

    Stage 1 (0.18 ms): PolicyRuleRouter prunes inadmissible models and fails closed.
    Stage 2 (5.80 ms): SemanticCentroidRouter OOD guard + calibrated EncoderClassifierRouter.
    Stage 3 (<0.05 ms): Bayes-optimal asymmetric threshold tau*(x) from exact marginal
                        token delta and domain error cost C_err.
    """

    def __init__(
        self,
        policy_router: PolicyRuleRouter,
        encoder_router: EncoderClassifierRouter,
        centroid_router: SemanticCentroidRouter,
        override_threshold: Optional[float] = None,
        total_router_latency_ms: float = 5.8,
    ) -> None:
        self.policy_router = policy_router
        self.encoder_router = encoder_router
        self.centroid_router = centroid_router
        self.override_threshold = override_threshold
        self.total_router_latency_ms = total_router_latency_ms

    def route(
        self,
        req: RoutingRequest,
        cheap_model: str,
        strong_model: str,
    ) -> RoutingDecision:
        pf = self.policy_router.filter_admissible(req)
        if not pf.admissible:
            return RoutingDecision(
                request_id=req.request_id,
                selected_model=None,
                admissible_models=(),
                denied=True,
                deny_reason="FAIL_CLOSED: zero endpoints satisfy hard policy constraints",
                stage_resolved="policy_deny",
                p_hard_score=1.0,
                threshold_used=1.0,
                router_latency_ms=self.policy_router.latency_ms,
            )

        pinned = self.policy_router.workload_pins.get(req.workload)
        if pinned is not None:
            if pinned in pf.admissible:
                return RoutingDecision(
                    request_id=req.request_id,
                    selected_model=pinned,
                    admissible_models=pf.admissible,
                    denied=False,
                    deny_reason=None,
                    stage_resolved="policy_pin",
                    p_hard_score=1.0,
                    threshold_used=0.0,
                    router_latency_ms=self.policy_router.latency_ms,
                )
            return RoutingDecision(
                request_id=req.request_id,
                selected_model=None,
                admissible_models=pf.admissible,
                denied=True,
                deny_reason=f"FAIL_CLOSED: pinned model {pinned} violated policy",
                stage_resolved="policy_deny",
                p_hard_score=1.0,
                threshold_used=1.0,
                router_latency_ms=self.policy_router.latency_ms,
            )

        # If only one of cheap/strong is admissible, resolve immediately without running ML scorer
        cheap_ok = cheap_model in pf.admissible
        strong_ok = strong_model in pf.admissible
        if not cheap_ok and strong_ok:
            return RoutingDecision(
                request_id=req.request_id,
                selected_model=strong_model,
                admissible_models=pf.admissible,
                denied=False,
                deny_reason=None,
                stage_resolved="policy_prune",
                p_hard_score=1.0,
                threshold_used=0.0,
                router_latency_ms=self.policy_router.latency_ms,
            )
        if cheap_ok and not strong_ok:
            return RoutingDecision(
                request_id=req.request_id,
                selected_model=cheap_model,
                admissible_models=pf.admissible,
                denied=False,
                deny_reason=None,
                stage_resolved="policy_prune",
                p_hard_score=0.0,
                threshold_used=1.0,
                router_latency_ms=self.policy_router.latency_ms,
            )

        # Stage 2a: Semantic OOD guard
        _, max_cos, nearest, ood_triggered = self.centroid_router.score_request(req)
        if ood_triggered:
            return RoutingDecision(
                request_id=req.request_id,
                selected_model=strong_model,
                admissible_models=pf.admissible,
                denied=False,
                deny_reason=None,
                stage_resolved="ood_escalate",
                p_hard_score=0.98,
                threshold_used=self.centroid_router.ood_cosine_threshold,
                router_latency_ms=self.total_router_latency_ms,
                metadata={"max_cosine": max_cos, "nearest_intent": nearest},
            )

        # Stage 2b: Calibrated encoder classifier probability
        p_hard = float(self.encoder_router.predict_proba([req], calibrated=True)[0])

        # Stage 3: Bayes-optimal asymmetric threshold
        if self.override_threshold is not None:
            tau = self.override_threshold
        else:
            tau = request_bayes_threshold(
                req,
                self.policy_router.fleet[cheap_model],
                self.policy_router.fleet[strong_model],
            )

        chosen = strong_model if p_hard >= tau else cheap_model
        return RoutingDecision(
            request_id=req.request_id,
            selected_model=chosen,
            admissible_models=pf.admissible,
            denied=False,
            deny_reason=None,
            stage_resolved="hybrid_bayes",
            p_hard_score=p_hard,
            threshold_used=tau,
            router_latency_ms=self.total_router_latency_ms,
            metadata={"max_cosine": max_cos, "nearest_intent": nearest},
        )
