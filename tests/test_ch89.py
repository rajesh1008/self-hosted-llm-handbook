"""Rigorous test suite for Chapter 89 (Model and software supply chain)."""

from __future__ import annotations

import io
import json
import pathlib
import struct
import zipfile
from dataclasses import asdict

import pytest

from labs.ch89.run_ch89 import run_lab_o
from shlh.supplychain import (
    AIBOMBundle,
    CVERecord,
    ModelArtifactRecord,
    RuntimeStack,
    SLSAProvenance,
    TokenizerAsset,
    audit_lora_adapter,
    build_reference_saffron_bundle,
    build_synthetic_benign_pickle,
    build_synthetic_gguf,
    build_synthetic_gpu_container_cves,
    build_synthetic_malicious_pickle,
    build_synthetic_safetensors,
    compare_container_profiles,
    compare_weight_fingerprints,
    compute_bundle_composite_digest,
    compute_layer_fingerprint,
    evaluate_cve,
    evaluate_k8s_admission,
    export_cyclonedx_1_6,
    export_spdx_3_0_ai,
    inspect_gguf_header_bytes,
    inspect_safetensors_bytes,
    render_kyverno_policy,
    render_opa_rego_policy,
    scan_hf_repo_manifest,
    scan_jinja2_template,
    scan_pickle_bytes,
    scan_pickle_zip_checkpoint,
    sign_attestation,
    simulate_weight_poisoning_detection,
    triage_cve_inventory,
    verify_supply_chain_gate,
)
from shlh.supplychain.cve_triage import compute_controls_multiplier


# --- 1. Pickle opcode & ZIP checkpoint scanner tests ---


def test_pickle_benign_ordereddict_passes_allowlist() -> None:
    res = scan_pickle_bytes(build_synthetic_benign_pickle())
    assert res.verdict == "SAFE_ALLOWLIST_ONLY"
    assert res.is_safe is True
    assert res.risk_score == 0.0
    assert res.protocol == 4
    assert "collections.OrderedDict" in res.globals_referenced


@pytest.mark.parametrize(
    "variant,expected_symbol",
    [
        ("global_os_system", "os.system"),
        ("stack_global_os_system", "posix.system"),
        ("eval_obfuscated", "builtins.eval"),
    ],
)
def test_pickle_malicious_variants_detected_without_execution(
    variant: str, expected_symbol: str
) -> None:
    res = scan_pickle_bytes(build_synthetic_malicious_pickle(variant))
    assert res.verdict == "MALICIOUS"
    assert res.is_safe is False
    assert res.risk_score >= 8.5
    assert expected_symbol in res.globals_referenced
    assert any(f.severity == "CRITICAL" and f.symbol == expected_symbol for f in res.findings)


def test_pickle_empty_and_truncated_streams_flagged() -> None:
    empty_res = scan_pickle_bytes(b"")
    assert empty_res.verdict == "MALFORMED"
    assert empty_res.is_safe is False

    # Missing STOP opcode (truncated valid prefix)
    trunc = build_synthetic_benign_pickle()[:-1]
    trunc_res = scan_pickle_bytes(trunc)
    assert trunc_res.verdict in ("SUSPICIOUS", "MALFORMED")
    assert any(f.opcode == "MISSING_STOP" for f in trunc_res.findings)


def test_pickle_dynamic_stack_global_obfuscation_flagged_critical() -> None:
    # STACK_GLOBAL without two literal unicode pushes immediately available
    # PROTO 4, EMPTY_TUPLE, STACK_GLOBAL, STOP
    obf = b"\x80\x04)\x93."
    res = scan_pickle_bytes(obf)
    assert res.verdict == "MALICIOUS"
    assert any(f.symbol == "<dynamic_stack_global>" for f in res.findings)


def test_pickle_zip_duplicate_entry_differential_and_polyglot() -> None:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("archive/data.pkl", build_synthetic_benign_pickle())
        # Duplicate member name with malicious payload (parser differential attack)
        zf.writestr("archive/data.pkl", build_synthetic_malicious_pickle("stack_global_os_system"))
        zf.writestr("archive/backdoor.py", b"import subprocess\n")
    res = scan_pickle_zip_checkpoint(buf.getvalue())
    assert res.verdict == "MALICIOUS"
    opcodes = {f.opcode for f in res.findings}
    assert "ZIP_DUPLICATE" in opcodes
    assert "ZIP_EXEC_MEMBER" in opcodes
    assert "STACK_GLOBAL" in opcodes


# --- 2. Safetensors binary header & bounds verifier tests ---


def test_safetensors_valid_tight_packing_and_exact_byte_math() -> None:
    raw = build_synthetic_safetensors(
        [
            ("embed", "BF16", (64, 32)),   # 64*32*2 = 4096 bytes
            ("proj", "F8_E4M3", (32, 32)), # 32*32*1 = 1024 bytes
            ("norm", "F32", (32,)),        # 32*4 = 128 bytes
        ],
        metadata={"format": "pt"},
    )
    res = inspect_safetensors_bytes(raw)
    assert res.valid is True
    assert res.tensor_count == 3
    assert res.total_tensor_bytes == 4096 + 1024 + 128
    assert res.unreferenced_gap_bytes == 0
    assert res.errors == ()


def test_safetensors_rejects_header_dos_duplicate_keys_overlap_and_gap() -> None:
    # 1. Header length > safety cap (100 MiB)
    dos_buf = struct.pack("<Q", 200 * 1024 * 1024) + b"{}"
    res_dos = inspect_safetensors_bytes(dos_buf)
    assert res_dos.valid is False
    assert any("exceeds safety cap" in e for e in res_dos.errors)

    # 2. Duplicate JSON key differential attack
    dup_hdr = b'{"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]},"w":{"dtype":"F16","shape":[2],"data_offsets":[0,4]}}'
    dup_buf = struct.pack("<Q", len(dup_hdr)) + dup_hdr + b"\x00\x00\x00\x00"
    res_dup = inspect_safetensors_bytes(dup_buf)
    assert res_dup.valid is False
    assert any("Duplicate JSON key" in e for e in res_dup.errors)

    # 3. Overlapping tensor offsets
    ov_buf = build_synthetic_safetensors([("a", "F16", (4, 4)), ("b", "F16", (4, 4))], inject_overlap=True)
    res_ov = inspect_safetensors_bytes(ov_buf)
    assert res_ov.valid is False
    assert any("Overlapping tensor interval" in e for e in res_ov.errors)

    # 4. Unreferenced gap / trailing steganographic bytes
    gap_buf = build_synthetic_safetensors([("a", "BF16", (4, 4))], trailing_padding_bytes=64)
    res_gap = inspect_safetensors_bytes(gap_buf)
    assert res_gap.valid is False
    assert res_gap.unreferenced_gap_bytes == 64


# --- 3. GGUF & Jinja2 chat-template SSTI scanner tests ---


def test_gguf_clean_and_poisoned_template_detection() -> None:
    clean_tpl = "{% for m in messages %}{{ m['role'] + ': ' + m['content'] }}{% endfor %}"
    clean_gguf = build_synthetic_gguf(
        {"general.architecture": "llama", "tokenizer.chat_template": clean_tpl}, tensor_count=12
    )
    r_clean = inspect_gguf_header_bytes(clean_gguf)
    assert r_clean.valid is True
    assert r_clean.version == 3
    assert r_clean.chat_template_scan is not None
    assert r_clean.chat_template_scan.verdict == "CLEAN"

    evil_tpl = "{{ ''.__class__.__mro__[1].__subclasses__()[10] }}"
    evil_gguf = build_synthetic_gguf(
        {"general.architecture": "llama", "tokenizer.chat_template": evil_tpl}, tensor_count=12
    )
    r_evil = inspect_gguf_header_bytes(evil_gguf)
    assert r_evil.valid is False
    assert r_evil.chat_template_scan is not None
    assert r_evil.chat_template_scan.verdict == "BLOCKED"


def test_jinja2_obfuscated_attr_and_nested_loop_dos() -> None:
    obf = "{{ cycler|attr('\\x5f\\x5finit\\x5f\\x5f') }}"
    res_obf = scan_jinja2_template(obf)
    assert res_obf.verdict == "BLOCKED"
    rules = {f.rule_id for f in res_obf.findings}
    assert {"SSTI-002", "SSTI-003", "SSTI-004"}.issubset(rules)

    nested_dos = (
        "{% for a in x %}{% for b in x %}{% for c in x %}{% for d in x %}"
        "{{ a }}{% endfor %}{% endfor %}{% endfor %}{% endfor %}"
    )
    res_dos = scan_jinja2_template(nested_dos)
    assert res_dos.verdict == "WARN"
    assert any(f.rule_id == "SSTI-008" for f in res_dos.findings)


def test_hf_repo_manifest_audit_rules() -> None:
    safe = scan_hf_repo_manifest(
        repo_id="org/model",
        commit_sha="0123456789abcdef" * 2 + "01234567",
        file_list=["config.json", "model.safetensors", "tokenizer.json"],
        config_json={"architectures": ["LlamaForCausalLM"]},
    )
    assert safe.verdict == "PASS"

    trc = scan_hf_repo_manifest(
        repo_id="org/custom",
        commit_sha="main",
        file_list=["config.json", "modeling_x.py", "pytorch_model.bin"],
        config_json={"auto_map": {"AutoModelForCausalLM": "modeling_x.X"}},
    )
    assert trc.verdict == "REJECT"
    assert trc.pinned_immutable_commit is False
    assert trc.requires_trust_remote_code is True


# --- 4. AI-BOM (CycloneDX 1.6 / SPDX 3.0), Cosign gate & K8s admission tests ---


def test_cyclonedx_and_spdx_export_schema_invariants() -> None:
    key = b"test-signing-key"
    bundle = build_reference_saffron_bundle(key)
    cdx = export_cyclonedx_1_6(bundle)
    assert cdx["bomFormat"] == "CycloneDX"
    assert cdx["specVersion"] == "1.6"
    assert any(c["type"] == "machine-learning-model" for c in cdx["components"])
    assert any(c["type"] == "container" for c in cdx["components"])
    assert len(cdx["dependencies"]) == 1

    spdx = export_spdx_3_0_ai(bundle)
    assert "@context" in spdx and "3.0" in spdx["@context"]
    types = {n["type"] for n in spdx["@graph"]}
    assert {"ai_AIPackage", "software_Package", "dataset_DatasetPackage", "Relationship"}.issubset(types)


def test_supply_chain_gate_passes_valid_and_detects_single_byte_tamper() -> None:
    key = b"test-signing-key"
    bundle = build_reference_saffron_bundle(key)
    issuers = frozenset({"https://token.actions.githubusercontent.com"})

    ok = verify_supply_chain_gate(bundle, key, issuers, require_osi_licence=True, min_slsa_level=3)
    assert ok.passed is True
    assert all(ok.checks.values())

    # Wrong verification key must fail
    wrong_key = verify_supply_chain_gate(bundle, b"other-key", issuers)
    assert wrong_key.passed is False
    assert wrong_key.checks["cosign_signature_verified"] is False

    # Mutating a single shard hash invalidates composite digest -> signature mismatch
    mutated_shards = (
        ModelArtifactRecord(
            bundle.shards[0].relative_path,
            bundle.shards[0].format_type,
            bundle.shards[0].size_bytes,
            "f" * 64,
        ),
    ) + bundle.shards[1:]
    tampered = AIBOMBundle(
        **{
            **asdict(bundle),
            "shards": mutated_shards,
            "tokenizer": bundle.tokenizer,
            "datasets": bundle.datasets,
            "runtime": bundle.runtime,
            "slsa": bundle.slsa,
            "lora": bundle.lora,
            "attestation": bundle.attestation,
        }
    )
    assert compute_bundle_composite_digest(tampered) != compute_bundle_composite_digest(bundle)
    bad = verify_supply_chain_gate(tampered, key, issuers)
    assert bad.passed is False
    assert bad.checks["cosign_signature_verified"] is False


def test_supply_chain_gate_enforces_osi_licence_and_slsa_level() -> None:
    key = b"aldermoor-hsm-key"
    base = build_reference_saffron_bundle(key)
    custom_slsa = SLSAProvenance(
        slsa_build_level=1,
        builder_id="local-dev-laptop",
        source_repo_uri="https://git.internal/repo",
        source_commit_sha="b" * 40,
        hermetic_build=False,
        reproducible=False,
    )
    unsigned = AIBOMBundle(
        **{
            **asdict(base),
            "licence_spdx": "Mistral-Research-NonCommercial",
            "slsa": custom_slsa,
            "shards": base.shards,
            "tokenizer": base.tokenizer,
            "datasets": base.datasets,
            "runtime": base.runtime,
            "lora": base.lora,
            "attestation": None,
        }
    )
    dig = compute_bundle_composite_digest(unsigned)
    att = sign_attestation(dig, key, "keyed_hsm", "hsm://aldermoor", "release-bot", rekor_log_index=None)
    signed = AIBOMBundle(
        **{
            **asdict(unsigned),
            "shards": unsigned.shards,
            "tokenizer": unsigned.tokenizer,
            "datasets": unsigned.datasets,
            "runtime": unsigned.runtime,
            "slsa": unsigned.slsa,
            "lora": unsigned.lora,
            "attestation": att,
        }
    )
    res = verify_supply_chain_gate(
        signed,
        key,
        frozenset({"hsm://aldermoor"}),
        require_osi_licence=True,
        min_slsa_level=3,
        require_rekor_log=False,
    )
    assert res.passed is False
    assert res.checks["cosign_signature_verified"] is True
    assert res.checks["slsa_provenance_verified"] is False
    assert res.checks["licence_policy_compliant"] is False


def test_k8s_admission_and_policy_renderers() -> None:
    good_digest = "sha256:" + "a" * 64
    pod_ok = {
        "metadata": {"name": "vllm-ok"},
        "spec": {
            "containers": [
                {
                    "name": "vllm",
                    "image": f"registry.saffron.internal/llm/vllm@{good_digest}",
                    "args": ["--model", "/weights"],
                    "securityContext": {
                        "runAsNonRoot": True,
                        "readOnlyRootFilesystem": True,
                        "allowPrivilegeEscalation": False,
                    },
                }
            ]
        },
    }
    assert evaluate_k8s_admission(pod_ok, frozenset({good_digest})).admitted is True

    pod_env_trc = {
        "metadata": {"name": "vllm-env-trc"},
        "spec": {
            "containers": [
                {
                    "name": "vllm",
                    "image": f"registry.saffron.internal/llm/vllm@{good_digest}",
                    "env": [{"name": "TRUST_REMOTE_CODE", "value": "true"}],
                    "securityContext": {
                        "runAsNonRoot": True,
                        "readOnlyRootFilesystem": True,
                        "allowPrivilegeEscalation": False,
                    },
                }
            ]
        },
    }
    dec = evaluate_k8s_admission(pod_env_trc, frozenset({good_digest}))
    assert dec.admitted is False
    assert any("TRUST_REMOTE_CODE" in r for r in dec.denied_reasons)

    assert "kind: ClusterPolicy" in render_kyverno_policy()
    assert "package kubernetes.admission.llm_supply_chain" in render_opa_rego_policy()


# --- 5. Reachability-aware CVE triage & slimming tests ---


def test_cve_reachability_never_defers_network_kev_and_strips_build_tools() -> None:
    mc = compute_controls_multiplier(True, True, True, True)
    assert 0.68 <= mc <= 1.0

    net_kev = CVERecord("CVE-1", "jinja2", "network_exposed", 9.1, 0.72, True, True, "SSTI")
    dec_net = evaluate_cve(net_kev, "vpc_private_gateway", mc)
    assert dec_net.action == "BLOCK_DEPLOY"
    assert dec_net.vex_status == "affected"

    gcc_cve = CVERecord("CVE-2", "gcc-13", "build_toolchain", 8.8, 0.01, False, False, "Compiler")
    dec_gcc = evaluate_cve(gcc_cve, "vpc_private_gateway", mc)
    assert dec_gcc.action == "STRIP_AT_BUILD"
    assert dec_gcc.vex_status == "not_affected"
    assert dec_gcc.effective_score < 2.0


def test_container_profile_slimming_monotonic_improvements() -> None:
    rows = compare_container_profiles()
    assert len(rows) == 3
    fat, std, slim = rows
    assert fat["total_cves"] > std["total_cves"] > slim["total_cves"]
    assert fat["compressed_gib"] > std["compressed_gib"] > slim["compressed_gib"]
    assert fat["pull_time_1gbps_s"] > std["pull_time_1gbps_s"] > slim["pull_time_1gbps_s"]
    assert slim["block_deploy"] == 0
    # Verify exact binary GiB -> bit conversion at 1 Gbps (80% efficiency):
    expected_pull_fat = round(7.8 * (1024**3) * 8 / (1e9 * 0.80), 1)
    assert fat["pull_time_1gbps_s"] == expected_pull_fat


def test_cve_triage_rejects_invalid_layer_or_exposure() -> None:
    bad = CVERecord("CVE-X", "pkg", "unknown_layer", 7.0, 0.1, False, True, "bad")
    with pytest.raises(ValueError, match="Unknown layer"):
        evaluate_cve(bad)
    ok = CVERecord("CVE-Y", "pkg", "runtime_loaded", 7.0, 0.1, False, True, "ok")
    with pytest.raises(ValueError, match="Unknown exposure"):
        evaluate_cve(ok, deployment_exposure="public_internet_raw")


# --- 6. Weight-delta fingerprinting & LoRA audit tests ---


def test_weight_fingerprinting_separates_quantisation_from_surgical_backdoor() -> None:
    fp = compute_layer_fingerprint("layer0", [0.1, -0.2, 0.3, -0.4])
    assert len(fp.sha256) == 64
    assert fp.element_count == 4

    sim = simulate_weight_poisoning_detection(seed=20261201)
    assert sim["identical_check"]["classification"] == "IDENTICAL"
    assert sim["uniform_quantisation_check"]["classification"] == "UNIFORM_QUANTISATION_DRIFT"
    assert sim["uniform_quantisation_check"]["drift_concentration_ratio"] < 2.0
    assert sim["surgical_backdoor_check"]["classification"] == "CONCENTRATED_LAYER_ANOMALY"
    assert sim["surgical_backdoor_check"]["drift_concentration_ratio"] > 10.0
    assert sim["surgical_backdoor_check"]["flagged_layers"] == ["model.layers.11.mlp.down_proj.weight"]


def test_lora_audit_math_and_rejection_boundaries() -> None:
    ok = audit_lora_adapter(
        adapter_id="ok-lora",
        rank=16,
        alpha=32.0,
        d_model=4096,
        n_layers=32,
        target_modules=("q_proj", "v_proj"),
        base_model_params=8_000_000_000,
        relative_delta_norm=0.04,
    )
    assert ok.passed is True
    assert ok.scaling_factor == 2.0
    # 2 modules * 32 layers * (2 * 4096 * 16) = 8,388,608 params -> 0.1049% of 8B
    assert ok.adapter_param_fraction_pct == round(100.0 * 8_388_608 / 8_000_000_000, 4)

    bad = audit_lora_adapter(
        adapter_id="bad-lora",
        rank=128,
        alpha=256.0,
        d_model=4096,
        n_layers=32,
        target_modules=("q_proj", "lm_head"),
        base_model_params=8_000_000_000,
        relative_delta_norm=0.25,
    )
    assert bad.passed is False
    assert "lm_head" in bad.unapproved_modules
    assert len(bad.reasons) == 3


# --- 7. End-to-end Lab O execution & summary.json contract test ---


def test_lab_o_end_to_end_and_summary_json_schema() -> None:
    summary = run_lab_o()
    assert summary["unit"] == 89
    assert summary["status"] == "EXECUTED — PASS (Tier T0 CPU)"
    assert summary["section_a_pickle"]["benign_ordereddict"]["verdict"] == "SAFE_ALLOWLIST_ONLY"
    assert summary["section_a_pickle"]["malicious_stack_global_posix"]["verdict"] == "MALICIOUS"
    assert summary["section_b_safetensors"]["valid_bundle"]["valid"] is True
    assert summary["section_b_safetensors"]["overlap_attack"]["valid"] is False
    assert summary["section_c_gguf_ssti"]["gguf_poisoned"]["template_verdict"] == "BLOCKED"
    assert summary["section_e_aibom_and_gate"]["gate_signed_saffron"]["passed"] is True
    assert summary["section_e_aibom_and_gate"]["gate_tampered_chat_template"]["passed"] is False

    summary_file = pathlib.Path(__file__).resolve().parents[1] / "runs" / "ch89" / "summary.json"
    assert summary_file.exists()
    loaded = json.loads(summary_file.read_text(encoding="utf-8"))
    assert loaded["section_e_aibom_and_gate"]["composite_bundle_digest"] == summary["section_e_aibom_and_gate"]["composite_bundle_digest"]
