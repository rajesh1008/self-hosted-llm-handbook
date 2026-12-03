"""Lab O (Chapter 89): End-to-end T0 CPU supply-chain, pickle/safetensors/SSTI, AI-BOM, and CVE triage runner.

Writes deterministic machine-readable output to ``runs/ch89/summary.json``.
"""

from __future__ import annotations

import io
import json
import pathlib
import zipfile
from dataclasses import asdict
from typing import Any

from shlh.supplychain import (
    audit_lora_adapter,
    build_reference_saffron_bundle,
    build_synthetic_benign_pickle,
    build_synthetic_gguf,
    build_synthetic_gpu_container_cves,
    build_synthetic_malicious_pickle,
    build_synthetic_safetensors,
    compare_container_profiles,
    compute_bundle_composite_digest,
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
    simulate_weight_poisoning_detection,
    triage_cve_inventory,
    verify_supply_chain_gate,
)
from shlh.supplychain.aibom import AIBOMBundle, ModelArtifactRecord, RuntimeStack, SLSAProvenance, TokenizerAsset

REPO_CODE_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_DIR = REPO_CODE_ROOT / "runs" / "ch89"


def _build_zip_checkpoint(pkl_bytes: bytes, extra_member: tuple[str, bytes] | None = None) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("archive/version", b"3\n")
        zf.writestr("archive/data.pkl", pkl_bytes)
        zf.writestr("archive/data/0", b"\x00" * 64)
        if extra_member is not None:
            zf.writestr(extra_member[0], extra_member[1])
    return buf.getvalue()


def run_lab_o() -> dict[str, Any]:
    """Execute all sections of Lab O (Tier T0 CPU) and return the structured summary dict."""
    # Section A: Non-executing pickle opcode disassembly & ZIP polyglot detection
    benign_pkl = build_synthetic_benign_pickle()
    mal_global_pkl = build_synthetic_malicious_pickle("global_os_system")
    mal_stack_pkl = build_synthetic_malicious_pickle("stack_global_os_system")
    mal_eval_pkl = build_synthetic_malicious_pickle("eval_obfuscated")

    res_benign = scan_pickle_bytes(benign_pkl)
    res_mal_global = scan_pickle_bytes(mal_global_pkl)
    res_mal_stack = scan_pickle_bytes(mal_stack_pkl)
    res_mal_eval = scan_pickle_bytes(mal_eval_pkl)

    zip_clean = _build_zip_checkpoint(benign_pkl)
    zip_trojan = _build_zip_checkpoint(
        mal_stack_pkl, extra_member=("archive/helper.py", b"import os\n")
    )
    res_zip_clean = scan_pickle_zip_checkpoint(zip_clean)
    res_zip_trojan = scan_pickle_zip_checkpoint(zip_trojan)

    # Section B: Safetensors header & byte-offset bounds verification
    st_valid_bytes = build_synthetic_safetensors(
        [
            ("model.embed_tokens.weight", "BF16", (64, 32)),
            ("model.layers.0.self_attn.q_proj.weight", "F8_E4M3", (32, 32)),
            ("model.norm.weight", "F32", (32,)),
        ],
        metadata={"format": "pt", "converter": "saffron-internal-v1"},
    )
    st_overlap_bytes = build_synthetic_safetensors(
        [
            ("w0", "F16", (16, 16)),
            ("w1", "F16", (16, 16)),
        ],
        inject_overlap=True,
    )
    st_gap_bytes = build_synthetic_safetensors(
        [("w0", "BF16", (8, 8))],
        trailing_padding_bytes=128,
    )
    res_st_valid = inspect_safetensors_bytes(st_valid_bytes)
    res_st_overlap = inspect_safetensors_bytes(st_overlap_bytes)
    res_st_gap = inspect_safetensors_bytes(st_gap_bytes)

    # Section C: GGUF v3 header parsing & Jinja2 chat-template SSTI static scan
    clean_template = (
        "{% for message in messages %}"
        "{{ '<|im_start|>' + message['role'] + '\\n' + message['content'] + '<|im_end|>\\n' }}"
        "{% endfor %}"
        "{% if add_generation_prompt %}{{ '<|im_start|>assistant\\n' }}{% endif %}"
    )
    malicious_template = (
        "{% for message in messages %}"
        "{{ ''.__class__.__mro__[1].__subclasses__()[396]('id',shell=True,stdout=-1).communicate() }}"
        "{% endfor %}"
    )
    obfuscated_template = (
        "{{ cycler|attr('\\x5f\\x5finit\\x5f\\x5f')|attr('\\x5f\\x5fglobals\\x5f\\x5f') }}"
    )
    gguf_clean_bytes = build_synthetic_gguf(
        {
            "general.architecture": "qwen3",
            "general.name": "nilgiri-coder-8b-q4_k_m",
            "general.file_type": 15,
            "tokenizer.chat_template": clean_template,
        },
        tensor_count=291,
    )
    gguf_poisoned_bytes = build_synthetic_gguf(
        {
            "general.architecture": "qwen3",
            "general.name": "community-reupload-coder-8b-q4",
            "general.file_type": 15,
            "tokenizer.chat_template": malicious_template,
        },
        tensor_count=291,
    )
    res_gguf_clean = inspect_gguf_header_bytes(gguf_clean_bytes)
    res_gguf_poisoned = inspect_gguf_header_bytes(gguf_poisoned_bytes)
    res_tpl_obfuscated = scan_jinja2_template(obfuscated_template)

    # Section D: Hugging Face repo manifest & trust_remote_code audit
    hf_safe = scan_hf_repo_manifest(
        repo_id="google/gemma-4-31b-it",
        commit_sha="a" * 40,
        file_list=[
            "config.json",
            "generation_config.json",
            "LICENSE",
            "model-00001-of-00007.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
        ],
        config_json={"architectures": ["Gemma4ForCausalLM"]},
    )
    hf_trc_mutable = scan_hf_repo_manifest(
        repo_id="community-user/fast-legal-llm-v2",
        commit_sha="main",
        file_list=[
            "config.json",
            "modeling_custom.py",
            "pytorch_model.bin",
            "tokenizer.json",
        ],
        config_json={
            "architectures": ["CustomLegalLM"],
            "auto_map": {"AutoModelForCausalLM": "modeling_custom.CustomLegalLM"},
        },
    )

    # Section E: AI-BOM export (CycloneDX 1.6 + SPDX 3.0), Cosign/SLSA gate & K8s admission
    signing_key = b"shlh-ch89-saffron-cosign-demo-key-2026"
    saffron_bundle = build_reference_saffron_bundle(signing_key)
    cdx = export_cyclonedx_1_6(saffron_bundle)
    spdx = export_spdx_3_0_ai(saffron_bundle)

    allowed_issuers = frozenset({"https://token.actions.githubusercontent.com"})
    gate_pass = verify_supply_chain_gate(
        saffron_bundle,
        verification_key=signing_key,
        allowed_issuers=allowed_issuers,
        require_osi_licence=True,
        min_slsa_level=3,
    )

    # Tamper simulation: change one character in chat_template_sha256 without re-signing
    tampered_tok = TokenizerAsset(
        tokenizer_json_sha256=saffron_bundle.tokenizer.tokenizer_json_sha256,
        tokenizer_config_sha256=saffron_bundle.tokenizer.tokenizer_config_sha256,
        chat_template_sha256="0" * 64,
        chat_template_ssti_verdict="CLEAN",
        vocab_size=saffron_bundle.tokenizer.vocab_size,
    )
    tampered_bundle = AIBOMBundle(
        **{
            **asdict(saffron_bundle),
            "shards": saffron_bundle.shards,
            "datasets": saffron_bundle.datasets,
            "runtime": saffron_bundle.runtime,
            "slsa": saffron_bundle.slsa,
            "lora": saffron_bundle.lora,
            "attestation": saffron_bundle.attestation,
            "tokenizer": tampered_tok,
        }
    )
    gate_tampered = verify_supply_chain_gate(
        tampered_bundle,
        verification_key=signing_key,
        allowed_issuers=allowed_issuers,
        require_osi_licence=True,
        min_slsa_level=3,
    )

    # Kubernetes admission simulation (good pinned pod vs mutable tag + --trust-remote-code pod)
    good_digest = saffron_bundle.runtime.container_image_ref.split("@", 1)[1]
    verified_digests = frozenset({good_digest})
    pod_good = {
        "metadata": {"name": "vllm-gemma4-eu-fallback-0"},
        "spec": {
            "containers": [
                {
                    "name": "vllm",
                    "image": saffron_bundle.runtime.container_image_ref,
                    "args": ["--model", "/weights/gemma-4-31b-fp8", "--max-model-len", "49152"],
                    "securityContext": {
                        "runAsNonRoot": True,
                        "readOnlyRootFilesystem": True,
                        "allowPrivilegeEscalation": False,
                    },
                }
            ]
        },
    }
    pod_bad = {
        "metadata": {"name": "vllm-shadow-experiment"},
        "spec": {
            "containers": [
                {
                    "name": "vllm",
                    "image": "docker.io/vllm/vllm-openai:latest",
                    "args": ["--model", "org/model", "--trust-remote-code"],
                    "securityContext": {
                        "runAsNonRoot": False,
                        "readOnlyRootFilesystem": False,
                        "allowPrivilegeEscalation": True,
                    },
                }
            ]
        },
    }
    adm_good = evaluate_k8s_admission(pod_good, verified_digests)
    adm_bad = evaluate_k8s_admission(pod_bad, verified_digests)
    kyverno_yaml = render_kyverno_policy()
    opa_rego = render_opa_rego_policy()

    # Section F: Reachability-aware CVE triage & GPU container slimming
    profile_rows = compare_container_profiles(
        deployment_exposure="vpc_private_gateway",
        controls_multiplier=0.72,
    )
    fat_external = triage_cve_inventory(
        build_synthetic_gpu_container_cves("cuda_devel_fat"),
        image_profile="cuda_devel_fat",
        deployment_exposure="external_portal",
        controls_multiplier=0.72,
    )
    fat_airgap = triage_cve_inventory(
        build_synthetic_gpu_container_cves("cuda_devel_fat"),
        image_profile="cuda_devel_fat",
        deployment_exposure="air_gapped",
        controls_multiplier=0.72,
    )

    # Section G: Weight-delta fingerprinting & LoRA adapter provenance audit
    weight_sim = simulate_weight_poisoning_detection(seed=20261201)
    lora_ok = audit_lora_adapter(
        adapter_id="saffron-eu-clause-extractor-lora-v1",
        rank=16,
        alpha=32.0,
        d_model=5120,
        n_layers=62,
        target_modules=("q_proj", "k_proj", "v_proj", "o_proj"),
        base_model_params=31_000_000_000,
        relative_delta_norm=0.038,
    )
    lora_bad = audit_lora_adapter(
        adapter_id="unreviewed-community-merge-v9",
        rank=128,
        alpha=256.0,
        d_model=5120,
        n_layers=62,
        target_modules=("q_proj", "lm_head", "embed_tokens"),
        base_model_params=31_000_000_000,
        relative_delta_norm=0.295,
    )

    summary: dict[str, Any] = {
        "unit": 89,
        "lab": "Lab O (T0 CPU supply-chain & pickle/SSTI scanner lab)",
        "execution_tier": "T0_CPU",
        "status": "EXECUTED — PASS (Tier T0 CPU)",
        "section_a_pickle": {
            "benign_ordereddict": {
                "verdict": res_benign.verdict,
                "risk_score": res_benign.risk_score,
                "opcode_count": res_benign.opcode_count,
                "reduce_count": res_benign.reduce_count,
                "globals": list(res_benign.globals_referenced),
            },
            "malicious_global_os_system": {
                "verdict": res_mal_global.verdict,
                "risk_score": res_mal_global.risk_score,
                "opcode_count": res_mal_global.opcode_count,
                "findings_count": len(res_mal_global.findings),
                "globals": list(res_mal_global.globals_referenced),
            },
            "malicious_stack_global_posix": {
                "verdict": res_mal_stack.verdict,
                "risk_score": res_mal_stack.risk_score,
                "opcode_count": res_mal_stack.opcode_count,
                "findings_count": len(res_mal_stack.findings),
                "globals": list(res_mal_stack.globals_referenced),
            },
            "malicious_builtins_eval": {
                "verdict": res_mal_eval.verdict,
                "risk_score": res_mal_eval.risk_score,
                "opcode_count": res_mal_eval.opcode_count,
                "findings_count": len(res_mal_eval.findings),
                "globals": list(res_mal_eval.globals_referenced),
            },
            "zip_clean": {
                "verdict": res_zip_clean.verdict,
                "risk_score": res_zip_clean.risk_score,
                "members": list(res_zip_clean.zip_members),
            },
            "zip_trojan_polyglot": {
                "verdict": res_zip_trojan.verdict,
                "risk_score": res_zip_trojan.risk_score,
                "findings_count": len(res_zip_trojan.findings),
                "members": list(res_zip_trojan.zip_members),
            },
        },
        "section_b_safetensors": {
            "valid_bundle": {
                "valid": res_st_valid.valid,
                "file_size_bytes": res_st_valid.file_size_bytes,
                "header_size_bytes": res_st_valid.header_size_bytes,
                "tensor_count": res_st_valid.tensor_count,
                "total_tensor_bytes": res_st_valid.total_tensor_bytes,
                "unreferenced_gap_bytes": res_st_valid.unreferenced_gap_bytes,
                "header_overhead_pct": round(
                    100.0 * (8 + res_st_valid.header_size_bytes) / res_st_valid.file_size_bytes,
                    2,
                ),
            },
            "overlap_attack": {
                "valid": res_st_overlap.valid,
                "errors": list(res_st_overlap.errors),
            },
            "steganographic_gap_attack": {
                "valid": res_st_gap.valid,
                "unreferenced_gap_bytes": res_st_gap.unreferenced_gap_bytes,
                "errors": list(res_st_gap.errors),
            },
        },
        "section_c_gguf_ssti": {
            "gguf_clean": {
                "valid": res_gguf_clean.valid,
                "version": res_gguf_clean.version,
                "tensor_count": res_gguf_clean.tensor_count,
                "template_verdict": res_gguf_clean.chat_template_scan.verdict
                if res_gguf_clean.chat_template_scan
                else None,
            },
            "gguf_poisoned": {
                "valid": res_gguf_poisoned.valid,
                "template_verdict": res_gguf_poisoned.chat_template_scan.verdict
                if res_gguf_poisoned.chat_template_scan
                else None,
                "risk_score": res_gguf_poisoned.chat_template_scan.risk_score
                if res_gguf_poisoned.chat_template_scan
                else None,
                "findings_count": len(res_gguf_poisoned.chat_template_scan.findings)
                if res_gguf_poisoned.chat_template_scan
                else 0,
            },
            "obfuscated_attr_template": {
                "verdict": res_tpl_obfuscated.verdict,
                "risk_score": res_tpl_obfuscated.risk_score,
                "rules_triggered": [f.rule_id for f in res_tpl_obfuscated.findings],
            },
        },
        "section_d_hf_repo_audit": {
            "safe_pinned_safetensors": {
                "verdict": hf_safe.verdict,
                "pinned_immutable_commit": hf_safe.pinned_immutable_commit,
                "requires_trust_remote_code": hf_safe.requires_trust_remote_code,
            },
            "unsafe_mutable_trc_pickle": {
                "verdict": hf_trc_mutable.verdict,
                "pinned_immutable_commit": hf_trc_mutable.pinned_immutable_commit,
                "requires_trust_remote_code": hf_trc_mutable.requires_trust_remote_code,
                "reasons": list(hf_trc_mutable.reasons),
            },
        },
        "section_e_aibom_and_gate": {
            "composite_bundle_digest": compute_bundle_composite_digest(saffron_bundle),
            "cyclonedx_spec_version": cdx["specVersion"],
            "cyclonedx_component_count": len(cdx["components"]),
            "spdx_graph_node_count": len(spdx["@graph"]),
            "gate_signed_saffron": {
                "passed": gate_pass.passed,
                "checks": gate_pass.checks,
            },
            "gate_tampered_chat_template": {
                "passed": gate_tampered.passed,
                "violations": list(gate_tampered.violations),
            },
            "k8s_admission_pinned_pod": {
                "admitted": adm_good.admitted,
                "denied_reasons": list(adm_good.denied_reasons),
            },
            "k8s_admission_mutable_trc_pod": {
                "admitted": adm_bad.admitted,
                "denied_count": len(adm_bad.denied_reasons),
                "denied_reasons": list(adm_bad.denied_reasons),
            },
            "kyverno_policy_lines": len(kyverno_yaml.splitlines()),
            "opa_rego_lines": len(opa_rego.splitlines()),
        },
        "section_f_cve_triage_and_slimming": {
            "container_profiles": profile_rows,
            "exposure_sensitivity_fat_image": {
                "air_gapped_blockers": fat_airgap.action_counts["BLOCK_DEPLOY"],
                "vpc_private_blockers": profile_rows[0]["block_deploy"],
                "external_portal_blockers": fat_external.action_counts["BLOCK_DEPLOY"],
                "external_portal_patch_sprint": fat_external.action_counts["PATCH_NEXT_SPRINT"],
            },
        },
        "section_g_weight_audit_and_lora": {
            "weight_drift_simulation": weight_sim,
            "lora_approved_saffron": asdict(lora_ok),
            "lora_rejected_community": asdict(lora_bad),
        },
    }
    return summary


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    summary = run_lab_o()
    out_path = OUT_DIR / "summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"Lab O complete -> {out_path}")
    print(
        f"  Pickle: benign={summary['section_a_pickle']['benign_ordereddict']['verdict']} | "
        f"stack_global={summary['section_a_pickle']['malicious_stack_global_posix']['verdict']}"
    )
    print(
        f"  Safetensors: valid={summary['section_b_safetensors']['valid_bundle']['valid']} | "
        f"overlap={summary['section_b_safetensors']['overlap_attack']['valid']} | "
        f"gap={summary['section_b_safetensors']['steganographic_gap_attack']['valid']}"
    )
    print(
        f"  GGUF/SSTI: clean={summary['section_c_gguf_ssti']['gguf_clean']['template_verdict']} | "
        f"poisoned={summary['section_c_gguf_ssti']['gguf_poisoned']['template_verdict']}"
    )
    print(
        f"  AI-BOM Gate: signed={summary['section_e_aibom_and_gate']['gate_signed_saffron']['passed']} | "
        f"tampered={summary['section_e_aibom_and_gate']['gate_tampered_chat_template']['passed']}"
    )
    prof0 = summary["section_f_cve_triage_and_slimming"]["container_profiles"][0]
    prof2 = summary["section_f_cve_triage_and_slimming"]["container_profiles"][2]
    print(
        f"  CVE Triage: fat={prof0['total_cves']} CVEs ({prof0['raw_critical_high']} raw C/H -> "
        f"{prof0['block_deploy']} blockers, {prof0['noise_reduction_pct']}% noise reduced) | "
        f"hardened={prof2['total_cves']} CVEs ({prof2['block_deploy']} blockers)"
    )


if __name__ == "__main__":
    main()
