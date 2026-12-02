"""Independent official MCP Python SDK interoperability verification against the pinned 2025-11-25 server.

Uses the third-party `mcp` SDK (`ClientSession` + `stdio_client`) over real operating-system pipes
to verify handshake negotiation, catalogue digest parity, read-only tool invocation, application-level
tool errors (`isError=True`), RPC error propagation (`-32602`), and host-side rejection of a drifted
server catalogue.
"""
from __future__ import annotations

import importlib.metadata
import os
import sys
from pathlib import Path
from typing import Any

from mcp import ClientSession, MCPError, StdioServerParameters
from mcp.client.stdio import stdio_client

from shlh.agent import mcp_stdio


def _attr(obj: Any, snake: str, camel: str) -> Any:
    return getattr(obj, snake) if hasattr(obj, snake) else getattr(obj, camel)


def canonical_sdk_tools(list_tools_result: Any) -> list[dict[str, Any]]:
    """Normalise official SDK Tool objects back into the reviewed canonical schema subset."""
    out: list[dict[str, Any]] = []
    for t in list_tools_result.tools:
        out.append(
            {
                "name": t.name,
                "description": t.description,
                "inputSchema": _attr(t, "input_schema", "inputSchema"),
            }
        )
    return out


async def verify_sdk_interoperability(
    *,
    server_script: Path | None = None,
    expected_tools: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run an actual official `mcp` Python SDK client against the pinned stdio fixture server."""
    script = (server_script or Path(mcp_stdio.__file__).with_name("mcp_fixture_server.py")).resolve()
    expected = expected_tools if expected_tools is not None else [mcp_stdio.TOOL]
    expected_digest = mcp_stdio.catalogue_digest(expected)

    env = {"PYTHONIOENCODING": "utf-8"}
    if os.name == "nt" and "SystemRoot" in os.environ:
        env["SystemRoot"] = os.environ["SystemRoot"]

    params = StdioServerParameters(
        command=sys.executable,
        args=["-I", str(script)],
        env=env,
    )

    records: list[dict[str, Any]] = []
    failure_msg: str | None = None
    async with stdio_client(params) as (read_stream, write_stream):
        async with ClientSession(read_stream, write_stream) as session:
            init_res = await session.initialize()
            negotiated_version = _attr(init_res, "protocol_version", "protocolVersion")
            server_info = _attr(init_res, "server_info", "serverInfo")
            records.append(
                {
                    "case": "sdk_initialize",
                    "negotiated_protocol_version": negotiated_version,
                    "pinned_server_version": mcp_stdio.VERSION,
                    "server_name": server_info.name,
                    "version_matched": negotiated_version == mcp_stdio.VERSION,
                }
            )
            if negotiated_version != mcp_stdio.VERSION:
                failure_msg = f"unexpected negotiated version {negotiated_version!r}"
            else:
                listed = await session.list_tools()
                normalised = canonical_sdk_tools(listed)
                observed_digest = mcp_stdio.catalogue_digest(normalised)
                catalogue_matched = observed_digest == expected_digest
                records.append(
                    {
                        "case": "sdk_catalogue_verify",
                        "observed_digest": observed_digest,
                        "expected_digest": expected_digest,
                        "matched": catalogue_matched,
                    }
                )
                if not catalogue_matched:
                    failure_msg = "discovered MCP catalogue drifted from reviewed host contract"
                else:
                    # Valid read-only calls
                    for topic in ("retention", "training"):
                        res = await session.call_tool("policy_excerpt", {"topic": topic})
                        text = res.content[0].text if res.content else ""
                        records.append(
                            {
                                "case": f"sdk_call_{topic}",
                                "is_error": bool(_attr(res, "is_error", "isError")),
                                "taint": "untrusted_observation",
                                "text": text,
                            }
                        )

                    # Application-level tool error (isError=True)
                    bad_arg = await session.call_tool("policy_excerpt", {"topic": "invalid-topic"})
                    records.append(
                        {
                            "case": "sdk_tool_error",
                            "is_error": bool(_attr(bad_arg, "is_error", "isError")),
                            "text": bad_arg.content[0].text if bad_arg.content else "",
                        }
                    )

                    # RPC error (-32602) on unexposed mutation tool
                    rpc_code = None
                    try:
                        await session.call_tool("create_draft", {"name": "x.txt", "text": "no"})
                    except MCPError as exc:
                        rpc_code = exc.error.code
                    records.append(
                        {
                            "case": "sdk_unexposed_mutation_rpc_error",
                            "rpc_error_code": rpc_code,
                        }
                    )

    if failure_msg is not None:
        raise RuntimeError(failure_msg)

    return {
        "scope": "executed independent official Python mcp SDK client over real OS stdio pipes against pinned 2025-11-25 server",
        "mcp_sdk_version": importlib.metadata.version("mcp"),
        "expected_catalogue_digest": expected_digest,
        "records": records,
    }
