"""FastMCP server factory for SU2 tooling."""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError, version

from mcp.server.fastmcp import FastMCP

from . import tools
from .call_gate import gated   # B389: tools run off the event loop; SU2 work one call at a time, bounded wait

APP_NAME = "su2-mcp"
APP_INSTRUCTIONS = (
    "Expose SU2 session lifecycle, configuration, solver, and results "
    "management tools using FastMCP. Create a session first, then operate "
    "on its config, runs, and outputs."
)


def _server_version() -> str:
    """Return the package version, falling back to a development marker."""
    try:
        return version("su2-mcp")
    except PackageNotFoundError:
        return "0.0.0-dev"


def build_server() -> FastMCP:
    """Construct a FastMCP server with all SU2 tools registered."""
    server = FastMCP(
        APP_NAME,
        instructions=f"{APP_INSTRUCTIONS} Version: {_server_version()}.",
    )
    server.add_tool(gated(tools.ping))
    server.add_tool(gated(tools.create_su2_session))
    server.add_tool(gated(tools.close_su2_session))
    server.add_tool(gated(tools.get_session_info))
    server.add_tool(gated(tools.get_config_text))
    server.add_tool(gated(tools.parse_config))
    server.add_tool(gated(tools.update_config_entries))
    server.add_tool(gated(tools.configure_from_cpacs))
    server.add_tool(gated(tools.get_valid_config_options))
    server.add_tool(gated(tools.set_mesh))
    server.add_tool(gated(tools.generate_mesh_from_step))
    server.add_tool(gated(tools.analyze_mesh))
    server.add_tool(gated(tools.run_su2_solver))
    server.add_tool(gated(tools.generate_deformed_mesh))
    server.add_tool(gated(tools.get_su2_status))
    server.add_tool(gated(tools.list_result_files))
    server.add_tool(gated(tools.get_result_file_base64))
    server.add_tool(gated(tools.read_history_csv))
    server.add_tool(gated(tools.sample_surface_solution))
    return server


__all__ = ["APP_INSTRUCTIONS", "APP_NAME", "build_server"]
