#!/usr/bin/env python3

"""
Example Local MCP Server

Transport: Streamable HTTP
Host: 127.0.0.1
Port: 8000
Endpoint: /mcp

Tools:
    hello
    calculator
    get_system_info
    get_current_time
"""

import platform
import socket

from datetime import datetime
from mcp.server.fastmcp import FastMCP


# ============================================================
# MCP Server
# ============================================================

mcp = FastMCP(
    "Local PC Tools",
    host="127.0.0.1",
    port=8000,
    streamable_http_path="/mcp",
)


# ============================================================
# Tool 1: Hello
# ============================================================

@mcp.tool()
def hello(name: str = "User") -> str:
    """
    Say hello to the specified user.

    Args:
        name: Name of the person.

    Returns:
        Greeting message.
    """

    return f"Hello {name}! Your local MCP server is working."


# ============================================================
# Tool 2: Calculator
# ============================================================

@mcp.tool()
def calculator(
    a: float,
    b: float,
    operation: str = "add",
) -> dict:
    """
    Perform a basic mathematical calculation.

    Supported operations:
        add
        subtract
        multiply
        divide
    """

    if operation == "add":
        result = a + b

    elif operation == "subtract":
        result = a - b

    elif operation == "multiply":
        result = a * b

    elif operation == "divide":

        if b == 0:
            return {
                "success": False,
                "error": "Division by zero",
            }

        result = a / b

    else:
        return {
            "success": False,
            "error": f"Unsupported operation: {operation}",
        }

    return {
        "success": True,
        "operation": operation,
        "a": a,
        "b": b,
        "result": result,
    }


# ============================================================
# Tool 3: System Information
# ============================================================

@mcp.tool()
def get_system_info() -> dict:
    """
    Get basic information about the local computer.

    This tool does not modify system settings.
    """

    return {
        "hostname": socket.gethostname(),
        "operating_system": platform.system(),
        "os_release": platform.release(),
        "os_version": platform.version(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
    }


# ============================================================
# Tool 4: Current Time
# ============================================================

@mcp.tool()
def get_current_time() -> dict:
    """
    Get the current local date and time.
    """

    now = datetime.now().astimezone()

    return {
        "date": now.strftime("%Y-%m-%d"),
        "time": now.strftime("%H:%M:%S"),
        "timezone": str(now.tzinfo),
        "iso_datetime": now.isoformat(),
    }


# ============================================================
# Entry Point
# ============================================================

if __name__ == "__main__":

    print("Starting Local MCP Server...")
    print("Endpoint: http://127.0.0.1:8000/mcp")

    mcp.run(
        transport="streamable-http"
    )