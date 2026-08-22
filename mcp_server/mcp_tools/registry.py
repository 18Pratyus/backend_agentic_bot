"""
The single place where tools are registered with the MCP server.

Adding a new browser action is two steps and nothing else:
    1. write mcp_tools/browser_tools/<action>.py with one function in it
    2. import it here and add one mcp.tool(...) line

Keeping registration in one file means the full tool surface is readable at a
glance, rather than scattered across decorators in twenty modules.
"""

from fastmcp import FastMCP

from .on_browser_thread import on_browser_thread

# --- Browser: navigation ---
from .browser_tools.open_url import open_url
from .browser_tools.go_back import go_back
from .browser_tools.get_page_info import get_page_info

# --- Browser: perception ---
from .browser_tools.observe_page import observe_page
from .browser_tools.read_page_text import read_page_text
from .browser_tools.take_screenshot import take_screenshot

# --- Browser: interaction ---
from .browser_tools.click_element import click_element
from .browser_tools.type_into_element import type_into_element
from .browser_tools.select_option import select_option
from .browser_tools.set_checkbox import set_checkbox
from .browser_tools.press_key import press_key
from .browser_tools.scroll_page import scroll_page

# --- Browser: lifecycle ---
from .browser_tools.close_browser import close_browser


def register_all(mcp: FastMCP) -> None:
    """Register every browser tool with the given FastMCP server instance.

    Each is wrapped with on_browser_thread so it runs on the one thread that owns
    Playwright, regardless of which FastMCP worker serves the request.
    """
    browser_tools = [
        # Navigation
        open_url,
        go_back,
        get_page_info,
        # Perception
        observe_page,
        read_page_text,
        take_screenshot,
        # Interaction
        click_element,
        type_into_element,
        select_option,
        set_checkbox,
        press_key,
        scroll_page,
        # Lifecycle
        close_browser,
    ]

    for tool in browser_tools:
        mcp.tool(on_browser_thread(tool))
