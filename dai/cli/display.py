
from rich.console import Console

from dai.utils import ts

console = Console()


def print_info(msg: str):
    console.print(f"  [dim]{ts()}[/] [cyan]{msg}[/]")


def print_error(msg: str):
    console.print(f"  [dim]{ts()}[/] [bold red]ERROR:[/] {msg}")


def print_success(msg: str):
    console.print(f"  [dim]{ts()}[/] [green]{msg}[/]")


def print_warning(msg: str):
    console.print(f"  [dim]{ts()}[/] [yellow]{msg}[/]")
