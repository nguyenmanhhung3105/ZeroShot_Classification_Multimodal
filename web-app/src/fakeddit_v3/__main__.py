"""Standalone web gateway entry point."""
import argparse
from .demo_service import serve

parser = argparse.ArgumentParser()
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--web-host", choices=["127.0.0.1", "0.0.0.0"], default="127.0.0.1")
args = parser.parse_args()
serve(args.port, web_host=args.web_host)
