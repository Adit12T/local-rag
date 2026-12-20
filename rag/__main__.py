import argparse
import logging

import uvicorn

from .config import Config, load_config
import os

from .ollama_client import Ollama
from .openai_client import OpenAICompatible
from .server import create_app

LOOPBACK = {"127.0.0.1", "localhost", "::1"}


def make_llm(cfg: Config) -> Ollama | OpenAICompatible:
    if cfg.provider == "openai":
        logging.getLogger("rag").warning(
            "provider: openai sends document chunks and questions to %s", cfg.openai_base_url)
        return OpenAICompatible(cfg.openai_base_url, cfg.openai_api_key or os.environ.get("OPENAI_API_KEY", ""),
                                cfg.embed_model, cfg.chat_model, cfg.temperature)
    return Ollama(cfg.ollama_url, cfg.embed_model, cfg.chat_model, cfg.embed_query_prefix, cfg.embed_doc_prefix,
                  cfg.num_ctx, cfg.temperature)


def users_cli(argv: list[str]) -> int:
    """python -m rag users add|list|passwd|groups|disable|enable|delete ...  and  python -m rag audit verify"""
    import getpass
    import sys

    from .auth import Auth

    parser = argparse.ArgumentParser(prog="python -m rag users")
    parser.add_argument("-c", "--config", default="config.yaml")
    sub = parser.add_subparsers(dest="cmd", required=True)
    add = sub.add_parser("add", help="create a user (asks for the password)")
    add.add_argument("name")
    add.add_argument("--groups", default="", help="comma-separated, e.g. hr,eng")
    add.add_argument("--admin", action="store_true")
    sub.add_parser("list")
    for cmd in ("passwd", "disable", "enable", "delete"):
        sub.add_parser(cmd).add_argument("name")
    g = sub.add_parser("groups", help="replace a user's groups")
    g.add_argument("name")
    g.add_argument("groups", help="comma-separated")
    sub.add_parser("verify-audit", help="check the audit log hash chain")
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    cfg.data_dir.mkdir(parents=True, exist_ok=True)
    auth = Auth(cfg.data_dir / "auth.sqlite")

    def ask_password() -> str:
        pw = sys.stdin.readline().rstrip("\n") if not sys.stdin.isatty() else getpass.getpass("Password: ")
        if sys.stdin.isatty() and getpass.getpass("Again: ") != pw:
            raise SystemExit("passwords differ")
        return pw

    try:
        if args.cmd == "add":
            groups = [x for x in args.groups.split(",") if x.strip()]
            name = auth.add_user(args.name, ask_password(), groups, args.admin)
            auth.audit("cli", "user.add", name, "ok", {"groups": groups, "admin": args.admin})
            print(f"added {name}" + (" (admin)" if args.admin else ""))
        elif args.cmd == "list":
            for u in auth.users():
                flags = " ".join(f for f, on in (("admin", u["admin"]), ("disabled", u["disabled"])) if on)
                print(f"{u['name']:20} {','.join(u['groups']) or '-':30} {flags}")
        elif args.cmd == "passwd":
            auth.update_user(args.name, password=ask_password())
            auth.audit("cli", "user.change", args.name, "ok", {"password": "changed"})
        elif args.cmd in ("disable", "enable"):
            auth.update_user(args.name, disabled=args.cmd == "disable")
            auth.audit("cli", "user.change", args.name, "ok", {"disabled": args.cmd == "disable"})
        elif args.cmd == "groups":
            auth.update_user(args.name, groups=[x for x in args.groups.split(",") if x.strip()])
            auth.audit("cli", "user.change", args.name, "ok", {"groups": args.groups})
        elif args.cmd == "delete":
            auth.delete_user(args.name)
            auth.audit("cli", "user.delete", args.name)
        elif args.cmd == "verify-audit":
            result = auth.verify_audit()
            print(result)
            return 0 if result["ok"] else 1
    except (ValueError, KeyError) as e:
        raise SystemExit(f"error: {e}") from None
    return 0


def main():
    import sys

    if len(sys.argv) > 1 and sys.argv[1] == "users":
        raise SystemExit(users_cli(sys.argv[2:]))
    parser = argparse.ArgumentParser(description="Local RAG over your allowed folders")
    parser.add_argument("-c", "--config", default="config.yaml")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s", datefmt="%H:%M:%S")

    cfg = load_config(args.config)
    if cfg.host not in LOOPBACK and not cfg.auth_token and not cfg.access_control:
        if not cfg.allow_unauthenticated_bind:
            raise SystemExit(f"host is {cfg.host}, which exposes your files to the network. "
                             "Turn on access_control or set auth_token in config.yaml, or use host: 127.0.0.1")
        logging.getLogger("rag").warning(
            "Listening on %s without auth_token (allow_unauthenticated_bind). Publish the port "
            "on 127.0.0.1 only, or set auth_token.", cfg.host)
    if cfg.vector_store == "pgvector":
        logging.getLogger("rag").warning("vector_store: pgvector stores document chunks in Postgres "
                                         "(namespace %r); RLS keeps them out of the Data API", cfg.pgvector_namespace)
    print(f"\n  Local RAG -> http://{cfg.host}:{cfg.port}\n")
    uvicorn.run(create_app(cfg, make_llm(cfg)), host=cfg.host, port=cfg.port, log_level="warning")


if __name__ == "__main__":
    main()
