import argparse
from lib.sematic_search import (
    verify_model,
    embed_text,
    verify_embeddings,
    embed_query_text,
    semantic_search
)

def main() -> None:
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers=parser.add_subparsers(dest="command",help="Available commands")
    
    verify_parser=subparsers.add_parser("verify",help="Verify the embedding model loads properly")

    embed_parser=subparsers.add_parser("embed_text",help="Create embedding for text")
    embed_parser.add_argument("text",type=str,help="Text to be embedded")

    verify_embeddings_parser=subparsers.add_parser("verify_embeddings",help="Verify the embeddings loads properly")

    embed_query_parser=subparsers.add_parser("embed_query",help="Create embedding for query")
    embed_query_parser.add_argument("query",type=str,help="Query to be embedded")

    search_parser=subparsers.add_parser("search",help="Semantic search")
    search_parser.add_argument("query",type=str,help="Query to be searched")
    search_parser.add_argument("--limit",type=int,default=5,help="Limit to be searched")

    args = parser.parse_args()

    match args.command:
        case "search":
            semantic_search(args.query,args.limit)
        case "embed_query":
            embed_query_text(args.query)
        case "verify_embeddings":
            verify_embeddings()
        case "embed_text":
            embed_text(args.text)
        case "verify":
            verify_model()
        case _:
            parser.print_help()


if __name__ == "__main__":
    main()