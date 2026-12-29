import argparse
from lib.sematic_search import (
    verify_model,
    embed_text,
    verify_embeddings,
    embed_query_text,
    semantic_search,
    chunk_text,
    chunk_text_semantic,
    embed_chunks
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

    chunk_parser=subparsers.add_parser("chunk",help="Chunk a document")
    chunk_parser.add_argument("text",type=str,help="Document to be chunked")
    chunk_parser.add_argument("--chunk_size",type=int,default=200,help="Chunking size")
    chunk_parser.add_argument("--overlap",type=int,help="Chunking size")

    semantic_chunk_parser=subparsers.add_parser("semantic_chunk",help="Semantically Chunk a document")
    semantic_chunk_parser.add_argument("text",type=str,help="Document to be chunked")
    semantic_chunk_parser.add_argument("--max_chunk_size",type=int,default=4,help="Chunking size")
    semantic_chunk_parser.add_argument("--overlap",type=int,default=0,help="Chunking size")

    embed_chunks_parser=subparsers.add_parser("embed_chunks",help="Embed chunks from movies")

    args = parser.parse_args()

    match args.command:
        case "embed_chunks":
            embed_chunks()
        case "semantic_chunk":
            chunk_text_semantic(args.text,args.max_chunk_size,args.overlap)
        case "chunk":
            chunk_text(args.text,args.overlap,args.chunk_size)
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