import argparse
from lib.keyword_search import (
    search_command, 
    build_command,
    tf_command,
    idf_command,
    tfidf_command
)

def main() -> None:
    parser=argparse.ArgumentParser(description="Keyword search CLI")
    subparsers=parser.add_subparsers(dest="command",help="Available commands")

    search_parser=subparsers.add_parser("search",help="Search movies using keywords")
    search_parser.add_argument("query", type=str,help="Search query")

    search_parser=subparsers.add_parser("build",help="Build index and docmap")

    search_parser=subparsers.add_parser("tf",help="Term frequency")
    search_parser.add_argument("doc_id",type=int,help="Doc id to check for tf")
    search_parser.add_argument("term",type=str,help="search term for tf")

    search_parser=subparsers.add_parser("idf",help="Inverse document frequency")
    search_parser.add_argument("term",type=str,help="search term for idf")

    search_parser=subparsers.add_parser("tfidf",help="Term frequency - Inverted document frequency")
    search_parser.add_argument("doc_id",type=int,help="Doc id to check for tf-idf")
    search_parser.add_argument("term",type=str,help="search term for tf-idf")

    args=parser.parse_args()
    match args.command:
        case "search":
            #print search query
            print(f"Searching for: {args.query}")
            results=search_command(args.query, 5)
            for i,result in enumerate(results):
                print(f"{i}. {result['title']}")
        case "tf":
            tf_command(args.doc_id,args.term)
        case "idf":
            idf=idf_command(args.term)
            print(f"Inverse document frequency of '{args.term}': {idf:.2f}")
        case "tfidf":
            tf_idf=tfidf_command(args.doc_id, args.term)
            print(f"TF-IDF score of '{args.term}' in document '{args.doc_id}': {tf_idf:.2f}")
        case "build":
            #build index and docmap
            build_command()

        case _:
            parser.print_help()

if __name__ == "__main__":
    main()