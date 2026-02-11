from langchain_community.embeddings import OllamaEmbeddings
from langchain_qdrant import QdrantVectorStore
from langchain_community.chat_models import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

embedding_model = OllamaEmbeddings(
    model="mxbai-embed-large",
    base_url="http://localhost:11434"
)

vector_db =QdrantVectorStore.from_existing_collection(
    url="http://localhost:6333",
    collection_name="learning_rag",
    embedding=embedding_model
)


def process_query(user_query:str):
    print("Searching Chunks",user_query)
    search_results = vector_db.similarity_search(query=user_query,k=5)

    context = "\n\n".join(f"[Page {doc.metadata.get('page_label', doc.metadata.get('page'))}]\n{doc.page_content}"
    for doc in search_results)

    SYSTEM_PROMPT = f"""
    You are a helpful AI assistant who answers user queries ONLY using the provided context
    retrieved from a PDF.

    Rules:
    - Do not use external knowledge
    - Mention page numbers in your answer
    - If the answer is not in the context, say "I could not find this in the document"

    Context:
    {context}
    """
    llm = ChatOllama(
    model="qwen2.5:1.5b",
    base_url="http://localhost:11434",
    temperature=0.3
    )

# Generate answer
    response = llm.invoke(
        [
            SystemMessage(content=SYSTEM_PROMPT),
            HumanMessage(content=user_query)
        ]
    )
    return response.content