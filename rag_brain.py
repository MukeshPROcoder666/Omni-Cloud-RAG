from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.llms import Ollama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

# CONFIGURATION
DB_PATH = "vector_db/"

def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)

def load_brain():
    print("🔮 LOADING THE ORACLE (LCEL MODE)...")
    
    try:
        # 1. Database
        embeddings = OllamaEmbeddings(model="nomic-embed-text")
        db = Chroma(persist_directory=DB_PATH, embedding_function=embeddings)
        retriever = db.as_retriever(search_kwargs={"k": 3})

        # 2. The Model
        llm = Ollama(model="llama3", temperature=0.1)

        # 3. The Prompt
        template = """Use the following context to answer the question.
        If you don't know, just say you don't know.
        
        Context: {context}
        
        Question: {question}
        
        Answer:"""
        
        prompt = PromptTemplate.from_template(template)

        # 4. The Modern Chain (LCEL Architecture)
        rag_chain = (
            {"context": retriever | format_docs, "question": RunnablePassthrough()}
            | prompt
            | llm
            | StrOutputParser()
        )
        
        # Wrapper to make it look like the old chain for the UI
        class BrainWrapper:
            def __init__(self, chain, retriever):
                self.chain = chain
                self.retriever = retriever
            
            def invoke(self, query):
                # Get answer
                result = self.chain.invoke(query)
                
                # --- THE FIX IS HERE ---
                # Old command: get_relevant_documents(query) -> DELETED
                # New command: invoke(query)
                docs = self.retriever.invoke(query)
                
                return {
                    'result': result, 
                    'source_documents': docs
                }

        return BrainWrapper(rag_chain, retriever)

    except Exception as e:
        print(f"(!) BRAIN ERROR: {e}")
        return None