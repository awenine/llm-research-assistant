import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma
from langchain_classic.chains import create_retrieval_chain
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

def ask_pdf(question):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001")
    
    vector_db = Chroma(
        persist_directory="./chroma_data",
        embedding_function=embeddings,
        collection_name="my_research_notes"
    )

    llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", temperature=0)

    # 1. Define the prompt for the "Brain"
    system_prompt = (
        "Use the given context to answer the question. "
        "If you don't know the answer, say you don't know. "
        "Context: {context}"
    )
    prompt = ChatPromptTemplate.from_messages([
        ("system", system_prompt),
        ("human", "{input}"),
    ])

    # 2. Create the specialized chains
    question_answer_chain = create_stuff_documents_chain(llm, prompt)
    rag_chain = create_retrieval_chain(vector_db.as_retriever(), question_answer_chain)

    # 3. Invoke the chain
    print(f"\nQuestion: {question}")
    response = rag_chain.invoke({"input": question})
    
    # The modern chain returns a dict with 'answer' and 'context'
    print(f"\nAI Answer:\n{response['answer']}")

if __name__ == "__main__":
    user_query = input("What would you like to know from your PDF? ")
    ask_pdf(user_query)